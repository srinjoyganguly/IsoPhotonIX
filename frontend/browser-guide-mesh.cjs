/** Loopback only. Acquire two actual snapshots, or inspect an existing pair by ID. */
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const path=require('node:path');

async function run(page,base,dir,target,coarse,fine){
  const button=name=>page.getByRole('button',{name,exact:true});
  const label=name=>page.getByLabel(name,{exact:true});
  const wide=target==='gpu-wide';
  if(wide)target='gpu';
  const grids=target==='gpu'?[36,40]:[16,20];
  if(!coarse&&!fine){
    await page.goto(base);
    await label('Project name').fill('Centreline mesh sensitivity');
    await page.getByLabel('Starting geometry').selectOption('guide');
    await page.getByRole('combobox',{name:'Execution target',exact:true}).selectOption('meep/'+target);
    await page.getByText(/Available locally/).waitFor({timeout:90000});
    if(wide)await page.getByRole('combobox',{name:'Simulation width (y)',exact:true}).selectOption('wide');
    await button('Create project').click();
    await button('Studies & results').click();
    async function solve(r){
      if(r!==16){
        await button('Edit study').click();
        await label('Resolution (cells/µm)').fill(String(r));
        await button('Apply settings').click();
        await page.getByText('Saved in this browser',{exact:true}).waitFor();
      }
      const [response]=await Promise.all([page.waitForResponse(r=>r.request().method()==='POST'&&
        r.url().endsWith('/api/projects/guide-1/jobs')),button('Run native waveguide study').click()]);
      assert.ok(response.ok(),await response.text());
      const job=await response.json();
      assert.deepEqual([job.config.device,job.config.resolution],[target,r]);
      if(wide)assert.equal(job.config.geometry.domain.y,4.5);
      const limit=Date.now()+300000;
      for(;;){
        const res=await page.request.get(base+'/api/jobs/'+job.id);
        assert.ok(res.ok());
        const j=await res.json();
        if(j.status==='completed'){
          assert.equal(j.result.actual_device,target==='gpu'?'cuda:0':'CPU');
          console.log('completed',job.id,target,r,j.elapsed_s);
          break;
        }
        assert.ok(['queued','running'].includes(j.status),j.error||j.status);
        assert.ok(Date.now()<limit);
        await page.waitForTimeout(1000);
      }
      await page.getByText('Run status · completed',{exact:true}).waitFor();
      await page.locator('.slice3d-canvas').waitFor();
      return job.id;
    }
    coarse=await solve(grids[0]);
    fine=await solve(grids[1]);
  }else{
    assert.ok([coarse,fine].every(id=>/^[a-f0-9]{32}$/.test(id)));
    await page.goto(new URL('/?workspace=legacy',base).href);
    await label('Recent 3D run').selectOption(fine);
  }
  const pane=page.locator('.mesh-comparison');
  await pane.locator('summary').click();
  const picker=page.getByRole('combobox',{name:'Second mesh'});
  await picker.selectOption(coarse);
  const plot=page.getByRole('img',{name:/Ey on two meshes/});
  await plot.waitFor();
  const slider=page.getByRole('slider',{name:'Centreline sample'});
  async function checkGrid(n){
    const positions=await pane.locator('.mesh-grid-line').evaluateAll(paths=>paths.map(path=>path.getPointAtLength(0).x));
    assert.deepEqual(positions,Array.from({length:n},(_,i)=>600*i/(n-1)));
    assert.equal(await pane.locator('.mesh-ticks span').count(),n);
  }
  await checkGrid(6);
  await slider.press('Home');
  await slider.press('ArrowRight');
  assert.match(await pane.locator('.mesh-probe').innerText(),/0\.025 µm/);
  await button('Go to maximum').click();
  const get=async name=>{
    const [download]=await Promise.all([page.waitForEvent('download'),button(name).click()]);
    const src=await fs.readFile(await download.path(),'utf8');
    await fs.writeFile(path.join(dir,download.suggestedFilename()),src,{flag:'wx'});
    return src;
  };
  const d=JSON.parse(await get('Export mesh report'));
  const csv=(await get('Export trace CSV')).trim().split('\r\n').slice(1);
  assert.equal(d.coarse.id,coarse);
  assert.equal(d.fine.id,fine);
  assert.deepEqual([d.coarse.resolution,d.fine.resolution],grids);
  assert.equal(Number(await slider.inputValue()),d.metrics.maximum_index);
  if(wide){
    assert.equal(d.physical_inputs.domain.y,4.5);
    assert.deepEqual([d.coarse.grid,d.fine.grid],[[288,162,144],[320,180,160]]);
    for(const row of [d,...d.transverse.profiles]){
      for(const k of ['relative_l2','relative_mean_square']){
        const value=row.metrics[k];
        assert.ok(Number.isFinite(value)&&value>0&&value<=.05);
      }
    }
  }
  assert.equal(csv.length,101);
  for(const [i,line] of csv.entries()){
    const a=d.coarse.ey[i],b=d.fine.ey[i];
    assert.deepEqual(line.split(',').map(Number),[d.x_um[i],0,0,...grids,a,b,b-a]);
  }
  const x=d.metrics.maximum_index;
  const differences=d.fine.ey.map((v,k)=>Math.abs(v-d.coarse.ey[k]));
  assert.equal(differences[x],Math.max(...differences));
  await page.mouse.move(1,1);
  await page.waitForTimeout(120);
  for(const width of [1536,390]){
    await page.setViewportSize({width,height:970});
    await pane.scrollIntoViewIfNeeded();
    await pane.screenshot({path:path.join(dir,'trace-'+width+'.png')});
    assert.ok(await pane.evaluate(p=>p.scrollWidth<=p.clientWidth+1));
  }
  assert.deepEqual(d.transverse.profiles.map(v=>v.x_um),[1,1.5,2]);
  const transverse=page.getByRole('slider',{name:'Transverse sample'});
  const selectProfile=async name=>{
    const line=pane.getByRole('button',{name:new RegExp('^'+name+' · relative L2')});
    await line.focus();
    await line.press('Enter');
    assert.equal(await line.getAttribute('aria-pressed'),'true');
    assert.equal(await pane.locator('.mesh-lines [aria-pressed="true"]').count(),1);
  };
  for(const row of d.transverse.profiles){
    await selectProfile('x = '+row.x_um+' µm');
    await checkGrid(5);
    assert.deepEqual(await pane.locator('.mesh-core path').evaluateAll(paths=>paths.map(path=>path.getPointAtLength(0).x)),[187.5,412.5]);
    assert.equal(Number(await transverse.inputValue()),row.metrics.maximum_index);
    await transverse.press('Home');
    await transverse.press('ArrowRight');
    assert.match(await pane.locator('.mesh-probe').innerText(),/y -0\.980 µm/);
    await button('Go to maximum').click();
    const lines=(await get('Export trace CSV')).trim().split('\r\n').slice(1);
    assert.equal(lines.length,101);
    for(const [i,text] of lines.entries()){
      const a=row.coarse[i], b=row.fine[i];
      assert.deepEqual(text.split(',').map(Number),[row.x_um,d.transverse.y_um[i],0,...grids,a,b,b-a]);
    }
  }
  for(const width of [390,1536]){
    await page.setViewportSize({width,height:1160});
    await page.mouse.move(1,1);
    await button('Go to maximum').click();
    await pane.screenshot({path:path.join(dir,'across-'+width+'.png')});
    assert.ok(await pane.evaluate(p=>p.scrollWidth<=p.clientWidth+1));
  }
  await selectProfile('Centreline');
  await checkGrid(6);
  assert.equal(await pane.locator('.mesh-core').count(),0);
  assert.equal(Number(await slider.inputValue()),d.metrics.maximum_index);
  await picker.selectOption('');
  assert.equal(await plot.count(),0);
  const reject=await page.request.post(base+'/api/guide-mesh',{data:{reference_run_id:fine,candidate_run_id:fine}});
  assert.equal(reject.status(),409);
  const reversed=structuredClone(d);
  reversed.transverse.y_um.reverse();
  const spliced=structuredClone(d);
  spliced.transverse.profiles[1].coarse[15]+=1;
  for(const json of [reversed,spliced,{...d,coarse:{...d.coarse,id:fine}},
                     {...d,coarse:{...d.coarse,resolution:grids[0]-1}},
                     {...d,metrics:{...d.metrics,relative_l2:0}}]){
    await picker.selectOption('');
    await page.route('**/api/guide-mesh',r=>r.fulfill({json}),{times:1});
    await picker.selectOption(coarse);
    await pane.getByRole('alert').getByText('Retry comparison').waitFor();
    assert.equal(await plot.count(),0);
    assert.equal(await button('Export mesh report').count(),0);
  }
  await button('Retry comparison').click();
  await plot.waitFor();
  await picker.selectOption('');
  let reply;
  const delayed=new Promise(resolve=>{reply=resolve;});
  await page.route('**/api/guide-mesh',async r=>{
    const res=await r.fetch();
    await page.waitForTimeout(450);
    await r.fulfill({response:res}).catch(()=>{});
    reply();
  });
  const started=page.waitForRequest('**/api/guide-mesh');
  await picker.selectOption(coarse);
  await started;
  await picker.selectOption('');
  await delayed;
  await page.waitForTimeout(150);
  assert.equal(await plot.count(),0);
  assert.equal(await button('Export mesh report').count(),0);
  console.log('Verified four profiles, CSV, JSON, controls and response rejection',d.metrics);
}

(async()=>{
  const [origin,dir,target,a,b]=process.argv.slice(2);
  assert.equal(new URL(origin).hostname,'127.0.0.1');
  assert.ok(['cpu','gpu','gpu-wide'].includes(target));
  const browser=await chromium.launch({headless:true});
  const page=await browser.newPage({viewport:{width:1536,height:1000},acceptDownloads:true});
  const errors=[];
  page.setDefaultTimeout(65000);
  page.on('pageerror',e=>errors.push(e.message));
  try{
    await run(page,origin,dir,target,a,b);
    assert.deepEqual(errors,[]);
  }catch(e){
    await page.screenshot({path:path.join(dir,'error.png')});
    throw e;
  }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
