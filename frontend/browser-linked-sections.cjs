/** Exercise the shared probe against an actual saved volume on a temporary local service. */
const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const path=require('node:path');
const {chromium}=require('playwright');

async function test(page,base,dir,id){
  const button=name=>page.getByRole('button',{name,exact:true});
  const label=name=>page.getByLabel(name,{exact:true});
  if(id){
    assert.match(id,/^[a-f0-9]{32}$/);
    await page.goto(new URL('/?workspace=legacy',base).href);
    await label('Recent 3D run').selectOption(id);
  }else{
    await page.goto(base);
    await label('Project name').fill('Through the core');
    await page.getByLabel('Starting geometry').selectOption('guide');
    await page.getByRole('combobox',{name:'Execution target',exact:true}).selectOption('meep/cpu');
    await page.getByText(/Available locally/).waitFor({timeout:90000});
    await button('Create project').click();
    await button('Studies & results').click();
    const [res]=await Promise.all([page.waitForResponse(r=>r.request().method()==='POST'
      &&r.url().endsWith('/api/projects/guide-1/jobs')),button('Run native waveguide study').click()]);
    assert.equal(res.status(),202);
    id=(await res.json()).id;
    await page.getByText('Run status · completed',{exact:true}).waitFor({timeout:300000});
  }
  await page.locator('.slice3d-canvas[data-plane="xy"]').waitFor();
  async function get(suffix){
    const res=await page.request.get(base+'/api/jobs/'+id+'/'+suffix);
    assert.ok(res.ok(),String(res.status()));
    return await res.json();
  }
  const v=await get('volume');
  const xyz=['x','y','z'];
  const panel=page.getByRole('region',{name:'Linked orthogonal sections'});
  const read=axis=>label('Probe '+axis+' (µm)');
  const wait=async(x,y,z)=>{
    for(const [plane,i] of [['xy',z],['xz',y],['yz',x]])
      await panel.locator('.cut-'+plane+' canvas[data-index="'+i+'"]').waitFor();
    for(const [a,i] of [['x',x],['y',y],['z',z]]){
      const exact=v[a+'_um'][i];
      assert.equal(await read(a).getAttribute('title'),String(exact));
    }
  };
  let [x,y,z]=xyz.map(a=>Math.floor(v[a+'_um'].length/2));
  // Both panels are siblings on a Meep guide. A key collision remounted the
  // sections every time the probe updated, continuously fetching the same cuts.
  const initial=[];
  function observe(req){if(req.url().includes('/jobs/'+id+'/slice?'))initial.push(req.url().split('?')[1]);}
  page.on('request',observe);
  await button('Linked sections').click();
  await wait(x,y,z);
  await page.waitForTimeout(220);
  page.off('request',observe);
  assert.deepEqual(initial,['xy','xz','yz'].map((plane,i)=>'plane='+plane+'&index='+[z,y,x][i]+'&component=Ey'));
  assert.equal(await panel.count(),1);
  // All three axes are centred and uniformly sampled on these two real guide runs.
  const centre=xyz.map(a=>Math.floor((v[a+'_um'].length-1)/2));
  for(const a of xyz)await read(a).fill('0');
  await button('Go to sample').click();
  await wait(...centre);
  await read('z').fill('0.9');
  await panel.getByRole('button',{name:'Centre',exact:true}).click();
  await wait(...centre);
  await button('Go to sample').click();
  await wait(...centre);
  for(const [j,a] of xyz.entries()){
    const exact=v[a+'_um'][centre[j]];
    assert.equal(await read(a).inputValue(),String(Number(exact.toPrecision(12))));
    await read(a).fill(String(v[a+'_um'][[x,y,z][j]]));
  }
  await button('Go to sample').click();
  await wait(x,y,z);
  await read('z').fill('100000');
  await button('Go to sample').click();
  await panel.getByRole('alert').waitFor();
  await read('z').fill(String(v.z_um[z-2]+.01*(v.z_um[z-1]-v.z_um[z-2])));
  await button('Go to sample').click();
  z-=2;
  await wait(x,y,z);
  const probe=plane=>panel.getByRole('group',{name:plane+' section probe'});
  await probe('YZ').press('Shift+ArrowRight');
  y+=10;
  await wait(x,y,z);
  await probe('XZ').press('ArrowLeft');
  x-=1;
  await wait(x,y,z);
  const rect=await probe('XY').boundingBox();
  await probe('XY').click({position:{x:Math.floor(rect.width*.35),y:Math.floor(rect.height*.64)}});
  await page.waitForFunction(()=>document.querySelector('.linked-views[aria-busy="false"]') &&
    !document.querySelector('.linked-views[aria-busy="true"]') && document.querySelector('.cut-yz canvas'));
  x=v.x_um.indexOf(Number(await read('x').getAttribute('title')));
  y=v.y_um.indexOf(Number(await read('y').getAttribute('title')));
  assert.ok(Math.abs(x/v.x_um.length-.35)<.03 && Math.abs(y/v.y_um.length-.36)<.04);
  await wait(x,y,z);
  const planes=await Promise.all([['xy',z],['xz',y],['yz',x]].map(([plane,i])=>
    get('slice?plane='+plane+'&index='+i+'&component=Ey')));
  for (const slice of planes){
    const canvas=panel.locator('.cut-'+slice.plane+' canvas');
    const pixel=await canvas.evaluate(el=>Array.from(el.getContext('2d').getImageData(5,4,1,1).data));
    const raw=slice.field[slice.field.length-5][5]/v.field_peaks_by_component.Ey;
    const color=raw<0?[73,141,249]:[255,157,104];
    assert.deepEqual(pixel,[...[19,28,41].map((c,i)=>Math.round(c+(color[i]-c)*Math.abs(raw))),255]);
  }
  const [dl]=await Promise.all([page.waitForEvent('download'),button('Export three profiles CSV').click()]);
  const text=await fs.readFile(await dl.path(),'utf8');
  const rows=text.trim().split('\r\n');
  assert.equal(rows.shift(),'line,x_um,y_um,z_um,Ey_au,epsilon_r');
  const [xy,xz]=planes;
  for(const a of xyz){
    for(let i=0;i<v[a+'_um'].length;i++){
      const j=a==='x'?i:x,k=a==='y'?i:y,l=a==='z'?i:z;
      const [line,...cols]=rows.shift().split(',');
      const [s,b,c]=a==='z'?[xz,l,j]:[xy,k,j];
      assert.equal(line,a);
      assert.deepEqual(cols.map(Number),[v.x_um[j],v.y_um[k],v.z_um[l],s.field[b][c],s.epsilon[b][c]]);
    }
  }
  assert.equal(rows.length,0);
  await dl.saveAs(path.join(dir,dl.suggestedFilename()));
  await panel.screenshot({path:path.join(dir,'sections.png')});
  const reference=[x,y,z];
  const pair=panel.getByRole('region',{name:'Two-point measurement'});
  await button('Pin reference A').click();
  await pair.getByText('A to B · 0 µm').waitFor();
  assert.equal(await panel.locator('.cut-anchor').count(),3);
  await probe('XY').press('Shift+ArrowRight');
  await wait(x+10,y,z);
  assert.equal(await panel.locator('.cut-anchor').count(),2);
  await probe('YZ').press('ArrowUp');
  await wait(x+10,y,z+1);
  await probe('YZ').press('ArrowRight');
  const moved=[x+10,y+1,z+1];
  await wait(...moved);
  assert.equal(await panel.locator('.cut-anchor').count(),0);
  const sample=(pos,s)=>({index:{x:pos[0],y:pos[1],z:pos[2]},xyz_um:pos.map((i,k)=>v[xyz[k]+'_um'][i]),
    field_au:s.field[pos[1]][pos[0]],epsilon_r:s.epsilon[pos[1]][pos[0]]});
  const a=sample(reference,xy);
  const b=sample(moved,await get('slice?plane=xy&index='+(z+1)+'&component=Ey'));
  async function checkPair(A,B,save){
    const [dl]=await Promise.all([page.waitForEvent('download'),button('Export points JSON').click()]);
    const rep=JSON.parse(await fs.readFile(await dl.path(),'utf8'));
    assert.equal(rep.run,id);
    assert.equal(rep.snapshot_fs,v.metadata.actual_duration_fs??v.metadata.simulated_time_fs);
    assert.equal(rep.component,'Ey');
    assert.equal(rep.device,v.metadata.actual_device);
    assert.deepEqual(rep.A,A);
    assert.deepEqual(rep.B,B);
    const delta=B.xyz_um.map((u,j)=>u-A.xyz_um[j]);
    assert.deepEqual(rep.B_minus_A,{xyz_um:delta,field_au:B.field_au-A.field_au,epsilon_r:B.epsilon_r-A.epsilon_r});
    assert.ok(Math.abs(rep.distance_um-Math.hypot(...delta))<1e-14);
    if(save)await dl.saveAs(path.join(dir,dl.suggestedFilename()));
  }
  await checkPair(a,b,true);
  await panel.screenshot({path:path.join(dir,'pair.png')});
  await button('Swap A and B').click();
  await wait(...reference);
  await checkPair(b,a,false);
  await button('Material grid').click();
  await panel.locator('.linked-scale .is-material').waitFor();
  await page.setViewportSize({width:390,height:844});
  assert.ok(await panel.evaluate(el=>el.scrollWidth<=el.clientWidth+1 &&
    [...el.querySelectorAll('button,header,footer')].every(c=>c.scrollWidth<=c.clientWidth+1)));
  await panel.screenshot({path:path.join(dir,'mobile.png')});
  await checkPair(b,a,false);
  await button('Clear A').click();
  assert.equal(await pair.count(),0);
  await button('Material grid').click();
  await page.setViewportSize({width:1610,height:1040});
  await button('Inspect XZ profile').click();
  await page.locator('.slice3d-canvas[data-plane="xz"][data-slice-index="'+y+'"]').waitFor();
  assert.equal(await button('Resume tracking').getAttribute('aria-pressed'),'true');
  const reading=await page.locator('.sample-readings').innerText();
  assert.ok(reading.includes(v.x_um[x].toFixed(5))&&reading.includes(v.z_um[z].toFixed(5)));
  await button('Linked sections').click();
  await wait(x,y,z);
  await page.route('**/api/jobs/'+id+'/slice?**',async route=>{
    const res=await route.fetch();
    await new Promise(resolve=>setTimeout(resolve,350));
    await route.fulfill({response:res}).catch(()=>{});
  });
  await button('Pin reference A').click();
  const response=page.waitForRequest(r=>r.url().includes('component=Ex'));
  await label('3D field component').selectOption('Ex');
  await response;
  assert.equal(await pair.count(),0);
  assert.ok(await button('Pin reference A').isDisabled());
  assert.equal(await panel.locator('canvas').count(),0);
  assert.ok(await button('Export three profiles CSV').isDisabled());
  await label('3D field component').selectOption('Ez');
  await wait(x,y,z);
  await panel.locator('.linked-measure').filter({hasText:'Ez'}).waitFor();
  console.log('Verified',id,v.shape,'sample',x,y,z,'three planes and profiles');
}
(async()=>{
  const [base,dir,id]=process.argv.slice(2);
  assert.equal(new URL(base).hostname,'127.0.0.1');
  const browser=await chromium.launch({headless:true});
  const errors=[];
  const page=await browser.newPage({viewport:{width:1610,height:1040},acceptDownloads:true});
  page.on('pageerror',e=>errors.push(e.message));
  try{
    await test(page,base,dir,id);
    assert.deepEqual(errors,[]);
  }catch(e){
    await page.screenshot({path:path.join(dir,'error.png')});
    throw e;
  }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
