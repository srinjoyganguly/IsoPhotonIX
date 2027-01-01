/** Disposable local profile. Exercise a real in-flight cancellation and the 1,872-step export. */
const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const path=require('node:path');
const {chromium}=require('playwright');

async function check(page,origin,dir){
  const button = name=>page.getByRole('button',{name,exact:true});
  const preset = r=>button('Set fine mesh · '+r+' cells/µm · '+(r===52?'1,872 steps':'60 fs'));
  const estimate = page.getByLabel('Waveguide run estimate',{exact:true});
  const api = (id,suffix='')=>page.request.get(origin+'/api/jobs/'+id+suffix);
  async function job(id){
    const res=await api(id);
    assert.ok(res.ok());
    return res.json();
  }
  await page.goto(origin);
  await page.getByLabel('Project name').fill('Fine grid validation');
  await page.getByLabel('Starting geometry').selectOption('guide');
  const target=page.getByRole('combobox',{name:'Execution target',exact:true});
  assert.equal(await target.inputValue(),'');
  await target.selectOption('meep/gpu');
  await page.getByText(/Available locally/).waitFor({timeout:90000});
  const width=page.getByRole('combobox',{name:'Simulation width (y)',exact:true});
  assert.equal(await width.inputValue(),'standard');
  await page.locator('.project-setup').first().screenshot({path:path.join(dir,'start.png')});
  await button('Create project').click();
  await button('Studies & results').click();
  await button('Edit study').click();
  const mesh=page.getByLabel('Resolution (cells/µm)',{exact:true});
  const duration=page.getByLabel('Duration (fs)',{exact:true});
  assert.equal(await preset(32).count(),1);
  await mesh.fill('38');
  await page.getByRole('alert').filter({hasText:'Above 32'}).waitFor();
  assert.ok(await button('Apply settings').isDisabled());
  for(const [r,cells,steps,gpu] of [[36,5971968,1296,8570],[40,8192000,1440,11280],[52,17997824,1872,11520]]){
    await preset(r).click();
    await estimate.getByText(new RegExp(steps.toLocaleString('en-US')+' estimated steps')).waitFor();
    assert.equal(await estimate.getByRole('progressbar',{name:'Cells used'}).getAttribute('value'),String(cells));
    assert.match(await estimate.innerText(),new RegExp(gpu.toLocaleString('en-US')+' MiB'));
    assert.equal(await target.inputValue(),'meep/gpu');
  }
  for(const mib of ['8,192','17,576','11,520','22,290','4,096'])assert.ok((await estimate.innerText()).includes(mib+' MiB'));
  assert.equal(Number(await duration.inputValue()),18/.299792458);
  await duration.fill('60');
  await page.getByRole('alert').filter({hasText:'Above 32'}).waitFor();
  assert.ok(await button('Apply settings').isDisabled());
  await preset(52).focus();
  await page.keyboard.press('Space');
  assert.equal(await preset(52).getAttribute('aria-pressed'),'true');
  await estimate.getByText(/1,872 estimated steps/).waitFor();
  for(const width of [390,1536]){
    await page.setViewportSize({width,height:950});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth &&
      [...document.querySelectorAll('.guide-mesh button,.guide-budget,.guide-plan')].every(el=>el.scrollWidth<=el.clientWidth+1)));
    await page.locator('.guide-mesh').screenshot({path:path.join(dir,'presets-'+width+'.png')});
    await estimate.screenshot({path:path.join(dir,'estimate-'+width+'.png')});
  }
  await button('Apply settings').click();
  await page.getByText('Saved in this browser',{exact:true}).waitFor();
  const [download]=await Promise.all([page.waitForEvent('download'),button('Save project file').click()]);
  const {studies,geometry}=JSON.parse(await fs.readFile(await download.path(),'utf8'));
  assert.equal(geometry.domain.y,4);
  assert.equal(geometry.objects.find(o=>o.id==='substrate').size.y,4);
  assert.equal(geometry.objects.find(o=>o.id==='core').size.y,.75);
  const settings=studies[0].settings;
  assert.deepEqual([settings.resolution,settings.device,settings.solver],[52,'gpu','meep']);
  assert.equal(settings.duration_fs,18/.299792458);
  await page.reload();
  await page.locator('.studio-recent button').filter({hasText:'Fine grid validation'}).first().click();
  await button('Studies & results').click();
  await estimate.getByText(/1,872 estimated steps/).waitFor();
  async function launch(){
    const [response]=await Promise.all([page.waitForResponse(r=>r.request().method()==='POST'
      &&r.url().endsWith('/api/projects/guide-1/jobs')),button('Run native waveguide study').click()]);
    assert.ok(response.ok(),await response.text());
    const {id,config}=await response.json();
    assert.equal(config.resolution,52);
    assert.equal(config.device,'gpu');
    return id;
  }
  const first=await launch();
  const deadline=Date.now()+95000;
  for(;;){
    const j=await job(first);
    assert.ok(!['completed','failed','cancelled'].includes(j.status),JSON.stringify([j.status,j.error]));
    if(j.status==='running'&&j.logs.includes('Meep 3D: evolving the full vector Maxwell fields'))break;
    assert.ok(Date.now()<deadline,'Timed out awaiting native propagation');
    await page.waitForTimeout(300);
  }
  await page.waitForTimeout(1500);
  assert.equal((await job(first)).status,'running');
  await button('Cancel run').click();
  await page.getByText('Run status · cancelled',{exact:true}).waitFor();
  assert.equal((await job(first)).status,'cancelled');
  for(const url of ['/volume','/reproduce'])assert.equal((await api(first,url)).status(),409);
  console.log('Cancelled during native propagation',first);
  const id=await launch();
  assert.notEqual(id,first);
  await page.getByRole('heading',{name:'Actual 3D fields'}).waitFor({timeout:300000});
  const record=await job(id);
  assert.equal(record.status,'completed');
  assert.deepEqual(record.result.grid_shape,[416,208,208]);
  assert.equal(record.result.actual_device,'cuda:0');
  assert.equal(record.result.meep_backend.backend_steps,1872);
  assert.equal(record.result.meep_backend.fallback_steps,0);
  assert.equal(record.result.meep_backend.allow_cpu_fallback,false);
  assert.match(await page.getByLabel('Native Meep placement').innerText(),/1,?872 native steps/);
  await page.getByLabel('3D slice plane',{exact:true}).selectOption('xz');
  const image=page.locator('canvas[aria-label^="Actual 3D Ey XZ slice"]');
  await image.waitFor();
  for(const [plane,index] of [['xy',104],['xz',104],['yz',208]]){
    const response=await api(id,'/slice?plane='+plane+'&index='+index+'&component=Ey');
    assert.ok(response.ok());
    const cut=await response.json();
    assert.equal(cut.index,index);
    assert.equal(cut.plane,plane);
    assert.equal(cut.component,'Ey');
    assert.ok(cut.field.some(row=>row.some(v=>v>0))&&cut.field.some(row=>row.some(v=>v<0)));
    await fs.writeFile(path.join(dir,plane+'.json'),JSON.stringify(cut),{flag:'wx'});
  }
  await image.scrollIntoViewIfNeeded();
  await page.screenshot({path:path.join(dir,'field.png')});
  const [bundle]=await Promise.all([page.waitForEvent('download',{timeout:120000}),
    page.getByRole('link',{name:'Download run Python + notebook'}).click()]);
  await bundle.saveAs(path.join(dir,'studio.zip'));
  await page.setViewportSize({width:390,height:844});
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  console.log('Fine guide',id,record.elapsed_s);
}

(async()=>{
  const [origin,dir]=process.argv.slice(2);
  assert.equal(new URL(origin).hostname,'127.0.0.1');
  const browser=await chromium.launch({headless:true});
  try{
    const page=await browser.newPage({viewport:{width:1536,height:950},acceptDownloads:true,locale:'en-US'});
    const errors=[];
    page.on('pageerror',err=>errors.push(err.message));
    await check(page,origin,dir);
    assert.deepEqual(errors,[]);
  }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
