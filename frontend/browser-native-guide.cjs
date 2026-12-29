/** A real project in a disposable workspace with an explicitly selected worker. */
const assert=require('node:assert/strict');
const path=require('node:path');
module.exports=async function checkNativeGuide(page, target, folder){
  const [solver,device]=target.split(':');
  assert.equal(solver,'meep');
  assert.ok(['cpu','gpu'].includes(device));
  const button=name=>page.getByRole('button',{name,exact:true});
  await page.getByLabel('Project name').fill('Straight guide · '+device.toUpperCase());
  await page.getByLabel('Starting geometry').selectOption('guide');
  const selection=page.getByRole('combobox',{name:'Execution target',exact:true});
  await selection.waitFor();
  assert.equal(await selection.inputValue(),'');
  assert.ok(await button('Create project').isDisabled());
  await selection.selectOption(solver+'/'+device);
  await page.getByText(/Available locally/).waitFor({timeout:90000});
  await button('Create project').click();
  await button('Studies & results').click();
  const plan=page.getByLabel('Waveguide run estimate',{exact:true});
  await plan.waitFor();
  assert.match(await plan.innerText(),/128 × 64 × 64 cells · 576 estimated steps/);
  await button('Edit study').click();
  assert.equal(await selection.inputValue(),solver+'/'+device);
  const mesh=page.getByLabel('Resolution (cells/µm)',{exact:true});
  const gpu=device==='gpu',resolution=gpu?32:20,steps=gpu?1152:720;
  const estimate=gpu?/256 × 128 × 128 cells · 1,?152 estimated steps/:/160 × 80 × 80 cells · 720 estimated steps/;
  if(gpu) await page.getByLabel('Duration (fs)',{exact:true}).fill('61');
  await mesh.fill('32');
  await page.getByRole('alert').filter({hasText:gpu?'1,152 time steps':'1,200,000 cells'}).waitFor();
  assert.ok(await button('Apply settings').isDisabled());
  if(gpu) {
    await button('Set fine mesh · 32 cells/µm · 60 fs').click();
    await plan.getByText(/8 GiB free GPU memory/).waitFor();
    assert.equal(await plan.getByRole('progressbar',{name:'Cells used'}).getAttribute('value'),'4194304');
    await page.screenshot({path:path.join(folder,'capacity.png'),fullPage:true});
  } else await mesh.fill('20');
  await page.getByText(estimate).waitFor();
  await button('Apply settings').click();
  await page.getByText('Saved in this browser',{exact:true}).waitFor();
  const [save]=await Promise.all([page.waitForEvent('download'),button('Save project file').click()]);
  const saved=JSON.parse(await require('node:fs/promises').readFile(await save.path(),'utf8'));
  assert.equal(saved.studies[0].settings.device,device);
  assert.equal(saved.studies[0].settings.resolution,resolution);
  await page.reload();
  await page.getByRole('button',{name:/Straight guide · /}).first().click();
  await button('Studies & results').click();
  await page.getByText(estimate).waitFor();
  async function submit(){
    const [res]=await Promise.all([page.waitForResponse(r=>r.request().method()==='POST'&&
      r.url().endsWith('/api/projects/guide-1/jobs')),button('Run native waveguide study').click()]);
    assert.ok(res.ok(),await res.text());
    return res.json();
  }
  if(gpu){
    const first=await submit();
    await page.getByText('Run status · running',{exact:true}).waitFor({timeout:90000});
    await button('Cancel run').click();
    await page.getByText('Run status · cancelled',{exact:true}).waitFor();
    console.log('Cancelled',first.id);
  }
  const start=await submit();
  assert.equal(start.config.device,device);
  assert.equal(start.config.solver,solver);
  assert.equal(start.config.resolution,resolution);
  await page.getByRole('heading',{name:'Actual 3D fields'}).waitFor({timeout:300000});
  const job=await (await page.request.get(new URL('/api/jobs/'+start.id,page.url()).href)).json();
  assert.equal(job.result.time_steps,steps);
  if (device==='gpu'){
    assert.equal(job.result.actual_device,'cuda:0');
    assert.equal(job.result.meep_backend.backend_steps,steps);
    assert.equal(job.result.meep_backend.fallback_steps,0);
    assert.equal(job.result.meep_backend.allow_cpu_fallback,false);
    assert.match(await page.getByLabel('Native Meep placement').innerText(),/1,?152 native steps/);
    assert.ok(job.result.free_mib.device>=8192 && job.result.free_mib.host>=8192 && job.result.free_mib.disk>=1024);
    const [download]=await Promise.all([page.waitForEvent('download',{timeout:90000}),
      page.getByRole('link',{name:'Download run Python + notebook'}).click()]);
    await download.saveAs(path.join(folder,'studio.zip'));
  } else assert.equal(job.result.actual_device,'CPU');
  await page.getByLabel('3D slice plane',{exact:true}).selectOption('xz');
  await page.locator('canvas[aria-label^="Actual 3D Ey XZ slice"]').waitFor();
  await page.locator('.slice3d-header').scrollIntoViewIfNeeded();
  await require('./check-studio-contrast.cjs')(page,['.slice3d-header h3','.slice3d-position strong',
    '.slice3d-controls select','.slice3d-controls button','.study-workspace>aside>.studio-action:enabled']);
  await page.screenshot({path:path.join(folder,'guide-project.png'),fullPage:true});
  await page.setViewportSize({width:390,height:844});
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  console.log(JSON.stringify({target,id:start.id,actual:job.result.actual_device,
    steps:job.result.time_steps,duration_fs:job.result.actual_duration_fs,backend:job.result.meep_backend}));
};

// Point this at a disposable local data directory. This submits a real study.
if (require.main===module) (async()=>{
  const {chromium}=require('playwright');
  const base=new URL(process.env.PHOTONICS_URL);
  assert.equal(base.hostname,'127.0.0.1');
  const target=process.env.PHOTONICS_TEST_TARGET;
  assert.ok(['meep:cpu','meep:gpu'].includes(target),'Select PHOTONICS_TEST_TARGET explicitly');
  const folder=path.resolve(process.env.PHOTONICS_ARTIFACT_DIR);
  await require('node:fs/promises').mkdir(folder,{recursive:true});
  const browser=await chromium.launch({headless:true});
  try {
    const page=await browser.newPage({viewport:{width:1540,height:940},acceptDownloads:true});
    const errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    await page.goto(base.href);
    await page.getByRole('heading',{name:'Recent projects'}).waitFor();
    await module.exports(page,target,folder);
    assert.deepEqual(errors,[]);
  } finally {await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
