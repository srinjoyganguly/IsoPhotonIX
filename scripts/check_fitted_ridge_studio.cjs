/** Run the installed measured-ridge wizard on CPU and verify its saved field export. */
const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const path=require('node:path');
const {createHash}=require('node:crypto');
const {chromium}=require('playwright');
const hash = bytes => createHash('sha256').update(bytes).digest('hex');

async function check(origin,out,receipt) {
  assert.equal(new URL(origin).hostname,'127.0.0.1');
  await fs.mkdir(out,{recursive:true});
  const browser=await chromium.launch({channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined,headless:true});
  try {
    const page=await browser.newPage({viewport:{width:1440,height:940},acceptDownloads:true});
    const errors=[], external=[], probes=[], jobs=[];
    page.on('pageerror',e=>errors.push(e.message));
    page.on('request',r=>{
      if(!/^https?:/.test(r.url()))return;
      const u=new URL(r.url());
      if(u.origin!==origin) external.push(u.origin);
      if(u.pathname==='/api/guide/target') probes.push([u.searchParams.get('solver'),u.searchParams.get('device')]);
      if(r.method()==='POST'&&u.pathname.endsWith('/jobs')) jobs.push(u.pathname);
    });
    const b=name=>page.getByRole('button',{name,exact:true});
    const label=name=>page.getByLabel(name);
    async function save(control,name) {
      const [download]=await Promise.all([page.waitForEvent('download'),control.click()]);
      const payload=await fs.readFile(await download.path());
      await fs.writeFile(path.join(out,name),payload);return payload;
    }
    await page.goto(origin);
    await label('Project name').fill('Measured silicon ridge');
    await label('Starting geometry').selectOption('fit');
    await label('Pole frequencies').selectOption('continuous-variable-projection');
    await label('Absorption weighting').selectOption('absolute-and-relative');
    await b('Evaluate held-out wavelengths').click();
    await page.getByRole('heading',{name:'Held-out limits passed'}).waitFor();
    await label('Study geometry').selectOption('ridge');
    assert.equal(await label('Execution target').inputValue(),'');
    const prepare=b('Prepare 3D ridge project');
    assert.equal(await prepare.isDisabled(),true);
    assert.deepEqual(probes,[]);
    await label('Ridge wavelength (µm)').fill('1.55');
    await label('Execution target').selectOption('meep/cpu');
    await page.getByText(/Available locally/).waitFor();
    const [rejected]=await Promise.all([page.waitForResponse(r=>r.url().endsWith('/api/materials/fit/ridge')),prepare.click()]);
    assert.equal(rejected.status(),422);
    const message=await page.getByRole('alert').innerText();
    assert.match(message,/band|range|wavelength/i);
    assert.equal(await b('Create project').isDisabled(),true);
    assert.deepEqual(jobs,[]);
    await label('Ridge wavelength (µm)').fill('0.95');
    const [accepted]=await Promise.all([page.waitForResponse(r=>r.url().endsWith('/api/materials/fit/ridge')),prepare.click()]);
    assert.equal(accepted.status(),200);
    await b('Create project').click();
    const saved=await save(b('Save project file'),'project.json'),project=JSON.parse(saved);
    assert.equal(project.studies[0].settings.solver,'meep');assert.equal(project.studies[0].settings.device,'cpu');
    assert.equal(project.studies[0].settings.wavelength_um,.95);
    const fit=project.material_library[0],ridge=project.geometry.objects[0];
    assert.equal(ridge.material_id,fit.material_id);
    assert.deepEqual(ridge.size,{x:.55,y:.2,z:.17});
    await label('Open project file').setInputFiles({name:'fitted-ridge.json',mimeType:'application/json',buffer:saved});
    await b('Studies & results').click();
    await page.getByText('Original measured material',{exact:true}).click();
    await b('Compare current material with fit').click();
    await page.getByText('Current material matches its recorded fit',{exact:true}).waitFor();
    const [submitted]=await Promise.all([page.waitForResponse(r=>r.request().method()==='POST'&&new URL(r.url()).pathname.endsWith('/jobs')),b('Run field study').click()]);
    assert.ok(submitted.ok(),await submitted.text());
    const id=(await submitted.json()).id;
    const trace=page.getByRole('region',{name:'Measured electric field at the point probe'});
    await trace.waitFor({timeout:200000});
    const response=await page.request.get(origin+'/api/jobs/'+id+'/layout-probe');
    assert.ok(response.ok());
    const native=await response.json(),m=native.metadata;
    assert.equal(m.solver,'meep');assert.equal(m.actual_device,'CPU');
    assert.deepEqual(m.config.geometry.materials,project.geometry.materials);
    const peaks=[0,1,2].map(k=>Math.max(...native.electric.map(x=>Math.abs(x[k]))));
    assert(peaks.every(v=>v>0&&Number.isFinite(v)));
    const zip=await save(page.getByRole('link',{name:'Download run Python + notebook'}),'native.zip');
    await page.setViewportSize({width:390,height:844});
    await trace.scrollIntoViewIfNeeded();
    const box=await trace.boundingBox();assert(box.x>=-1&&box.x+box.width<=391);
    assert.deepEqual(errors,[]);assert.deepEqual(external,[]);assert.equal(jobs.length,1);
    assert(probes.length&&probes.every(v=>v[0]==='meep'&&v[1]==='cpu'));
    const record={schema:'isophotonix-fitted-ridge-studio',procedure:'scripts/check_fitted_ridge_studio.cjs',
      fit_band_um:project.geometry.materials.find(x=>x.id===fit.material_id).valid_band_um,
      rejected_wavelength_um:1.55,rejection:{status:422,message},accepted_wavelength_um:.95,default_target:'',
      requested_target:'meep/cpu',native_device:m.actual_device,job_id:id,project_sha256:hash(saved),
      original_material_sha256:fit.material_sha256,dimension_um:ridge.size,grid:m.geometry_translation.grid,
      source_um:native.source_um,probe_um:native.position_um,measured_samples:native.electric.length,maximum_abs_e_xyz:peaks,
      export_sha256:hash(zip),reopened_fit_matches:true,external_requests:external.length,native_jobs:jobs.length,
      initial_viewport_px:[1440,940],narrow_viewport_px:[390,844],page_errors:errors.length};
    await fs.writeFile(receipt,JSON.stringify(record,null,2)+'\n');console.log(id,peaks);
  } finally {await browser.close();}
}
check(...process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1;});
