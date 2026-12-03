/** A saved measured material is edited, undone, reopened, simulated and exported by a real installed Studio. */
const fs=require('node:fs/promises'),path=require('node:path'),crypto=require('node:crypto');
const assert=require('node:assert/strict'),{chromium}=require('playwright');
const hash=bytes=>crypto.createHash('sha256').update(bytes).digest('hex');
async function main(){
  const [origin,sourceFile,fitFile,out,receipt]=process.argv.slice(2);
  assert.equal(new URL(origin).hostname,'127.0.0.1');
  const browser=await chromium.launch({channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined,headless:true});
  const errors=[],remote=[],audit={procedure:'scripts/check_material_assignment_studio.cjs'};
  try{
    const page=await browser.newPage({viewport:{width:1440,height:980},acceptDownloads:true});
    page.on('pageerror',e=>errors.push(e.message));page.on('request',r=>{if(/^https?:/.test(r.url())&&new URL(r.url()).origin!==origin)remote.push(r.url());});
    const b=name=>page.getByRole('button',{name,exact:true}), label=name=>page.getByLabel(name,{exact:true});
    const download=async(control)=>{const [d]=await Promise.all([page.waitForEvent('download'),control.click()]);return fs.readFile(await d.path());};
    const open=async(bytes)=>{await page.goto(origin);await label('Open project file').setInputFiles({name:'ridge.json',mimeType:'application/json',buffer:bytes});await page.locator('.geometry-3d-host canvas').waitFor();};
    const source=await fs.readFile(sourceFile), fit=await fs.readFile(fitFile);
    const base=JSON.parse(source),fitted=JSON.parse(fit).material_fit;
    await open(source);await page.locator('.geo-object-select').first().click();
    await page.getByText('Assign a measured material',{exact:true}).click();
    await label('Material source file').setInputFiles({name:'optical-film.json',mimeType:'application/json',buffer:fit});
    await b('Check measured fit').click();await page.getByText(/Held-out limits passed · maximum/).waitFor();
    await b('Apply fit to selected solid').click();await page.getByText(/Material assigned. Undo restores/).waitFor();
    const getProject=async()=>JSON.parse(await download(b('Save project file')));
    const applied=await getProject();assert.deepEqual(applied.material_library,[fitted]);assert.equal(applied.geometry.objects[0].material_id,fitted.material_id);
    await b('Undo').click();const undone=await getProject();
    assert.deepEqual(undone.geometry,base.geometry);assert.deepEqual(undone.material_library,[fitted]);
    await b('Redo').click();const restored=await getProject();assert.deepEqual(restored,applied);
    const project=Buffer.from(JSON.stringify(restored,null,2));await fs.writeFile(path.join(out,'assigned-project.json'),project);
    await open(project);await b('Studies & results').click();await page.getByText('Original measured material',{exact:true}).click();
    await b('Compare current material with fit').click();await page.getByText('Current material matches its recorded fit',{exact:true}).waitFor();
    const [admission]=await Promise.all([page.waitForResponse(r=>r.request().method()==='POST'&&new URL(r.url()).pathname.endsWith('/jobs')),b('Run field study').click()]);
    assert.ok(admission.ok(),await admission.text());const job=(await admission.json()).id;
    const trace=page.getByRole('region',{name:'Measured electric field at the point probe'});
    await trace.waitFor({timeout:240000});
    const response=await page.request.get(origin+'/api/jobs/'+job+'/layout-probe');assert.ok(response.ok(),await response.text());
    const value=await response.json(), m=value.metadata;
    assert.equal(m.solver,'meep');assert.equal(m.actual_device,'CPU');assert.equal(m.config.wavelength_um,.95);
    assert.equal(m.config.geometry.objects[0].material_id,fitted.material_id);
    assert.deepEqual(m.config.geometry.materials,restored.geometry.materials);
    const peaks=[0,1,2].map(k=>Math.max(...value.electric.map(row=>Math.abs(row[k]))));assert(peaks.every(v=>Number.isFinite(v)&&v>0));
    const bytes=await download(page.getByRole('link',{name:'Download run Python + notebook'}));
    await fs.writeFile(path.join(out,'native-replay.zip'),bytes);
    await trace.scrollIntoViewIfNeeded();await trace.screenshot({path:path.join(out,'desktop-trace.png')});
    await page.setViewportSize({width:390,height:844});await trace.scrollIntoViewIfNeeded();
    const rect=await trace.boundingBox();assert(rect.x>=-1&&rect.x+rect.width<=391);await trace.screenshot({path:path.join(out,'mobile-trace.png')});
    assert.deepEqual(errors,[]);assert.deepEqual(remote,[]);
    Object.assign(audit,{input_project_sha256:hash(source),input_measured_project_sha256:hash(fit),assigned_project_sha256:hash(project),
      original_material_sha256:fitted.material_sha256,undo_redo_exact:true,save_reopen_exact:true,temperature_K:fitted.inputs.table.temperature_K,
      job_id:job,solver:m.solver,actual_device:m.actual_device,grid:m.geometry_translation.grid,wavelength_um:m.config.wavelength_um,
      simulated_duration_fs:m.actual_duration_fs,actual_field_samples:value.times_fs.length,source_um:value.source_um,probe_um:value.position_um,
      maximum_abs_e_xyz:peaks,archive_sha256:hash(bytes),passed:true});
    await fs.writeFile(receipt,JSON.stringify(audit,null,2)+'\n');console.log(JSON.stringify(audit));
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
