/** Reopen the measured silicon ridge and explicitly select the finite 3D FDTDX target in Studio. */
const fs=require('node:fs/promises'),path=require('node:path'),crypto=require('node:crypto');
const assert=require('node:assert/strict'),{chromium}=require('playwright');
async function main(){
  const [origin,projectPath,out,target,receipt]=process.argv.slice(2);
  assert.equal(new URL(origin).hostname,'127.0.0.1');assert(['cpu','gpu'].includes(target));
  const project=JSON.parse(await fs.readFile(projectPath));
  const browser=await chromium.launch({channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined,headless:true});
  const errors=[],external=[];
  try{
    const page=await browser.newPage({viewport:{width:1440,height:940},acceptDownloads:true});
    page.on('pageerror',e=>errors.push(e.message));page.on('request',r=>{if(/^https?:/.test(r.url())&&new URL(r.url()).origin!==origin)external.push(r.url());});
    const b=n=>page.getByRole('button',{name:n,exact:true});
    await page.goto(origin);await page.getByLabel('Open project file',{exact:true}).setInputFiles({name:'measured-ridge.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(project))});
    await b('Studies & results').click();await b('Edit study').click();
    const select=page.getByRole('combobox',{name:'Execution target',exact:true});
    await select.selectOption('fdtdx/'+target);await page.getByText('The solver accepts the scene, source and physical probe.',{exact:true}).waitFor({timeout:90000});
    await b('Apply settings').click();
    const [r]=await Promise.all([page.waitForResponse(r=>r.request().method()==='POST'&&new URL(r.url()).pathname.endsWith('/jobs')),b('Run field study').click()]);
    assert(r.ok(),await r.text());const {id}=await r.json();
    const outcome=page.getByText(/^Run status · (completed|failed|interrupted|cancelled)$/);
    await outcome.waitFor({timeout:360000});
    assert.equal(await outcome.innerText(),'Run status · completed','Inspect the failed native job '+id);
    const trace=page.getByRole('region',{name:'Measured electric field at the point probe'});await trace.waitFor();
    const response=await page.request.get(origin+'/api/jobs/'+id+'/layout-probe');assert(response.ok(),await response.text());
    const value=await response.json(),m=value.metadata;assert.equal(m.config.solver,'fdtdx');assert.equal(m.config.device,target);
    assert(target==='cpu'?/^cpu/i.test(m.actual_device):/^cuda/i.test(m.actual_device));assert(target!=='gpu'||/NVIDIA/i.test(m.device_name));
    assert.deepEqual(m.config.geometry,project.geometry);assert(m.source.current_check);
    const [d]=await Promise.all([page.waitForEvent('download'),page.getByRole('link',{name:'Download run Python + notebook'}).click()]);
    const bytes=await fs.readFile(await d.path());await fs.writeFile(path.join(out,'fdtdx-'+target+'-replay.zip'),bytes);
    const field=value.electric;const peaks=[0,1,2].map(k=>Math.max(...field.map(q=>Math.abs(q[k]))));assert(peaks.every(v=>Number.isFinite(v)&&v>0));
    await trace.scrollIntoViewIfNeeded();await trace.screenshot({path:path.join(out,'fdtdx-'+target+'-trace.png')});
    assert.deepEqual(errors,[]);assert.deepEqual(external,[]);
    const summary={procedure:'scripts/check_material_library_fdtdx.cjs',job_id:id,config_solver:m.config.solver,explicit_target:target,actual_device:m.actual_device,device_name:m.device_name,
      compiled_field_shape:m.geometry_translation.grid,time_steps:m.time_steps,actual_duration_fs:m.actual_duration_fs,material_fit_sha256:project.material_library[0].material_sha256,
      current_check:m.source.current_check,material_probes:m.material_probes,update:m.dispersive_update,
      max_abs_xyze:peaks,measured_samples:field.length,performance:m.performance,replay_sha256:crypto.createHash('sha256').update(bytes).digest('hex')};
    await fs.writeFile(receipt,JSON.stringify(summary,null,2)+'\n');console.log(id,m.actual_device,field.length,peaks);
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
