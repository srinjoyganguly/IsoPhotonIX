/** Author a finite dispersive scene in Studio and compare its saved vector trace to the view. */
const assert=require('node:assert/strict');
const crypto=require('node:crypto');
const fs=require('node:fs/promises');
const {chromium}=require('playwright');
async function main(){
  const [origin,screenshot,receiptPath]=process.argv.slice(2);
  assert.ok(['127.0.0.1','localhost','[::1]'].includes(new URL(origin).hostname));
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
  try{
    const page=await browser.newPage({viewport:{width:1440,height:980},acceptDownloads:true});
    const errors=[]; page.on('pageerror',e=>errors.push(e.message));
    const label=name=>page.getByLabel(name,{exact:true}),button=name=>page.getByRole('button',{name,exact:true});
    const hash=x=>crypto.createHash('sha256').update(x).digest('hex');
    const selects=name=>page.getByRole('combobox',{name,exact:true});
    async function dl(control){const [item]=await Promise.all([page.waitForEvent('download'),control.click()]);return fs.readFile(await item.path());}
    await page.goto(origin);await label('Project name').fill('Patterned Lorentz guide browser verification');
    await selects('Starting geometry').selectOption('causal');await button('Create project').click();
    await page.locator('.geometry-3d-host canvas').waitFor();
    assert.equal(await page.locator('.geo-object-select').count(),2);
    await button('Studies & results').click();
    const add=button('Add study');
    assert.equal(await selects('Execution target').inputValue(),'');assert.ok(await add.isDisabled());
    assert.ok(await label('Record electric field at a point').isChecked());
    assert.ok(await label('Record electric field at a point').isDisabled());
    const route=selects('Execution target');
    await page.waitForFunction(()=>Array.from(document.querySelectorAll('.study-content option')).some(o=>o.value==='meep/cpu'&&!o.disabled),null,{timeout:180000});
    const options=await route.locator('option').evaluateAll(rows=>rows.map(o=>({value:o.value,disabled:o.disabled,label:o.textContent})));
    const fdtdx=options.filter(v=>v.value.startsWith('fdtdx/'));
    assert.equal(fdtdx.length,2);
    assert.ok(fdtdx.every(v=>!v.label.includes('unsupported')&&v.disabled===v.label.includes('unavailable')),JSON.stringify(options));
    await route.selectOption('meep/cpu');await label('Study name').fill('Edited point-probe measurement');
    const sampling=page.locator('select[name=sampling]');
    assert.equal(await sampling.inputValue(),'cell-center');assert.ok(await sampling.locator('option[value=yee-average]').evaluate(o=>o.disabled));
    await label('Resolution (cells/µm)').fill('16');
    await label('Probe X').fill('2.5');await page.getByRole('alert').filter({hasText:'Place the field probe'}).waitFor();assert.ok(await add.isDisabled());
    await label('Probe X').fill('.7');await page.getByText('The solver accepts the scene, source and physical probe.',{exact:true}).waitFor();
    await add.click();await page.getByText(/Electric-field probe at \(0.7, 0.15, 0\)/).waitFor();
    const project=JSON.parse(await dl(button('Save project file')));
    assert.deepEqual(project.studies[0].settings.field_probe_um,{x:.7,y:.15,z:0});
    assert.equal(project.geometry.objects.find(o=>o.kind==='polygon').holes.length,1);
    assert.equal(project.geometry.materials.length,2);
    assert.equal(project.geometry.materials[0].epsilon_inf,project.geometry.materials[1].epsilon_inf);
    assert.notEqual(project.geometry.materials[0].poles[0].delta_epsilon,project.geometry.materials[1].poles[0].delta_epsilon);
    await button('‹ Projects').click();await page.locator('.studio-recent button').filter({hasText:project.name}).click();
    await button('Studies & results').click();const fresh=JSON.parse(await dl(button('Save project file')));assert.deepEqual(fresh,project);
    const submitted=page.waitForResponse(r=>r.request().method()==='POST'&&new URL(r.url()).pathname.endsWith('/jobs'));
    await button('Run field study').click();const admission=await submitted;assert.ok(admission.ok(),await admission.text());
    const job=(await admission.json()).id;
    await page.getByText('Run status · completed',{exact:true}).waitFor({timeout:240000});
    const trace=page.getByRole('region',{name:'Measured electric field at the point probe'});await trace.waitFor({timeout:30000});
    const r=await page.request.get(origin+'/api/jobs/'+job+'/layout-probe');assert.ok(r.ok(),await r.text());const result=await r.json();
    assert.equal(result.metadata.actual_device,'CPU');assert.deepEqual(result.position_um,{x:.7,y:.15,z:0});
    assert.equal(result.metadata.config.resolution,16);
    assert.deepEqual(result.field_components,['Ex','Ey','Ez']);assert.ok(result.times_fs.length>15);
    assert.equal(result.times_fs.length,result.electric.length);assert.ok(result.electric.flat().every(Number.isFinite));
    assert.ok(result.times_fs.every((v,i)=>i===0||v>result.times_fs[i-1]));
    const maxima=result.field_components.map((_,k)=>Math.max(...result.electric.map(row=>Math.abs(row[k]))));
    assert.ok(maxima.every(v=>v>0));
    const recorded=[];
    for(const key of ['Home','End','ArrowLeft']){
      await label('Probe time sample').focus();await label('Probe time sample').press(key);
      const i=Number(await label('Probe time sample').inputValue());
      if(key==='Home')assert.equal(i,0);if(key==='End')assert.equal(i,result.times_fs.length-1);
      assert.equal(Number(await trace.locator('[data-probe-time]').getAttribute('data-probe-time')),result.times_fs[i]);
      for(let k=0;k<3;k++){
        await selects('Probe component').selectOption(String(k));
        const cell=trace.locator('[data-probe-component='+result.field_components[k]+']');assert.equal(Number(await cell.getAttribute('data-value')),result.electric[i][k]);
        assert.equal(await cell.innerText(),String(Number(result.electric[i][k].toPrecision(7))));
      }
      recorded.push({i,time_fs:result.times_fs[i],electric:result.electric[i]});
    }
    const raw=await dl(button('Export probe trace JSON'));assert.deepEqual(JSON.parse(raw),result);
    await selects('3D slice plane').selectOption('yz');await page.locator('.slice3d-canvas[data-plane=yz]').waitFor();
    const measured=await page.request.get(origin+'/api/jobs/'+job+'/volume');assert.ok(measured.ok());
    const native=await measured.json();assert.deepEqual(native.metadata.field_probe.position_um,result.position_um);
    const bundle=await dl(page.getByRole('link',{name:'Download run Python + notebook'}));assert.equal(bundle.subarray(0,2).toString(),'PK');
    for(const name of ['.ipynb','.py','project.json','bundle-manifest.json'])assert.ok(bundle.toString('latin1').includes(name));
    await page.setViewportSize({width:390,height:850});await trace.scrollIntoViewIfNeeded();
    const dim=await trace.evaluate(el=>{const r=el.getBoundingClientRect();return [r.left,r.right,window.innerWidth];});assert.ok(dim[0]>=-1&&dim[1]<=dim[2]+1,JSON.stringify(dim));
    await page.setViewportSize({width:1440,height:980});await selects('Probe component').selectOption('1');await label('Probe time sample').focus();await label('Probe time sample').press('Home');
    if(screenshot)await trace.screenshot({path:screenshot});
    assert.deepEqual(errors,[]);
    const report={schema:'isophotonix-causal-layout-probe-studio-v1',procedure:'scripts/check_layout_probe_studio.cjs',job_id:job,
      native_study:result.metadata.config,solver:result.metadata.solver,actual_device:result.metadata.actual_device,
      probe_um:result.position_um,actual_source_um:result.source_um,measured_times:result.times_fs.length,maximum_abs_components:maxima,
      recorded_samples:recorded,time_range_fs:[result.times_fs[0],result.times_fs.at(-1)],field_component_order:result.field_components,
      trace_export_sha256:hash(raw),bundle_sha256:hash(bundle),screenshot_sha256:screenshot?hash(await fs.readFile(screenshot)):null,
      checked:{unsupported_targets_disabled:true,probe_admission_and_recovery:true,save_reopen:true,actual_yz_field_slice:true,
        mobile_width_px:390,desktop_width_px:1440,native_vector_readouts:true,trace_json_and_runnable_bundle:true}};
    if(receiptPath)await fs.writeFile(receiptPath,JSON.stringify(report,null,2)+'\n');
    console.log(JSON.stringify(report));
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
