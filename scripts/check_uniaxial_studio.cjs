/** Inspect and optionally run a real, finite optical tensor in the isolated installed Studio. */
const assert=require('node:assert/strict');
const crypto=require('node:crypto');
const fs=require('node:fs/promises');
const {chromium}=require('playwright');
const sha=data=>crypto.createHash('sha256').update(data).digest('hex');

async function main(){
  const [origin,receipt,mode='author']=process.argv.slice(2);
  assert.ok(['author','measure'].includes(mode));
  assert.ok(['127.0.0.1','localhost','[::1]'].includes(new URL(origin).hostname));
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
  try{
    const page=await browser.newPage({viewport:{width:1440,height:980},acceptDownloads:true});
    const errors=[];page.on('pageerror',e=>errors.push(e.message));
    const label=name=>page.getByLabel(name,{exact:true});
    const combo=name=>page.getByRole('combobox',{name,exact:true});
    const button=name=>page.getByRole('button',{name,exact:true});
    async function download(control){
      const [item]=await Promise.all([page.waitForEvent('download'),control.click()]);
      return fs.readFile(await item.path());
    }
    await page.goto(origin);
    const name='Finite crystal browser proof '+mode;
    await label('Project name').fill(name);await combo('Starting geometry').selectOption('uniaxial');
    await button('Create project').click();await page.locator('.geometry-3d-host canvas').waitFor();
    const objects=page.locator('.geo-object-select');assert.equal(await objects.count(),2);
    await objects.first().click();await button('Edit assigned material').click();
    assert.equal(await label('Custom material model').inputValue(),'uniaxial');
    const phi=label('Azimuth from +x (°)'),theta=label('Polar angle from +z (°)');
    assert.equal(await theta.inputValue(),'58');assert.equal(await phi.inputValue(),'35');
    await phi.fill('32');await button('Update shared material').click();
    let changed=JSON.parse(await download(button('Save project file')));
    assert.equal(changed.geometry.materials.find(m=>m.id==='guide-crystal').azimuth_deg,32);
    await button('Edit assigned material').click();await phi.fill('35');await button('Update shared material').click();
    await button('Studies & results').click();const route=combo('Execution target');
    assert.equal(await route.inputValue(),'');assert.ok(await button('Add study').isDisabled());
    assert.ok(await label('Record electric field at a point').isChecked());
    assert.ok(await label('Record electric field at a point').isDisabled());
    await page.waitForFunction(()=>Array.from(document.querySelectorAll('.study-content option')).some(o=>o.value==='meep/cpu'&&!o.disabled),null,{timeout:180000});
    const routes=await route.locator('option').evaluateAll(opts=>opts.map(o=>({value:o.value,disabled:o.disabled})));
    assert.ok(routes.some(o=>o.value==='fdtdx/cuda'||o.value==='fdtdx/gpu'));
    assert.ok(routes.filter(x=>x.value.startsWith('fdtdx')).every(x=>x.disabled));
    await route.selectOption('meep/cpu');
    const sampling=page.locator('select[name=sampling]');assert.equal(await sampling.inputValue(),'cell-center');
    assert.ok(await sampling.locator('option[value=yee-average]').evaluate(o=>o.disabled));
    await label('Study name').fill('Finite crystal vector probe');
    await label('Resolution (cells/µm)').fill('24');
    await page.getByText('The solver accepts the scene, source and physical probe.',{exact:true}).waitFor();
    await button('Add study').click();const original=JSON.parse(await download(button('Save project file')));
    assert.equal(original.geometry.materials.find(m=>m.id==='guide-crystal').azimuth_deg,35);
    assert.equal(original.studies[0].settings.resolution,24);
    await button('‹ Projects').click();await page.locator('.studio-recent button').filter({hasText:name}).click();
    await button('Studies & results').click();
    assert.deepEqual(JSON.parse(await download(button('Save project file'))),original);
    const report={schema:'isophotonix-uniaxial-studio',version:1,authoring:{optic_axis_edited_and_restored:true,project_save_reopen:true,targets:routes,
      geometry_objects:original.geometry.objects.map(x=>x.id),settings:original.studies[0].settings}};
    if(mode==='measure'){
      const sent=page.waitForResponse(r=>r.request().method()==='POST'&&new URL(r.url()).pathname.endsWith('/jobs'));
      await button('Run field study').click();const admitted=await sent;assert.ok(admitted.ok(),await admitted.text());
      const job=(await admitted.json()).id;
      await page.getByText('Run status · completed',{exact:true}).waitFor({timeout:360000});
      const trace=page.getByRole('region',{name:'Measured electric field at the point probe'});await trace.waitFor({timeout:45000});
      const resp=await page.request.get(origin+'/api/jobs/'+job+'/layout-probe');assert.ok(resp.ok(),await resp.text());
      const data=await resp.json();assert.equal(data.metadata.actual_device,'CPU');assert.equal(data.dielectric_tensors.length,2);
      const tensors=trace.getByRole('region',{name:'Constitutive tensor samples'});await tensors.waitFor();
      const tables={};
      for(const row of data.dielectric_tensors){
        const detail=tensors.locator('details').filter({hasText:row.object_id});
        await detail.locator('summary').click();
        const cells=await detail.getByRole('cell').allInnerTexts();
        assert.deepEqual(cells,row.epsilon_relative_xyz.flat().map(v=>String(Number(v.toPrecision(7)))));
        assert.ok(row.maximum_inverse_error<=1e-7);assert.ok(row.homogeneous_cells>0);
        tables[row.object_id]={material_id:row.material_id,measured_inverse_max_error:row.maximum_inverse_error,epsilon:row.epsilon_relative_xyz};
      }
      await label('Probe time sample').focus();await label('Probe time sample').press('End');
      const last=data.electric.at(-1);
      for(const [i,component] of data.field_components.entries()){
        await combo('Probe component').selectOption(String(i));
        assert.equal(Number(await trace.locator('[data-probe-component='+component+']').getAttribute('data-value')),last[i]);
      }
      const saved=await download(button('Export probe trace JSON'));assert.deepEqual(JSON.parse(saved),data);
      const bundle=await download(page.getByRole('link',{name:'Download run Python + notebook'}));assert.equal(bundle.subarray(0,2).toString(),'PK');
      await page.setViewportSize({width:390,height:850});
      const box=await tensors.boundingBox();assert.ok(box.x>=-1&&box.x+box.width<=391);
      report.measured={job,device:data.metadata.actual_device,tensors:tables,probe_um:data.position_um,source_um:data.source_um,
        sample_count:data.times_fs.length,final_probe_sample:last,trace_sha256:sha(saved),bundle_sha256:sha(bundle),responsive_width_px:390};
    }
    assert.deepEqual(errors,[]);
    await fs.writeFile(receipt,JSON.stringify(report,null,2)+'\n',{flag:'wx'});
    console.log(JSON.stringify({mode,job:report.measured?.job,checked:true}));
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
