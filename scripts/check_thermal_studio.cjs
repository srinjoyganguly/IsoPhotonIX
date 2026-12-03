/** Verify actual Meep heat accounting, admitted temperatures and masked runs in an isolated Studio. */
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const crypto = require('node:crypto');
const {chromium} = require('playwright');
const hash=b=>crypto.createHash('sha256').update(b).digest('hex');

async function main(){
  const [origin, receiptPath, imagePath]=process.argv.slice(2);
  assert.ok(['127.0.0.1','localhost'].includes(new URL(origin).hostname));
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
  const rows=[],errors=[];
  try {
    const page=await browser.newPage({viewport:{width:1400,height:1000},acceptDownloads:true});
    page.on('pageerror',e=>errors.push(e.message));
    const label=(n)=>page.getByLabel(n,{exact:true});
    const button=(n)=>page.getByRole('button',{name:n,exact:true});
    const combo=(n)=>page.getByRole('combobox',{name:n,exact:true});
    async function download(control){const [f]=await Promise.all([page.waitForEvent('download'),control.click()]);return fs.readFile(await f.path());}
    const study=async()=>button('Studies & results').click();
    await page.goto(origin);await label('Project name').fill('Film optical heat verification');
    await combo('Starting geometry').selectOption('film');await button('Create project').click();
    await page.locator('.geometry-3d-host canvas').waitFor();await study();
    await page.waitForFunction(()=>[...document.querySelectorAll('option')].some(o=>o.value==='meep/cpu'&&!o.disabled));
    await combo('Execution target').selectOption('meep/cpu');
    await label('Calculate steady film temperature').check();await combo('Illumination wavelength').selectOption('4');
    await label('Thermal conductivity (W/m/K)').fill('1.4');await label('Incident irradiance (W/m²)').fill('200000000');
    await button('Add study').click();
    const project=JSON.parse(await download(button('Save project file')));
    assert.equal(project.studies[0].settings.heat_flow.wavelength_index,4);
    assert.equal(project.studies[0].settings.heat_flow.irradiance_w_m2,2e8);
    for(const res of [192,48]){
      if(res===48){
        await button('Edit study').click();await label('Resolution (cells/µm)').fill('48');
        assert.equal(await label('Calculate steady film temperature').isChecked(),true);
        await button('Apply settings').click();
      }
      const response=page.waitForResponse(r=>r.request().method()==='POST'&&new URL(r.url()).pathname.endsWith('/jobs'));
      await button('Run causal-film study').click();
      const submit=await response;assert.ok(submit.ok(),await submit.text());
      const job=(await submit.json()).id;
      await page.getByText('Run status · completed',{exact:true}).waitFor({timeout:120000});
      const scope=page.getByRole('region',{name:'Optical absorption and steady temperature'});await scope.waitFor();
      const api=await page.request.get(origin+'/api/jobs/'+job+'/causal-film');assert.ok(api.ok());
      const record=await api.json(),h=record.heat_flow;assert.equal(record.metadata.resolution,res);assert.equal(h.qualified,res===192);
      if(res===192){
        await combo('Spatial observable').selectOption('temperature');
        await scope.getByRole('img',{name:'Predicted steady temperature through film'}).waitFor();
        const peak=Math.max(...h.face_temperature_k,...h.mid_temperature_k);
        await scope.getByText(Number(peak.toPrecision(7))+' K',{exact:true}).waitFor();
        await page.setViewportSize({width:390,height:850});await scope.scrollIntoViewIfNeeded();
        const box=await scope.boundingBox();assert.ok(box.x>=-1&&box.x+box.width<=391);
        await page.setViewportSize({width:1400,height:1000});
        if(imagePath)await scope.screenshot({path:imagePath});
        await combo('Spatial observable').selectOption('heat');
      } else{
        await scope.getByText(/Temperature withheld/).waitFor();
        assert.equal(await combo('Spatial observable').getByRole('option').count(),1);
      }
      const exported=await download(button('Export film spectrum JSON'));assert.deepEqual(JSON.parse(exported),record);
      const code=await download(page.getByRole('link',{name:'Download run Python + notebook'}));assert.equal(code.subarray(0,2).toString(),'PK');
      rows.push({job,resolution:res,meep_version:record.metadata.versions.meep,actual_device:record.metadata.actual_device,
        resolved:h.qualified,reasons:h.reasons,absolute_absorptance_residual:h.absolute_power_residual,
        integrated_absorptance:h.integrated_absorptance,flux_absorptance:h.flux_absorptance,
        peak_temperature_k:h.qualified?Math.max(...h.mid_temperature_k,...h.face_temperature_k):null,
        native_seconds:record.metadata.total_seconds,export_sha256:hash(exported),code_bundle_sha256:hash(code)});
    }
    assert.deepEqual(errors,[]);
    const report={schema:'isophotonix-film-heat-studio-verification-v1',desktop_width:1400,mobile_width:390,project_settings_persisted:true,
      user_created_study:true,actual_gpu_used:false,rendered_thermal_profile:true,failed_balance_temperature_withheld:true,
      api_equals_export:true,code_bundles_downloaded:true,rows};
    if(imagePath)report.screenshot_sha256=hash(await fs.readFile(imagePath));
    if(receiptPath)await fs.writeFile(receiptPath,JSON.stringify(report,null,2)+'\n',{flag:'wx'});
    console.log(JSON.stringify(report));
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
