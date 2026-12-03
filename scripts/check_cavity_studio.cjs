/** Exercise passive and active DBR projects on an isolated installed Studio. */
const assert=require('node:assert/strict'),fs=require('node:fs/promises'),crypto=require('node:crypto');
const {chromium}=require('playwright');
const hash=b=>crypto.createHash('sha256').update(b).digest('hex');
async function main(){
  const [origin,reportPath,imagePath]=process.argv.slice(2);assert.ok(['127.0.0.1','localhost'].includes(new URL(origin).hostname));
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
  try{
    const page=await browser.newPage({viewport:{width:1440,height:1000},acceptDownloads:true});const errors=[],rows=[];
    page.on('pageerror',e=>errors.push(e.message));
    const button=name=>page.getByRole('button',{name,exact:true}),label=name=>page.getByLabel(name,{exact:true});
    const select=name=>page.getByRole('combobox',{name,exact:true});
    async function download(control){const [v]=await Promise.all([page.waitForEvent('download'),control.click()]);return fs.readFile(await v.path());}
    await page.goto(origin);await label('Project name').fill('Verified DBR leakage and gain');
    await select('Starting geometry').selectOption('dbr');
    const wizardPairs=await select('Front mirror pairs').count();
    if(wizardPairs){await select('Front mirror pairs').selectOption('3');await select('Rear mirror pairs').selectOption('2');}
    await button('Create project').click();await page.locator('.geometry-3d-host canvas').waitFor();
    await button('Studies & results').click();assert.ok(await button('Add study').isDisabled());
    await page.waitForFunction(()=>[...document.querySelectorAll('option')].some(o=>o.value==='meep/cpu'&&!o.disabled));
    await select('Execution target').selectOption('meep/cpu');await label('Core D conductivity (c/µm)').fill('-1');
    await page.waitForFunction(()=>document.querySelectorAll('[role=alert]').length>0);
    assert.ok(await button('Add study').isDisabled());
    await label('Core D conductivity (c/µm)').fill('.04');
    await button('Add study').click();
    for(const active of [false,true]){
      if(active){
        await button('Edit study').click();await label('Model single-mode carrier and photon dynamics').check();
        await label('Current density sweep (A/m², comma-separated)').fill('20000000, 10000000');
        await page.getByRole('alert').filter({hasText:'strictly increasing'}).waitFor();assert.ok(await button('Apply settings').isDisabled());
        await label('Current density sweep (A/m², comma-separated)').fill('0, 10000000, 30000000, 60000000, 80000000');
        await button('Apply settings').click();
      }
      const project=JSON.parse(await download(button('Save project file')));
      assert.equal(!!project.studies[0].settings.active_model,active);
      const got=page.waitForResponse(r=>r.request().method()==='POST'&&new URL(r.url()).pathname.endsWith('/jobs'));
      await button('Run cavity study').click();const submitted=await got;assert.ok(submitted.ok(),await submitted.text());
      const job=(await submitted.json()).id;
      await page.getByText('Run status · completed',{exact:true}).waitFor({timeout:120000});
      const panel=page.getByRole('region',{name:'DBR cavity measurement'});await panel.waitFor();
      const api=await page.request.get(origin+'/api/jobs/'+job+'/cavity-loss');assert.ok(api.ok());const r=await api.json();
      assert.ok(r.qualified);assert.equal(!!r.active_model,active);assert.equal(r.metadata.actual_device,'CPU');assert.ok(r.windows.length===3);
      if(wizardPairs)assert.deepEqual([r.left_pairs,r.right_pairs],[3,2]);
      for(let j=0;j<3;j++){
        await select('Source-free fit window').selectOption(String(j));
        await panel.getByText(String(Number(r.windows[j].q.toPrecision(7))),{exact:true}).waitFor();
      }
      for(const key of ['escape_front','escape_rear','absorption_core','electromagnetic_energy','field','probe_ex'])
        await select('Measured cavity observable').selectOption(key);
      if(active){
        const laser=page.getByRole('region',{name:'Effective carrier and photon model'});await laser.waitFor();
        await laser.getByText(Number((r.active_model.threshold_current_density_a_m2/1e7).toPrecision(7))+' kA/cm²',{exact:true}).waitFor();
        for(const key of ['left','right','carriers','photons'])await select('Modeled output').selectOption(key);
        await laser.getByRole('img',{name:'Modeled photon sheet density'}).waitFor();
        await page.setViewportSize({width:390,height:850});await laser.scrollIntoViewIfNeeded();const box=await laser.boundingBox();assert.ok(box.x>=-1&&box.x+box.width<=391);
        await page.setViewportSize({width:1440,height:1000});await select('Modeled output').selectOption('right');
        if(imagePath)await laser.screenshot({path:imagePath});
      }
      const raw=await download(button('Export cavity measurement JSON'));assert.deepEqual(JSON.parse(raw),r);
      const bundle=await download(page.getByRole('link',{name:'Download run Python + notebook'}));
      for(const token of ['.py','.ipynb','project.json'])assert.ok(bundle.toString('latin1').includes(token));
      const files=await download(page.getByRole('link',{name:'Download results'}));assert.equal(files.subarray(0,2).toString(),'PK');
      rows.push({job,active,actual_device:r.metadata.actual_device,front_pairs:r.left_pairs,rear_pairs:r.right_pairs,
        q:r.windows[1].q,reference_q:r.reference.q,loss_shares:r.windows[1].energy_loss_fractions,threshold_a_m2:r.active_model?.threshold_current_density_a_m2??null,
        measured_seconds:r.metadata.wall_seconds,model_seconds:r.active_model?.compute_seconds??null,result_sha256:hash(raw),code_sha256:hash(bundle),result_bundle_sha256:hash(files)});
    }
    const missing=await page.request.get(origin+'/api/jobs/00000000000000000000000000000000/cavity-loss');assert.equal(missing.status(),404);
    assert.deepEqual(errors,[]);
    const receipt={schema:'isophotonix-dbr-studio-verification-v1',rows,explicit_target:true,invalid_geometry_settings_rejected:true,
      native_energy_plots:true,all_three_fit_windows:true,invalid_active_currents_rejected:true,accessible_plot_and_form_labels:true,
      results_and_code_downloads:true,mobile_width_px:390,desktop_width_px:1440,missing_http_status:404,pair_selector_present:!!wizardPairs};
    if(imagePath)receipt.screenshot_sha256=hash(await fs.readFile(imagePath));
    if(reportPath)await fs.writeFile(reportPath,JSON.stringify(receipt,null,2)+'\n',{flag:'wx'});
    console.log(JSON.stringify(receipt));
  }finally{await browser.close();}
}
main().catch(err=>{console.error(err);process.exitCode=1;});
