/** Exercise a real full-vector mode from an installed Studio and inspect its native samples. */
const fs=require('node:fs/promises'),path=require('node:path'),crypto=require('node:crypto');
const assert=require('node:assert/strict'),{chromium}=require('playwright');
async function main(){
  const [origin,out,receipt]=process.argv.slice(2);
  assert.equal(new URL(origin).hostname,'127.0.0.1');
  await fs.mkdir(out,{recursive:true});
  const browser=await chromium.launch({channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined,headless:true});
  try{
    const page=await browser.newPage({viewport:{width:1440,height:980},acceptDownloads:true});
    const errors=[],remote=[];
    page.on('pageerror',e=>errors.push(e.message));
    page.on('request',r=>{if(/^https?:/.test(r.url())&&new URL(r.url()).origin!==origin)remote.push(r.url());});
    const label=name=>page.getByLabel(name,{exact:true}),button=name=>page.getByRole('button',{name,exact:true});
    const select=name=>page.getByRole('combobox',{name,exact:true});
    const download=async(control,file)=>{
      const [d]=await Promise.all([page.waitForEvent('download'),control.click()]);
      const bytes=await fs.readFile(await d.path());await fs.writeFile(path.join(out,file),bytes);
      return crypto.createHash('sha256').update(bytes).digest('hex');
    };
    await page.goto(origin);await label('Project name').fill('Verified finite rectangular mode');
    await select('Starting geometry').selectOption('vector');await button('Create project').click();
    await page.locator('.geometry-3d-host canvas').waitFor();await button('Studies & results').click();
    const add=button('Add study');
    assert.equal(await select('Cross-section execution target').inputValue(),'');assert(await add.isDisabled());
    await select('Cross-section execution target').selectOption('mpb/cpu');await select('Mode family').selectOption('quasi-TM');
    await label('Transverse cells per µm').fill('15');assert(await add.isDisabled());
    await label('Transverse cells per µm').fill('48');await add.click({timeout:180000});
    const projectHash=await download(button('Save project file'),'project.json');
    const [admission]=await Promise.all([page.waitForResponse(r=>r.request().method()==='POST'&&new URL(r.url()).pathname.endsWith('/jobs')),button('Run strip mode').click()]);
    assert.ok(admission.ok(),await admission.text());const job=(await admission.json()).id;
    const panel=page.getByRole('region',{name:'Measured rectangular strip mode'});
    await panel.waitFor({timeout:240000});const sample=panel.getByLabel('Physical field sample');
    const metrics=[],hashes={project:projectHash};
    for(const quantity of ['intensity','epsilon','power_x','Ex_imag','Ez_real','Hx_imag','Hz_real','Dz_real','Ez_abs','Ez_phase','Ex_phase']){
      const control=select('Displayed physical quantity');
      if(quantity!=='intensity')await control.selectOption(quantity);
      const expectedMap=await (await page.request.get(origin+'/api/jobs/'+job+'/strip-mode?quantity='+quantity)).json();
      assert.equal(expectedMap.quantity,quantity);await panel.locator('canvas').waitFor();
      // A quantity change replaces the canvas and resets its coordinate cursor.
      const y=Math.floor(expectedMap.y_um.length/2),z=Math.floor(expectedMap.z_um.length/2);
      await page.waitForFunction(v=>document.querySelector('[aria-label="Physical field sample"]')?.dataset.value===v,
        String(expectedMap.field[z][y]??'unresolved'));
      await label('y sample').focus();await page.keyboard.press('ArrowRight');
      await label('z sample').focus();await page.keyboard.press('ArrowLeft');
      assert.equal(await sample.getAttribute('data-value'),String(expectedMap.field[z-1][y+1]??'unresolved'));
      if(quantity==='Ez_abs'){
        await select('Colour scale').selectOption('fixed');await label('Scale maximum').fill('3.5');
        assert.equal(await sample.getAttribute('data-value'),String(expectedMap.field[z-1][y+1]));
        assert((await panel.getByLabel('Field colour scale').innerText()).includes('3.5'));
      }
      if(quantity.endsWith('_phase')){
        assert.equal(await select('Colour scale').count(),0);
        assert.equal(expectedMap.phase_support.relative_amplitude_floor,1e-4);
        assert((await panel.getByLabel('Field colour scale').innerText()).includes('3.14159'));
      }
      metrics.push({quantity,y_um:expectedMap.y_um[y+1],z_um:expectedMap.z_um[z-1],sample:expectedMap.field[z-1][y+1]});
    }
    await select('Displayed physical quantity').selectOption('Ez_abs');
    await page.getByLabel('Scale maximum').waitFor();assert.equal(await page.getByLabel('Scale maximum').inputValue(),'3.5');
    await label('Show designed core boundary').check();assert.equal(await panel.locator('.strip-core-outline').count(),1);
    await panel.getByText('Inspect a full-resolution line cut',{exact:true}).click();
    const cuts=[];
    for(const axis of ['y','z']){
      await select('Line-cut axis').selectOption(axis);
      const link=panel.getByRole('link',{name:'Download native line CSV'});await link.waitFor();
      await page.waitForFunction(a=>document.querySelector('a[download][href*="/strip-mode/cut"]')?.href.includes('axis='+a),axis);
      const url=await link.getAttribute('href'),csv=await download(link,'cut-'+axis+'.csv');
      const raw=await (await page.request.get(origin+url.replace('&format=csv',''))).json();
      const lines=(await fs.readFile(path.join(out,'cut-'+axis+'.csv'),'utf8')).trimEnd().split('\n');
      assert.equal(lines.length,raw.coordinate_um.length+1);
      assert.deepEqual(lines.slice(1).map(line=>Number(line.split(',')[3])),raw.values);
      cuts.push({axis,rows:raw.values.length,fixed_um:raw.sampled_um,sha256:csv});
    }
    const result=await (await page.request.get(origin+'/api/jobs/'+job+'/strip-mode')).json();
    assert.equal(result.metadata.actual_device,'CPU');assert.equal(result.metadata.config.family,'quasi-TM');
    assert.equal(result.metadata.metrics.qualified,true);assert.equal(result.metadata.config.resolution,48);
    const area=result.metadata.derived_interface_area_um2;
    assert.deepEqual(Object.keys(area).sort(),['all-faces','y-priority','z-priority']);
    assert(Object.values(area).every(v=>Number.isFinite(v)&&v>0));
    await panel.getByText(/Native nodal area .*interface-integrated area/).waitFor();
    hashes.export=await download(page.getByRole('link',{name:'Download run Python + notebook'}),'native.zip');
    await panel.scrollIntoViewIfNeeded();await panel.screenshot({path:path.join(out,'desktop.png')});
    await page.setViewportSize({width:390,height:844});await panel.scrollIntoViewIfNeeded();
    const box=await panel.boundingBox();assert(box.x>=-1&&box.x+box.width<=391);
    await panel.screenshot({path:path.join(out,'mobile.png')});assert.deepEqual(errors,[]);assert.deepEqual(remote,[]);
    const record={schema:'isophotonix-strip-vector-studio-v1',procedure:'scripts/check_strip_vector_studio.cjs',job_id:job,
      hashes,native_grid:result.metadata.grid_shape_yz,scientific_colour_scales:true,family:result.metadata.config.family,actual_device:result.metadata.actual_device,
      mode_metrics:result.metadata.metrics,interface_areas_um2:area,samples:metrics,cuts,explicit_target:true,invalid_mesh_rejected:true,mobile_fit:true,page_errors:errors,remote_requests:remote};
    await fs.writeFile(receipt,JSON.stringify(record,null,2)+'\n');console.log(job,record.native_grid,record.mode_metrics.n_eff);
  } finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
