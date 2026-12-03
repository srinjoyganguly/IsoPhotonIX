/** Check a real, locally installed GDS-to-etched-waveguide project through the browser and downloadable run. */
const {chromium}=require('playwright');
const fs=require('node:fs/promises');
const assert=require('node:assert/strict');
const crypto=require('node:crypto');
const path=require('node:path');
const sha=b=>crypto.createHash('sha256').update(b).digest('hex');

async function main(){
  const [origin,file,fixtures]=process.argv.slice(2);
  assert.ok(['127.0.0.1','localhost'].includes(new URL(origin).hostname));
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
  try{
    const page=await browser.newPage({viewport:{width:1440,height:960},acceptDownloads:true});
    const errors=[];page.on('pageerror',e=>errors.push(e.message));
    const label=n=>page.getByLabel(n,{exact:true}),button=n=>page.getByRole('button',{name:n,exact:true});
    const combo=n=>page.getByRole('combobox',{name:n,exact:true});
    const download=async(control)=>{const [d]=await Promise.all([page.waitForEvent('download'),control.click()]);return fs.readFile(await d.path());};
    await page.goto(origin);await label('Project name').fill('Measured etched rib');
    await combo('Starting geometry').selectOption('etched');
    await label('Protected mask width (µm)').waitFor();
    assert.equal(await combo('Execution target').inputValue(),'');assert.ok(await button('Create project').isDisabled());
    await combo('Execution target').selectOption('meep/cpu');
    await label('Sidewall angle from vertical (°)').fill('-60');
    await button('Preview fabricated geometry').click();await page.getByRole('alert').filter({hasText:'pinch'}).waitFor();
    assert.ok(await button('Create project').isDisabled());
    await label('Sidewall angle from vertical (°)').fill('15');await label('Grid cells per µm').fill('32');
    await button('Preview fabricated geometry').click();
    await page.getByText(/Exceeds the 8% occupancy criterion/).waitFor();
    const fine=JSON.parse(await download(button('Download fabrication record')));assert.equal(fine.report.design_grid.within_eight_percent,false);
    await page.getByText('Use a local GDS mask',{exact:true}).click();
    await label('Protected GDS mask').setInputFiles(path.join(fixtures,'protected-strip.gds'));
    await button('Preview fabricated geometry').click();await page.getByRole('alert').filter({hasText:'both'}).waitFor();
    await label('Process stack JSON').setInputFiles(path.join(fixtures,'process.json'));
    await label('Grid cells per µm').fill('24');await button('Preview fabricated geometry').click();
    const preview=page.getByRole('region',{name:'Fabrication preview'});await preview.waitFor();
    const record=JSON.parse(await download(button('Download fabrication record')));
    assert.equal(record.mask_provenance.gds_sha256,sha(await fs.readFile(path.join(fixtures,'protected-strip.gds'))));
    assert.equal(record.recipe.rails[0].mask_width_um,.624); // Two snapped edges at ±312 nm in 1 nm database units.
    assert.ok(Math.abs(record.report.rails[0].top_width_um-.644)<1e-12);
    assert.ok(Math.abs(record.report.rails[0].base_width_um-.777974596215561)<1e-12);
    await page.setViewportSize({width:390,height:860});const box=await preview.boundingBox();assert.ok(box.x>=-1&&box.x+box.width<=391);
    await page.setViewportSize({width:1440,height:960});await button('Create project').click();
    await page.locator('.geometry-3d-host canvas').waitFor();
    const project=JSON.parse(await download(button('Save project file')));
    assert.deepEqual(project.geometry.objects.map(o=>o.kind),['box','polygon']);assert.equal(project.studies.length,1);
    await button('‹ Projects').click();await page.locator('.studio-recent button').filter({hasText:'Measured etched rib'}).click();
    assert.deepEqual(JSON.parse(await download(button('Save project file'))),project);
    await button('Studies & results').click();
    const creating=page.waitForResponse(r=>r.request().method()==='POST'&&new URL(r.url()).pathname.endsWith('/jobs'));
    await button('Run field study').click({timeout:120000});const creation=await creating;assert.ok(creation.ok(),await creation.text());
    const job=(await creation.json()).id;
    await page.getByText('Run status · completed',{exact:true}).waitFor({timeout:240000});
    const view=page.getByRole('region',{name:'Measured electric field at the point probe'});await view.waitFor({timeout:30000});
    const trace=JSON.parse(await download(button('Export probe trace JSON')));
    assert.ok(trace.electric.some(row=>row.some(v=>v!==0)));assert.equal(trace.metadata.actual_device,'CPU');
    const bundle=await download(page.getByRole('link',{name:'Download run Python + notebook'}));assert.equal(bundle.subarray(0,2).toString(),'PK');
    assert.deepEqual(errors,[]);
    const report={schema:'isophotonix-etched-profile-studio',version:1,explicit_target:true,refused_pinched_rail:true,refused_orphan_mask:true,
      displayed_fine_grid_occupancy_failure:true,small_screen_width_px:390,mask_sha256:record.mask_provenance.gds_sha256,
      recent_project_reopened:true,design_grid:record.report.design_grid,drawn_rails:record.report.rails,
      measured:{job,actual_device:trace.metadata.actual_device,probe_um:trace.position_um,samples:trace.times_fs.length,
                bundle_sha256:sha(bundle),nonzero_field:true},browser_errors:errors};
    await fs.writeFile(file,JSON.stringify(report,null,2)+'\n',{flag:'wx'});console.log(JSON.stringify(report.measured));
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
