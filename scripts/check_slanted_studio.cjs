/** Exercise the installed editable slanted grating and its actual signed transmitted order. */
const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const crypto=require('node:crypto');
const {chromium}=require('playwright');

async function main(){
  const [origin,archive,screenshot,receipt]=process.argv.slice(2);
  assert.equal(new URL(origin).hostname,'127.0.0.1');
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
  try{
    const page=await browser.newPage({viewport:{width:1440,height:1000}});
    const failures=[];
    page.on('pageerror',e=>failures.push(e.message));
    const label=name=>page.getByLabel(name,{exact:true});
    const select=name=>page.getByRole('combobox',{name,exact:true});
    const button=name=>page.getByRole('button',{name,exact:true});
    await page.goto(origin);
    await label('Project name').fill('Surface-relief input grating');
    await select('Starting geometry').selectOption('slanted');
    await select('Reference geometry').selectOption('initial');
    assert.equal(Number(await label('Ridge height (µm)').inputValue()),.3);
    await select('Reference geometry').selectOption('optimized');
    assert.equal(Number(await label('Ridge fill fraction').inputValue()),.6008638790721254);
    assert.equal(await select('Execution target').inputValue(),'');
    await label('Horizontal slices').fill('24');
    await select('Execution target').selectOption('cpu');
    await button('Create project').click();
    await page.locator('.geometry-3d-host canvas').waitFor();
    async function download(element){
      const task=page.waitForEvent('download');
      await element.click();
      return fs.readFile(await (await task).path());
    }
    const saved=JSON.parse(await download(button('Save project file')));
    const preset=saved.studies[0];
    assert.equal(preset.settings.device,'cpu');
    assert.equal(preset.settings.study_type,'periodic-te');
    assert.ok(saved.geometry.objects.length>24);
    await button('Studies & results').click();
    await label('Periodic geometry check').waitFor();
    const run=page.waitForResponse(r=>r.request().method()==='POST'&&new URL(r.url()).pathname.endsWith('/jobs'));
    await button('Run diffraction study').click();
    const id=(await (await run).json()).id;
    await page.getByText('Run status · completed',{exact:true}).waitFor({timeout:120000});
    const panel=label('Measured diffraction orders and fields');
    await panel.waitFor();
    const raw=await download(button('Export diffraction data JSON'));
    const response=await page.request.get(origin+'/api/jobs/'+id+'/periodic');
    const data=await response.json();
    assert.deepEqual(JSON.parse(raw),data);
    const row=data.samples[0],order=data.orders.indexOf(-1);
    assert.ok(row.valid&&Math.abs(row.order_T[order]-.9469049454004812)<.01);
    assert.equal(data.metadata.config.layers.length,24);
    assert.equal(data.field.component,'Ey');
    const passport=await (await page.request.get(origin+'/api/jobs/'+id+'/passport')).json();
    assert.deepEqual(passport.numerical.field_shape,[data.field.depth_um.length,data.field.x_um.length]);
    const code=await download(page.getByRole('link',{name:'Download run Python + notebook',exact:true}));
    await fs.writeFile(archive,code);
    await page.setViewportSize({width:390,height:844});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth+1));
    await page.setViewportSize({width:1440,height:1000});
    await panel.screenshot({path:screenshot});
    assert.deepEqual(failures,[]);
    const report={schema:'isophotonix-slanted-studio',job:id,requested_slices:24,
      editable_solids:saved.geometry.objects.length,device:data.metadata.actual_device,
      native_order_minus_one:row.order_T[order],reference:.9469049454004812,balance:Math.abs(1-row.R-row.T),
      field_shape:passport.numerical.field_shape,source_sha256:crypto.createHash('sha256').update(code).digest('hex'),
      viewports:[[1440,1000],[390,844]],verified_project_json:true,verified_result_api:true,
      native_coordinates:passport.numerical.components,solver_timings:data.metadata.timings};
    await fs.writeFile(receipt,JSON.stringify(report,null,2)+'\n');
    console.log(JSON.stringify(report));
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
