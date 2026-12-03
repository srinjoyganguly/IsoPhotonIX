/** Exercise a real local measured-material study through the installed browser, including code export. */
const fs=require('node:fs/promises');
const path=require('node:path');
const assert=require('node:assert/strict');
const {chromium}=require('playwright');

async function run(){
  const [origin,out]=process.argv.slice(2);
  assert.equal(new URL(origin).hostname,'127.0.0.1');
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
  try{
    const page=await browser.newPage({viewport:{width:1440,height:1000},acceptDownloads:true});
    const errors=[],external=[];
    page.on('pageerror',e=>errors.push(e.message));
    page.on('request',r=>{if(/^https?:/.test(r.url())&&new URL(r.url()).origin!==origin)external.push(r.url());});
    const label=name=>page.getByLabel(name);
    const button=name=>page.getByRole('button',{name,exact:true});
    async function save(b,file){
      const [download]=await Promise.all([page.waitForEvent('download'),b.click()]);
      await download.saveAs(path.join(out,file));
    }
    await page.goto(origin);
    await label('Project name').fill('Measured silicon film');
    await label('Starting geometry').selectOption('fit');
    await button('Evaluate held-out wavelengths').click();
    await page.getByRole('heading',{name:'Held-out limits missed'}).waitFor();
    await label('Execution target').selectOption('meep/cpu');
    assert.ok(await button('Prepare film project').isDisabled());
    await label('Use this failed fit for an exploratory film').check();
    assert.ok(await button('Prepare film project').isEnabled());
    await label('Pole frequencies').selectOption('continuous-variable-projection');
    await label('Absorption weighting').selectOption('absolute-and-relative');
    await button('Evaluate held-out wavelengths').click();
    await page.getByRole('heading',{name:'Held-out limits passed'}).waitFor();
    await page.getByText(/oscillator parameters missed/).waitFor();
    await save(button('Export fit Python and notebook'),'fit.zip');
    await label('Minimum wavelength (µm)').fill('0.81');await label('Maximum wavelength (µm)').fill('0.95');
    await label('Cells per µm').fill('256');
    await label('Film interface sampling').selectOption('tangential-cell-average');
    await button('Prepare film project').click();
    await page.getByRole('region',{name:'Held-out fit results'}).screenshot({path:path.join(out,'material-fit.png')});
    const creation=button('Create project');
    await creation.click();
    await save(button('Save project file'),'project.json');
    const project=JSON.parse(await fs.readFile(path.join(out,'project.json'),'utf8'));
    assert.ok(project.material_fit);assert.equal(project.material_fit.exploratory_override,false);
    assert.equal(project.studies[0].settings.interface_sampling,'tangential-cell-average');
    await button('Studies & results').click();
    await page.locator('summary',{hasText:'Original measured material'}).click();
    await button('Compare current material with fit').click();
    await page.getByText('Current material matches its recorded fit',{exact:true}).waitFor();
    const [submitted]=await Promise.all([page.waitForResponse(r=>r.request().method()==='POST'&&new URL(r.url()).pathname.endsWith('/jobs')),
      button('Run causal-film study').click()]);
    assert.ok(submitted.ok(),await submitted.text());const job=(await submitted.json()).id;
    const view=page.getByRole('region',{name:'Measured and analytic film response'});
    await view.waitFor({timeout:180000});
    const native=await(await page.request.get(origin+'/api/jobs/'+job+'/causal-film')).json();
    assert.ok(native.valid_bin.every(Boolean));assert.equal(native.metadata.actual_device.toLowerCase(),'cpu');
    assert.equal(native.metadata.interface_sampling,'tangential-cell-average');
    await view.scrollIntoViewIfNeeded();await view.screenshot({path:path.join(out,'film-spectrum.png')});
    await page.setViewportSize({width:390,height:844});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    const response=await page.request.get(origin+'/api/jobs/'+job+'/reproduce');
    assert.ok(response.ok(),await response.text());await fs.writeFile(path.join(out,'native-film.zip'),await response.body());
    assert.deepEqual(errors,[]);assert.deepEqual(external,[]);
    const report={schema:'isophotonix-native-measured-material-studio-v1',job_id:job,project_id:project.id,
      first_fit:'fixed rejected relative absorption limit; explicit exploratory override required',
      evaluated_method:project.material_fit.inputs.method,weighting:project.material_fit.inputs.weighting,model_face_sampling:project.studies[0].settings.interface_sampling,
      native_device:native.metadata.actual_device,actual_solver:native.metadata.solver,native_seconds:native.metadata.total_seconds,
      sample_count:native.valid_bin.length,source_table_samples:project.material_fit.inputs.table.wavelength_um.length,
      current_material_verified:true,viewports:[1440,390],page_errors:errors,external_requests:external};
    await fs.writeFile(path.join(out,'studio.json'),JSON.stringify(report,null,2)+'\n');console.log(JSON.stringify(report));
  }finally{await browser.close();}
}
run().catch(e=>{console.error(e);process.exitCode=1;});
