/** Independent periodic finite-difference route through the installed Studio, source scene and physical fields. */
const fs=require('node:fs/promises'),path=require('node:path'),crypto=require('node:crypto'),assert=require('node:assert/strict'),{chromium}=require('playwright');
async function main(){
  const [origin,sourceFile,out,receipt]=process.argv.slice(2);assert.equal(new URL(origin).hostname,'127.0.0.1');await fs.mkdir(out,{recursive:true});
  const src=JSON.parse(await fs.readFile(sourceFile)),orig=src.studies.find(s=>s.settings.study_type==='periodic-te');assert(orig);
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
  const audit={procedure:'scripts/check_fdfd_studio.cjs',errors:[],external:[],probes:[],screens:[],downloads:[]};
  try{
    const page=await browser.newPage({viewport:{width:1440,height:990},acceptDownloads:true});
    page.on('pageerror',e=>audit.errors.push(e.message));
    page.on('request',r=>{if(/^https?:/.test(r.url())){const u=new URL(r.url());if(u.origin!==origin)audit.external.push(r.url());if(u.pathname.endsWith('/target'))audit.probes.push(u.pathname+u.search);}});
    const b=name=>page.getByRole('button',{name,exact:true}),s=name=>page.getByRole('combobox',{name,exact:true});
    const get=async r=>{assert.ok(r.ok(),await r.text());return r.json();};
    const open=async doc=>{await page.goto(origin);await page.getByLabel('Open project file',{exact:true}).setInputFiles({name:'periodic-project.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(doc))});await b('Studies & results').click();};
    const dl=async button=>{const [d]=await Promise.all([page.waitForEvent('download'),button.click()]);const bytes=await fs.readFile(await d.path());return {bytes,name:d.suggestedFilename()};};
    const capture=async(button,name)=>{const {bytes}=await dl(button);await fs.writeFile(path.join(out,name),bytes);audit.downloads.push({name,bytes:bytes.length,sha256:crypto.createHash('sha256').update(bytes).digest('hex')});return bytes;};
    await open(src);
    await page.getByText('Compare with finite differences',{exact:true}).click();
    const c=s('Finite-difference execution target');assert.equal(await c.inputValue(),'');assert.equal(await b('Add finite-difference study').isDisabled(),true);
    await page.waitForTimeout(250);assert.equal(audit.probes.filter(p=>p.includes('/fdfd/')).length,0);
    await c.selectOption('fdfd/cpu');await page.getByLabel('Comparison grid · cells per period').fill('193');assert(await b('Add finite-difference study').isDisabled());
    await page.getByLabel('Comparison grid · cells per period').fill('64');const add=page.waitForResponse(r=>r.url().endsWith('/api/periodic/fdfd/project'));
    await b('Add finite-difference study').click();const result=await get(await add);
    assert.deepEqual(src.geometry,result.geometry);assert.deepEqual(src.studies,result.studies.slice(0,src.studies.length));const study=result.studies.at(-1);assert.equal(study.settings.schema_version,16);assert.equal(study.settings.cells_per_period,64);
    const d=page.getByLabel('Finite-difference geometry check');await d.waitFor();
    const saved=JSON.parse(await capture(b('Save project file'),'edited-project.json'));assert.deepEqual(saved,result);
    await open(saved);await page.locator('.study-link').filter({hasText:study.name}).click();await d.waitFor();
    await b('Edit study').click();await page.getByLabel('Incidence angle (degrees)').fill('60');await page.getByRole('alert').filter({hasText:/45/}).first().waitFor();assert(await b('Apply settings').isDisabled());
    await page.getByLabel('Incidence angle (degrees)').fill(String(study.settings.incidence_deg));await b('Apply settings').click();
    await page.locator('.study-link').filter({hasText:orig.name}).click();await page.getByText('Compare with finite differences',{exact:true}).click();
    await c.selectOption('fdfd/cpu');await b('Add finite-difference study').click();await page.getByRole('alert').filter({hasText:'already contains'}).waitFor();
    assert.equal(await page.locator('.study-link').count(),result.studies.length);
    await page.locator('.study-link').filter({hasText:study.name}).click();await d.waitFor();
    await capture(b('Export Python + notebook'),'design.zip');
    const submitted=page.waitForResponse(r=>r.request().method()==='POST'&&new URL(r.url()).pathname.endsWith('/jobs'));
    await b('Run finite-difference study').click();const ticket=await get(await submitted);audit.job_id=ticket.id;
    await page.getByText('Run status · completed',{exact:true}).waitFor({timeout:120000});
    const results=page.getByLabel('Measured diffraction orders and fields');await results.waitFor();
    const stored=await get(await page.request.get(origin+'/api/jobs/'+ticket.id+'/fdfd'));
    const copied=JSON.parse(await capture(b('Export diffraction data JSON'),'response.json'));assert.deepEqual(copied,stored);
    const diagnostics=page.getByLabel('Finite-difference diagnostics');await diagnostics.waitFor();
    const wi=1,ord=-1;await s('Diffraction wavelength').selectOption(String(wi));await s('Diffraction order').selectOption(String(ord));
    const z=stored.orders.indexOf(ord),row=stored.samples[wi];assert(row.valid&&row.order_T[z]>.01);
    const displayed=await page.locator('[data-diffraction-order=t] td').allTextContents();assert(Math.abs(Number(displayed[1])-row.order_T[z])<1e-6);
    assert(Math.abs(Number(displayed[4])-Math.atan2(row.t_imag[z],row.t_real[z]))<1e-6);
    assert(Math.abs(Number(await page.locator('[data-fdfd-diagnostic=residual]').innerText())-stored.metadata.relative_residual[wi])<1e-13);
    assert(stored.field&&stored.field.component==='Ey'&&stored.field.depth_um[0]>0);
    const f=stored.field;const ix=Math.floor(f.x_um.length/2),iz=Math.floor(f.depth_um.length/2);
    await s('Map quantity').selectOption('imag');assert(Math.abs(Number(await page.locator('[data-field-value]').getAttribute('data-field-value'))-f.imag[iz][ix])<1e-12);
    for(const width of [1440,320]){
      await page.setViewportSize({width,height:width===320?720:990});
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));assert(await results.getByRole('img').isVisible());
      audit.screens.push({width,field_visible:true});
    }
    await capture(page.getByRole('link',{name:'Download run Python + notebook',exact:true}),'completed.zip');
    audit.study_id=study.id;audit.geometry_and_fourier_study_preserved=true;audit.bad_incidence_and_duplicate_rejected=true;
    audit.actual={target:stored.metadata.actual_device,grid:stored.metadata.grid_shape,cell_pitch_um:stored.metadata.cell_pitch_um,valid:stored.samples.map(q=>q.valid),waves:stored.samples.map(q=>q.wavelength_um),
      selected_wavelength_um:row.wavelength_um,order:ord,transmitted_power:row.order_T[z],signed_phase_rad:Math.atan2(row.t_imag[z],row.t_real[z]),
      algebraic_residual:stored.metadata.relative_residual[wi],flux_imbalance:stored.metadata.flux_imbalance[wi],sampled_Ey_imag:f.imag[iz][ix],wall_s:stored.metadata.timings.synchronized_solver_wall_s};
    assert.deepEqual(audit.errors,[]);assert.deepEqual(audit.external,[]);assert(audit.probes.some(v=>v.includes('/fdfd/')));assert(!audit.probes.some(v=>v.includes('gpu')));
    await fs.writeFile(receipt,JSON.stringify(audit,null,2)+'\n');
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
