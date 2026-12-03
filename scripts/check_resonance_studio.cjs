/** Installed Studio test using a certified saved modal project, recorded rings and actual downloads. */
const fs=require('node:fs/promises'),path=require('node:path'),assert=require('node:assert/strict'),crypto=require('node:crypto'),{chromium}=require('playwright');
async function main(){
  const [origin,fixture,out,receiptPath]=process.argv.slice(2),job=path.basename(path.dirname(fixture));
  assert(['localhost','127.0.0.1'].includes(new URL(origin).hostname));await fs.mkdir(out,{recursive:true});
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
  const measured={job,procedure:'scripts/check_resonance_studio.cjs',external_requests:[],page_errors:[],worker_submissions:[],downloads:[],viewports:[]};
  try{
    const page=await browser.newPage({viewport:{width:1440,height:990},acceptDownloads:true});
    page.on('pageerror',e=>measured.page_errors.push(e.message));
    page.on('request',r=>{
      if(/^https?:/.test(r.url()) && new URL(r.url()).origin!==origin)measured.external_requests.push(r.url());
      if(r.method()==='POST' && new URL(r.url()).pathname.endsWith('/jobs'))measured.worker_submissions.push(r.url());
    });
    const btn=(root,name)=>root.getByRole('button',{name,exact:true});
    const select=(root,name)=>root.getByRole('combobox',{name,exact:true});
    await page.goto(origin);
    await page.getByLabel('Open project file',{exact:true}).setInputFiles({name:'native-gap.json',mimeType:'application/json',buffer:await fs.readFile(fixture)});
    await btn(page,'Studies & results').click();
    const open=btn(page,'Inspect spectral resonances').first();
    await open.click();
    const dialog=page.getByRole('dialog',{name:'Inspect spectral resonances'});
    const inspect=async()=>{
      const result=page.waitForResponse(r=>r.url().includes('/resonances/inspect?')&&r.request().method()==='POST');
      await btn(dialog,'Inspect measured samples').click();
      const r=await result;assert.ok(r.ok(),await r.text());
      const d=await r.json();await dialog.getByRole('region',{name:'Resonance measurement'}).waitFor();return d;
    };
    const download=async(label,name,mode)=>{
      const [file]=await Promise.all([page.waitForEvent('download'),btn(dialog,label).click()]);
      const data=await fs.readFile(await file.path());await fs.writeFile(path.join(out,name),data);
      measured.downloads.push({file:name,size:data.length,sha256:crypto.createHash('sha256').update(data).digest('hex')});
      return mode==='json'?JSON.parse(data):null;
    };
    const dense=await inspect(),main=dense.inspection.features.find(f=>Math.abs(f.wavelength_um-1.545675)<1e-8);
    assert.equal(dense.spectrum.source.channel,'drop');assert.equal(dense.inspection.sample_count,1081);
    assert.equal(dense.inspection.unverified_samples,1081);assert.equal(main.qualified_q,null);
    assert.deepEqual(main.flags,['unverified-bins']);assert.equal(await dialog.getByTestId('qualified-q').textContent(),'Withheld');
    await dialog.getByText('Measured crossing brackets',{exact:true}).click();
    const input=await download('Save measured samples','ring-input.json','json');assert.deepEqual(input,dense.spectrum);
    const report=await download('Save inspection','ring-result.json','json');assert.deepEqual(report,dense.inspection);
    await download('Export Python + notebook','ring-bundle.zip');
    measured.dense={samples:dense.inspection.sample_count,peak_nm:1000*main.wavelength_um,half_prominence_width_nm:main.width.wavelength_nm,withheld:main.flags,source:input.source};
    for(const width of [1440,320]){
      await page.setViewportSize({width,height:width===320?720:990});
      const box=await dialog.boundingBox();assert(box.x>=0&&box.x+box.width<=width+1);
      assert(await dialog.evaluate(n=>n.scrollWidth<=n.clientWidth+1));assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
      measured.viewports.push({width,dialog_width:box.width,chart_visible:await dialog.getByRole('img',{name:/Normalized measured power/}).isVisible()});
    }
    await page.setViewportSize({width:1440,height:990});
    await select(dialog,'Ring measurement').selectOption('tidy-r20');await select(dialog,'Power channel').selectOption('through');
    await select(dialog,'Extremum').selectOption('dip');const tidy=await inspect();
    assert.equal(tidy.inspection.valid_samples,240);assert.equal(tidy.inspection.rejected_samples,1);
    measured.tidy_native={samples:tidy.inspection.sample_count,qualified_bins:tidy.inspection.valid_samples,rejected:tidy.inspection.rejected_samples,channel:tidy.spectrum.source.channel};
    await select(dialog,'Source').selectOption('file');
    const file=dialog.getByLabel('Spectrum file',{exact:true});
    await file.setInputFiles({name:'bad.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify({...input,power:[1,2]}))});
    await btn(dialog,'Inspect measured samples').click();await dialog.getByRole('alert').filter({hasText:'same length'}).waitFor();assert.equal(await dialog.getByRole('region',{name:'Resonance measurement'}).count(),0);
    await file.setInputFiles({name:'restored.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(input))});await select(dialog,'Extremum').selectOption('peak');
    assert.deepEqual((await inspect()).inspection,report);
    await page.keyboard.press('Escape');assert.equal(await dialog.count(),0);assert.equal(await open.evaluate(n=>n===document.activeElement),true);
    await select(page,'Saved runs').selectOption(job);
    const nativeButton=page.locator('.modal-results').getByRole('button',{name:'Inspect spectral resonances',exact:true});
    await nativeButton.click();assert.equal(await select(dialog,'Source').inputValue(),'job');assert.equal(await select(dialog,'Completed modal run').inputValue(),job);
    const native=await inspect();assert.equal(native.inspection.valid_samples,5);assert.equal(native.spectrum.source.job_id,job);assert.equal(native.spectrum.source.channel,'S21');
    await download('Export Python + notebook','modal-bundle.zip');
    measured.native={source:native.spectrum.source,valid_samples:native.inspection.valid_samples,features:native.inspection.features.map(f=>({sample_um:f.wavelength_um,reasons:f.flags,qualified_q:f.qualified_q}))};
    assert.deepEqual(measured.page_errors,[]);assert.deepEqual(measured.external_requests,[]);assert.deepEqual(measured.worker_submissions,[]);
    await fs.writeFile(receiptPath,JSON.stringify(measured,null,2)+'\n');
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
