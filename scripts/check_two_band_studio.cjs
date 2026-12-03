/** Open and run the two-band finite-height guide, then verify the signed per-band results and exports. */
const fs=require('node:fs/promises');
const assert=require('node:assert/strict');
const crypto=require('node:crypto');
const {chromium}=require('playwright');
async function main(){
  const [origin,fixture,output,cyclesArg,settingsOnly]=process.argv.slice(2);
  const cycles=cyclesArg===undefined?undefined:Number(cyclesArg);
  assert(['127.0.0.1','localhost'].includes(new URL(origin).hostname));
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
  try{
    const page=await browser.newPage({viewport:{width:1440,height:1000},acceptDownloads:true});
    const errors=[],external=[];
    page.on('pageerror',e=>errors.push(e.message));
    page.on('request',r=>{if(/^https?:/.test(r.url())&&new URL(r.url()).origin!==origin)external.push(r.url());});
    const button=name=>page.getByRole('button',{name,exact:true});
    const cfg=JSON.parse(await fs.readFile(fixture));await page.goto(origin);
    await page.getByLabel('Open project file',{exact:true}).setInputFiles({name:'wide-guide.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(cfg))});
    await button('Studies & results').click();await button('Edit study').click();
    const target=page.getByRole('combobox',{name:/^Execution target/});
    const launch=page.getByRole('combobox',{name:'Launch profile',exact:true});
    const modes=page.getByRole('combobox',{name:'Receiver modes',exact:true});
    assert.equal(await launch.inputValue(),'2');assert.equal(await modes.inputValue(),'2');
    await target.selectOption('meep/cpu');await page.getByRole('alert').filter({hasText:/FDTDX/i}).waitFor();
    assert(await button('Apply settings').isDisabled());assert.equal(await launch.inputValue(),'2');
    await target.selectOption('fdtdx/cpu');
    await launch.selectOption('1');await launch.selectOption('2');
    await modes.selectOption('1');await modes.selectOption('2');
    if(cycles!==undefined){
      const interval=page.getByRole('combobox',{name:'Receive interval',exact:true});
      await interval.selectOption('end');
      const control=page.getByRole('spinbutton',{name:'Final optical cycles',exact:true});
      await control.fill('1');assert(!(await control.evaluate(el=>el.checkValidity())));
      await interval.selectOption('full');assert.equal(await control.count(),0);
      await interval.selectOption('end');assert.equal(await control.inputValue(),'10');
      await control.fill(String(cycles));assert(await control.evaluate(el=>el.checkValidity()));
    }
    try{await button('Apply settings').click({timeout:90000});}
    catch(error){throw new Error('Study admission did not enable. '+await page.locator('form').last().innerText()+' '+error.message);}

    const download=page.waitForEvent('download');await button('Save project file').click();
    const saved=JSON.parse(await fs.readFile(await (await download).path()));
    assert.equal(saved.studies[0].settings.sheet_source.mode_band,2);assert.equal(saved.studies[0].settings.sheet_mode_count,2);
    if(cycles!==undefined)assert.equal(saved.studies[0].settings.sheet_window_cycles,cycles);
    if(settingsOnly==='settings-only'){
      assert.equal(errors.length,0);assert.equal(external.length,0);
      await fs.writeFile(output,JSON.stringify({requested_and_saved_cycles:cycles,invalid_cycle_rejected:true,
        entire_window_restored:true,default_last_cycles:10,page_errors:errors,external_requests:external},null,2)+'\n');
      return;
    }
    let id;
    if(settingsOnly&&/^[a-f0-9]{32}$/.test(settingsOnly)){
      id=settingsOnly;
      await page.goto(origin+'/?workspace=legacy');await button('3D design').click();
      await page.getByRole('combobox',{name:'Recent 3D run',exact:true}).selectOption(id);
    }else{
      const start=page.waitForResponse(r=>r.request().method()==='POST'&&r.url().endsWith('/jobs')&&r.ok());
      await button('Run native waveguide study').click();id=(await (await start).json()).id;
    }
    const heading=page.getByRole('heading',{name:'Directional modal powers',exact:true});await heading.waitFor({timeout:420000});
    const region=page.locator('section').filter({has:heading}).last();
    assert.equal(await region.locator('tbody tr').count(),16);
    const result=await (await page.request.get(origin+'/api/jobs/'+id)).json();
    assert.equal(result.status,'completed');const native=result.result;assert.equal(native.monitor_ports.length,4);
    if(cycles!==undefined){
      const w=native.modal_time_window;assert.equal(w.requested_cycles,cycles);
      const summary=page.getByLabel('Modal receive interval',{exact:true});
      assert((await summary.innerText()).includes(w.samples+' native samples, '+w.actual_cycles.toFixed(3)+' optical cycles.'));
    }
    const records=[];
    for(const [i,x] of cfg.sheet_modal_x_um.entries()){
      const block=region.locator(':scope > details').nth(i);
      assert((await block.locator('summary').textContent()).includes('X = '+x+' µm'));
      const measured=[];
      for(const [k,branch] of ['+X','−X','+X','−X'].entries()){
        const td=block.locator('tbody tr').nth(k).locator('td');
        assert.equal(await td.nth(0).innerText(),String(Math.floor(k/2)+1));
        assert.equal(await td.nth(1).innerText(),branch);
        const complex=(await td.nth(3).innerText()).split(',').map(Number);
        const power=Number(await td.nth(4).innerText());
        assert(complex.length===2&&complex.every(Number.isFinite)&&Number.isFinite(power));
        {
          const b=native.monitor_ports[i].modes[Math.floor(k/2)].branches[k%2];
          assert.deepEqual(complex,[Number(b.real.toPrecision(4)),Number(b.imag.toPrecision(4))]);
          assert.equal(power,Number(b.power.toPrecision(4)));
        }
        measured.push(power);
      }
      if(x>0)assert(measured[2]>9*(measured[0]+measured[3]));
      records.push({x_um:x,powers:measured});
    }
    const exports={};
    for(const [name,path] of [['results','export'],['python_and_notebook','reproduce']]){
      const resp=await page.request.get(origin+'/api/jobs/'+id+'/'+path);assert.equal(resp.status(),200);
      const bytes=await resp.body();assert.equal(bytes.subarray(0,2).toString(),'PK');
      exports[name]={bytes:bytes.length,sha256:crypto.createHash('sha256').update(bytes).digest('hex')};
    }
    assert.equal(errors.length,0);assert.equal(external.length,0);
    await fs.writeFile(output,JSON.stringify({procedure:'scripts/check_two_band_studio.cjs',...(cycles===undefined?{}:{requested_cycles:cycles,measured_window:native.modal_time_window}),private_job_id:id,requested_target:'fdtdx/cpu',
      imported_wide_example:true,unsupported_solver_change_rejected:true,saved_mode_band:2,saved_receiver_count:2,modal_rows:16,
      tables:records,native_values_crosschecked:true,external_requests:external,page_errors:errors,exports},null,2)+'\n');
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
