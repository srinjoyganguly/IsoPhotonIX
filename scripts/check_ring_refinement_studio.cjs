/** Inspect actual native ring comparison values through the two local UI entry points. */
const fs=require('node:fs/promises');
const assert=require('node:assert/strict');
const {chromium}=require('playwright');

async function main(){
  const [origin,output]=process.argv.slice(2);
  assert(['127.0.0.1','localhost'].includes(new URL(origin).hostname));
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
  try{
    const page=await browser.newPage();
    const errors=[],external=[];
    page.on('pageerror',e=>errors.push(e.message));
    page.on('request',r=>{if(/^https?:/.test(r.url())&&new URL(r.url()).origin!==origin)external.push(r.url());});
    const api=await page.request.get(origin+'/api/calibrations/ring-refinement');assert.equal(api.status(),200);const expected=await api.json();
    const btn=name=>page.getByRole('button',{name,exact:true});
    const runs=[],spectra=[],mechanisms=[];
    for(const width of [1440,390])for(const workspace of ['studio','reference']){
      await page.setViewportSize({width,height:920});
      await page.goto(workspace==='studio'?origin:origin+'/?workspace=legacy');
      if(workspace==='studio'){
        await btn('Help').click();await btn('Ring measurements').click();
      }else{
        await btn('Calibrated components').click();await btn('3D bus-loaded ring').click();
      }
      const panel=page.getByRole('region',{name:'Finite-height ring mesh comparison',exact:true});
      await panel.waitFor();
      for(const r of expected.rows){
        await panel.getByRole('combobox',{name:/^Measured GPU run/}).selectOption(r.id);
        const table=panel.locator(':scope > table');
        assert.equal(await table.locator('tbody tr').count(),3);
        assert((await table.locator('tbody tr').nth(1).innerText()).includes(r.peaks[1].drop_power.toFixed(5)));
        const current=await panel.innerText();
        assert(current.includes(r.vendor_selected_bin_native_power[2].toFixed(5)));
        if(r.independent_refinement){
          assert(current.includes('Independent 24-to-28 mesh check '+(r.independent_refinement.local_r24_to_r28?'passed':'failed')));
          assert(current.includes('Three-mesh extrapolation '+(r.independent_refinement.extrapolation?'passed':'failed')));
        }else{
          assert(current.includes('Curved-wall remedy at this mesh '+(r.structural_gate?'passed':'failed')));
        }
        const details=panel.locator('details');
        if(!await details.evaluate(e=>e.open))await details.locator('summary').click();
        assert((await details.innerText()).includes(r.clock.cuda_event_elapsed_seconds.toFixed(2)));
        assert.equal(await details.locator('tbody tr').count(),4);
        assert.equal(await panel.getByRole('link',{name:'Full native measurement receipt'}).getAttribute('href'),r.source_url);
        runs.push({workspace,width,mesh:r.id,central_power:r.peaks[1].drop_power,
          phase_channel_count:4,elapsed_cuda_seconds:r.clock.cuda_event_elapsed_seconds});
      }
      const mechanism=panel.getByRole('region',{name:'Ring phase and mesh diagnostics'});
      const mechanismRows=mechanism.getByRole('table').locator('tbody tr');
      const signed=v=>(v>=0?'+':'')+v.toFixed(3);
      for(const [i,row] of expected.phase_mechanisms.contrasts.entries()){
        const fields=[[row.observed_nm],[row.straight_nm],row.ideal_bend_nm,...['bottom-right','right-top','bottom-top'].map(k=>row.first_pass_nm[k])];
        for(const [j,values] of fields.entries())
          assert.equal(await mechanismRows.nth(j).locator('td').nth(i).innerText(),values.map(signed).join(' to '));
        const text=await mechanism.innerText();assert(text.includes(row.quarter_difference_nm.toFixed(3)));
        mechanisms.push({workspace,width,mesh_pair:row.mesh_pair,observed_nm:row.observed_nm,quarter_limit_nm:expected.phase_mechanisms.quarter_limit_nm,uniform_cause:row.uniform_cause});
      }
      assert((await mechanism.innerText()).includes(expected.phase_mechanisms.clipped_window_count+' of '+expected.phase_mechanisms.window_count+' pulse windows'));
      const graph=panel.getByRole('region',{name:'Native four-port ring spectra',exact:true});
      for(const [port,quantity,range] of [['drop','power','central'],['reflection','phase','full']]){
        await graph.getByRole('combobox',{name:'Spectral port'}).selectOption(port);
        await graph.getByRole('combobox',{name:'Quantity'}).selectOption(quantity);
        await graph.getByRole('combobox',{name:'Wavelength range'}).selectOption(range);
        const described=graph.getByRole('img',{name:(port==='drop'?'Drop power fraction':'Return phase in radians')+' measured across four ring runs'});
        await described.waitFor();
        const values=await (await page.request.get(origin+'/api/calibrations/ring-refinement/spectrum?port='+port+'&observable='+quantity)).json();
        const slider=graph.getByRole('slider',{name:'Inspect wavelength'});
        await slider.focus();await slider.press('Home');
        const table=graph.getByRole('table',{name:'Measured values at the inspected wavelength'});
        await page.waitForFunction(({node,text})=>node.textContent.includes(text),{node:await table.elementHandle(),text:range==='full'?'1500.000000':'1538.000000'});
        await graph.getByRole('button',{name:'Inspect filed wavelength'}).click();
        const at=values.wavelength_nm.indexOf(expected.lumerical.wavelength_nm);assert(at>=0);
        await page.waitForFunction(({node,text})=>node.textContent.includes(text),{node:await table.elementHandle(),text:expected.lumerical.wavelength_nm.toFixed(6)});
        assert.equal(await described.locator('path[data-run]').count(),4);
        assert.equal(await described.locator('[data-vendor]').count(),port==='drop'?1:0);
        for(const [i,r] of values.runs.entries()){
          const td=table.locator('tbody tr').nth(i).locator('td');
          assert.equal(await td.nth(0).innerText(),(r.simulated_time_fs/1000).toFixed(3));
          assert.equal(await td.nth(1).innerText(),r.values[at]===null?'Masked':r.values[at].toPrecision(6));
          assert.equal(await td.nth(2).innerText(),r.accepted+'/1003');
          assert((await described.locator('path[data-run="'+r.id+'"]').getAttribute('d')).includes('M'));
        }
        spectra.push({workspace,width,port,quantity,range,filed_index:at,original_valid_counts:values.runs.map(r=>r.accepted),
          real_plotted_runs:values.runs.length,masked_at_filed_wavelength:values.runs.map(r=>r.values[at]===null)});
      }
    }
    assert.equal(errors.length,0);assert.equal(external.length,0);
    await fs.writeFile(output,JSON.stringify({procedure:'scripts/check_ring_refinement_studio.cjs',observed:runs,inspected_spectra:spectra,phase_diagnostics:mechanisms,
      page_errors:errors,external_requests:external},null,2)+'\n');
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
