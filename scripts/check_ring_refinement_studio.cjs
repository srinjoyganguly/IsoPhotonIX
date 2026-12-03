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
    const runs=[];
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
    }
    assert.equal(errors.length,0);assert.equal(external.length,0);
    await fs.writeFile(output,JSON.stringify({procedure:'scripts/check_ring_refinement_studio.cjs',observed:runs,
      page_errors:errors,external_requests:external},null,2)+'\n');
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
