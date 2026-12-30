/** Check real optical table compatibility, displayed slab powers and both user exports. */
const fs=require('node:fs/promises');
const assert=require('node:assert/strict');
const {chromium}=require('playwright');

async function inspect(browser,origin,width,output) {
  const page=await browser.newPage({viewport:{width,height:950},acceptDownloads:true});
  const errors=[],external=[];
  page.on('pageerror',e=>errors.push(e.message));
  page.on('request',r=>{if(/^https?:/.test(r.url())&&new URL(r.url()).origin!==origin)external.push(r.url());});
  try{
    await page.goto(origin);
    await page.getByLabel('Project name').fill('Compare measured silicon');
    await page.getByLabel('Starting geometry').selectOption('fit');
    await page.getByText('Compare independent optical measurements',{exact:true}).click();
    const s=page.getByRole('region',{name:'Independent optical measurements'});
    const button=name=>s.getByRole('button',{name,exact:true});
    await button('Compare measurements').click();
    await s.getByText('2 of 5 wavelengths have no common acceptable extinction coefficient after rounding.').waitFor();
    const panel=s.getByRole('region',{name:'Predicted film power'});
    await panel.getByText(/disjoint at 2 of 4 independent wavelengths/).waitFor();
    const selectWave=nm=>panel.getByRole('button',{name:new RegExp('^'+nm+' nm')});
    assert.match(await selectWave(800).getAttribute('aria-label'),/calibration/);
    await selectWave(830).click();
    assert.equal(await selectWave(830).getAttribute('aria-pressed'),'true');
    const checkPlot=async(q,climate,original)=>{
      await panel.getByLabel('Power quantity').selectOption(q);
      await panel.getByLabel('Schinke temperature').selectOption(climate);
      const record=climate==='range'?'temperature_envelope':'at_295K';
      const ref=climate==='range'?'schinke_temperature_envelope':'schinke_295K';
      const pct=x=>Number((100*x).toPrecision(4))+'%';
      for(const row of original.published_bounds.rows){
        const label=await selectWave(row.wavelength_nm).getAttribute('aria-label');
        const expected=row[record].minimum_power_gaps[q];
        assert(label.endsWith(expected>0?Number((100*expected).toPrecision(3))+' pp':'Overlap'),label);
        for(const which of [ref,'jellison'])assert(label.includes(row[which][q].map(pct).join(' – ')),label);
      }
      assert.equal(await selectWave(830).getAttribute('aria-pressed'),'true');
      assert(await panel.evaluate(e=>e.scrollWidth<=e.clientWidth+1));
    };
    await s.getByText('Published experimental uncertainty',{exact:true}).click();
    const measured=s.getByRole('table',{name:'Schinke and Jellison experimental uncertainty'});
    await s.getByText(/2 of 4 independent comparison wavelengths/).waitFor();
    assert.equal(await measured.getByRole('row').count(),6);
    await s.getByText('Native oxide sensitivity',{exact:true}).click();
    const sensitivity=s.getByRole('table',{name:'Calculated native oxide sensitivity'});
    assert.equal(await sensitivity.getByRole('row').count(),6);
    for(const [nm,expected] of [[810,'0.0290'],[830,'0.0270']]){
      const row=sensitivity.getByRole('row').filter({has:page.getByRole('cell',{name:String(nm),exact:true})});
      assert.equal(await row.getByRole('cell').last().innerText(),expected);
    }
    const measuredAt=nm=>measured.getByRole('row').filter({has:page.getByRole('cell',{name:String(nm),exact:true})});
    for(const nm of [810,830])assert((await measuredAt(nm).innerText()).includes('Disjoint'));
    for(const nm of [820,840])assert((await measuredAt(nm).innerText()).includes('Overlap'));
    assert((await measuredAt(800).innerText()).includes('Calibration point'));
    assert((await measuredAt(810).innerText()).includes('0.001646'));
    assert((await measuredAt(830).innerText()).includes('0.001487'));
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth));
    const table=s.getByRole('table',{name:'Independent extinction and film absorption'});
    const at=nm=>table.getByRole('row').filter({has:page.getByRole('cell',{name:String(nm),exact:true})});
    assert((await at(810).innerText()).includes('12.61%'));
    assert((await at(830).innerText()).includes('9.22%'));
    for(const nm of [810,830])assert((await at(nm).innerText()).includes('Disjoint'));
    async function file(name){const [d]=await Promise.all([page.waitForEvent('download'),button(name).click()]);return fs.readFile(await d.path());}
    const original=JSON.parse(await file('Download measurement comparison'));
    assert.equal(original.published_uncertainty.rows.length,5);
    assert.equal(original.published_bounds.rows.filter(r=>r.independent_of_oxide_calibration&&r.at_295K.robust_k.joint_interval).length,0);
    assert.equal(original.rows.filter(r=>r.robust_k.joint_interval).length,await table.locator('tbody tr td:nth-child(3)').evaluateAll(cells=>cells.filter(e=>e.textContent!=='None').length));
    for(const q of ['A','R','T','internal_power'])for(const climate of ['fixed','range'])await checkPlot(q,climate,original);
    const bundle=await file('Export comparison Python + notebook');
    for(const name of ['rounding.csv','silicon-power.csv'])assert(bundle.includes(Buffer.from(name)));
    assert(bundle.includes(Buffer.from('compare.ipynb'))&&bundle.includes(Buffer.from('compare.py')));
    if(width===1440)await fs.writeFile(output+'.zip',bundle);
    await s.getByLabel('Film thickness (µm)',{exact:true}).fill('0.5');
    assert.equal(await panel.count(),0);
    await button('Compare measurements').click();
    await table.waitFor();
    const changed=JSON.parse(await file('Download measurement comparison'));
    assert.equal(changed.thickness_um,.5);
    assert.notEqual(changed.rows[0].film_flux_left.A,original.rows[0].film_flux_left.A);
    assert.deepEqual(changed.rows[0].rounded_k,original.rows[0].rounded_k);
    assert.notDeepEqual(changed.published_bounds.rows[1].schinke_295K.A,original.published_bounds.rows[1].schinke_295K.A);
    await page.keyboard.press('Escape');
    const trigger=page.getByRole('button',{name:'Compare independent optical measurements'});
    await trigger.waitFor();
    assert(await trigger.evaluate(e=>document.activeElement===e));
    await trigger.click();
    await table.waitFor();
    await page.getByRole('dialog',{name:'Optical measurement comparison'}).getByRole('button',{name:'Close'}).click();
    assert.deepEqual(errors,[]);assert.deepEqual(external,[]);
    return {width,samples:original.rows.length,disjoint_nm:original.rows.filter(r=>!r.rounded_k.joint_interval).map(r=>r.wavelength_um*1000),
            native_film_absorption_at_810:[original.rows.find(r=>r.wavelength_um===.81).film_flux_left.A,
            original.rows.find(r=>r.wavelength_um===.81).film_flux_right.A],native_oxide_rows:original.published_uncertainty.rows.map(r=>[r.wavelength_nm,r.oxide_sensitivity.thickness_change_to_temperature_upper_nm]),published_uncertainty_rows:original.published_uncertainty.rows.length,required_jellison_halfwidth:original.published_uncertainty.rows.map(r=>r.minimum_jellison_halfwidth_for_overlap_293_to_303K),thickness_response_verified:true,errors,external};
  }finally{await page.close();}
}
async function main(){
  const [origin,output]=process.argv.slice(2);assert.equal(new URL(origin).hostname,'127.0.0.1');
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
  try{const out=[];for(const width of [1440,390])out.push(await inspect(browser,origin,width,output));await fs.writeFile(output,JSON.stringify(out,null,2)+'\n');}
  finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
