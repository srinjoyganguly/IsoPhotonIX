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
    const bundle=await file('Export comparison Python + notebook');
    assert(bundle.includes(Buffer.from('compare.ipynb'))&&bundle.includes(Buffer.from('compare.py')));
    if(width===1440)await fs.writeFile(output+'.zip',bundle);
    await s.getByLabel('Film thickness (µm)',{exact:true}).fill('0.5');
    await button('Compare measurements').click();
    await table.waitFor();
    const changed=JSON.parse(await file('Download measurement comparison'));
    assert.equal(changed.thickness_um,.5);
    assert.notEqual(changed.rows[0].film_flux_left.A,original.rows[0].film_flux_left.A);
    assert.deepEqual(changed.rows[0].rounded_k,original.rows[0].rounded_k);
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
