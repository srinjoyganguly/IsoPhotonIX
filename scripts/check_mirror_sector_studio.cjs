/** Solve an explicitly selected symmetry sector through the ordinary Studio and inspect the signed native view. */
const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const {chromium}=require('playwright');

async function main(){
  const [origin,receipt]=process.argv.slice(2);
  assert.equal(new URL(origin).hostname,'127.0.0.1');
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||'chrome'});
  try{
    const page=await browser.newPage({viewport:{width:1440,height:900},acceptDownloads:true});
    const errors=[],external=[];
    page.on('pageerror',err=>errors.push(err.message));
    page.on('request',r=>{if(/^https?:/.test(r.url())&&new URL(r.url()).origin!==origin)external.push(r.url());});
    await page.goto(origin);
    await page.getByLabel('Project name',{exact:true}).fill('Even mirror mode in a finite silicon step');
    await page.getByRole('combobox',{name:'Starting geometry',exact:true}).selectOption('vectorEme');
    const button=(name)=>page.getByRole('button',{name,exact:true});
    await button('Create project').click();
    await page.locator('.geometry-3d-host canvas').waitFor();
    await button('Studies & results').click();
    await page.getByRole('combobox',{name:'Execution target',exact:true}).selectOption('cpu');
    await page.getByLabel('Excitable modes per end',{exact:true}).fill('1');
    await page.getByLabel('Transverse cells per µm',{exact:true}).fill('20');
    await page.getByLabel('Effective index shift',{exact:true}).fill('1.52');
    await page.getByLabel('Absorbing layer thickness (µm, zero for periodic edges)',{exact:true}).fill('0.4');
    await page.getByRole('combobox',{name:'Transverse mirror sector',exact:true}).selectOption('even-even');
    await page.getByText('The solver accepts the finite sections and transverse boundaries.',{exact:true}).waitFor({timeout:90000});
    await button('Add study').click();
    await page.waitForFunction(async()=>!(await (await fetch('/api/jobs')).json()).some(j=>['running','starting'].includes(j.status)),null,{timeout:360000,polling:1500});
    const [submitted]=await Promise.all([page.waitForResponse(r=>r.request().method()==='POST'&&new URL(r.url()).pathname.endsWith('/jobs')),
                                         button('Run full-vector expansion').click()]);
    assert.ok(submitted.ok(),await submitted.text());
    const id=(await submitted.json()).id;
    const status=page.getByText(/^Run status · (completed|failed|interrupted|cancelled)$/);
    await status.waitFor({timeout:240000});
    assert.match(await status.textContent(),/completed/);
    const report=await page.request.get(origin+'/api/jobs/'+id+'/passport');
    assert.ok(report.ok(),await report.text());
    const n=(await report.json()).numerical;
    assert.equal(n.transverse_mirror_sector,'even-even');
    assert.ok(n.maximum_stored_EH_parity_residual<1e-7);
    assert.ok(n.mirror_operator_controls.length===2&&n.mirror_operator_controls.every(r=>r.solved_unknowns<r.full_unknowns&&r.full_operator_invariance_error<=1e-10));
    const region=page.getByRole('region',{name:'Full-vector scattering results'});
    await region.waitFor();
    const view=await page.request.get(origin+'/api/jobs/'+id+'/vector-eme?section=1&channel=1&fraction=0.75');
    assert.ok(view.ok(),await view.text());
    const physical=await view.json();
    assert.equal(physical.input_channel,1);
    assert.equal(physical.S_re[0].length,2);
    assert.ok(physical.electric_intensity.flat().some(v=>v>0));
    assert.deepEqual(errors,[]);assert.deepEqual(external,[]);
    await fs.writeFile(receipt,JSON.stringify({job:id,mirror_sector:n.transverse_mirror_sector,
      native_controls:n.mirror_operator_controls,stored_field_parity_residual:n.maximum_stored_EH_parity_residual,
      signed_channels:2,selected_reverse_x_um:physical.x_um,transverse_grid:[physical.y_um.length,physical.z_um.length],
      physical_reference_planes_um:n.reference_planes_x_um,page_errors:errors,network_outside_localhost:external},null,2)+'\n');
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
