/** Solve a measured two-gap circuit in the installed Studio and distinguish independent analytical controls. */
const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const {createHash}=require('node:crypto');
const sha=bytes=>createHash('sha256').update(bytes).digest('hex');
const {chromium}=require('playwright');
const num=value=>String(Number(value.toPrecision(7)));
const mul=([a,b],[c,d])=>[a*c-b*d,a*d+b*c];
function div([a,b],[c,d]){const n=c*c+d*d;return [(a*c+b*d)/n,(b*c-a*d)/n];}

async function main() {
  const [origin,measuredPath,screenshot]=process.argv.slice(2);
  assert.ok(origin&&measuredPath&&['localhost','127.0.0.1','[::1]'].includes(new URL(origin).hostname));
  const actual=JSON.parse(await fs.readFile(measuredPath,'utf8'));
  const reference=Object.values(actual.models)[0],id=reference.source.job_id;
  assert.equal(reference.source.kind,'native-job');
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
  try {
    const page=await browser.newPage({viewport:{width:1440,height:1000},acceptDownloads:true});
    const errors=[],jobs=[];page.setDefaultTimeout(30000);
    page.on('pageerror',e=>errors.push(e.message));
    page.on('request',r=>{if(r.method()==='POST' && /\/jobs$/.test(new URL(r.url()).pathname))jobs.push(r.url());});
    await page.goto(origin);
    await page.getByLabel('Project name',{exact:true}).fill('Optical network verification');
    await page.getByRole('button',{name:'Create project'}).click();
    await page.getByRole('button',{name:'Studies & results'}).click();
    const trigger=page.getByRole('button',{name:'Measured optical circuit'});
    await trigger.focus();await page.keyboard.press('Enter');
    const dialog=page.getByRole('dialog',{name:'Measured optical circuit'});
    const button=name=>dialog.getByRole('button',{name,exact:true});
    const select=name=>dialog.getByRole('combobox',{name,exact:true});
    const label=name=>dialog.getByLabel(name,{exact:true});
    const file=(name,raw)=>({name,mimeType:'application/json',buffer:Buffer.from(JSON.stringify(raw))});
    async function solve(act,expected=200) {
      const [res]=await Promise.all([page.waitForResponse(r=>r.request().method()==='POST'&&new URL(r.url()).pathname==='/api/circuits/solve'),act()]);
      const data=await res.json();assert.equal(res.status(),expected,JSON.stringify(data).slice(0,160));
      if(expected===200)await dialog.getByRole('region',{name:'Calculated circuit response'}).waitFor();return data;
    }
    async function exportFile(control) {
      const [item]=await Promise.all([page.waitForEvent('download'),control.click()]);
      return fs.readFile(await item.path());
    }
    assert.ok(await button('Solve cascade').isDisabled());
    await select('Saved modal run A').selectOption(id);
    const [nativeResponse]=await Promise.all([page.waitForResponse(r=>new URL(r.url()).pathname==='/api/jobs/'+id+'/compact-model'),button('Use run A').click()]);
    assert.ok(nativeResponse.ok());const native=await nativeResponse.json();assert.deepEqual(native,reference);
    await label('Compact model file B').setInputFiles(file('real-gap.json',reference));
    await button('Save model B').waitFor();assert.deepEqual(JSON.parse(await exportFile(button('Save model A'))),reference);
    await select('Component B terminal').selectOption('p2');
    await dialog.getByRole('alert').filter({hasText:'incompatible'}).waitFor();assert.ok(await button('Solve cascade').isDisabled());
    await select('Component B terminal').selectOption('p1');
    const emptyConnection=await solve(()=>button('Solve cascade').click());
    await label('Added guide length (µm)').fill('.3');
    const result=await solve(()=>button('Solve cascade').click());
    const circuitBytes=await exportFile(button('Save circuit input'));
    const responseBytes=await exportFile(button('Export circuit response'));
    const network=JSON.parse(circuitBytes);
    assert.equal(network.connections[0].length_um,.3);
    assert.deepEqual(JSON.parse(responseBytes),result);
    let worst=0;
    for (const [length,report] of [[0,emptyConnection],[.3,result]]) {
      for(let i=0;i<reference.wavelength_um.length;i++) {
        assert.equal(report.valid_bin[i],true);
        const c=(row,col)=>[reference.s_real[i][row][col],reference.s_imag[i][row][col]];
        const k=2*Math.PI*length/reference.wavelength_um[i];
        const mode=reference.ports[0], decay=Math.exp(-k*mode.neff_imag[i]);
        const z=[decay*Math.cos(k*mode.neff_real[i]),decay*Math.sin(k*mode.neff_real[i])];
        const roundtrip=mul(mul(c(1,1),c(0,0)),mul(z,z));
        const t=div(mul(mul(c(1,0),c(1,0)),z),[1-roundtrip[0],-roundtrip[1]]);
        worst=Math.max(worst,Math.hypot(t[0]-report.s_real[i][1][0],t[1]-report.s_imag[i][1][0]));
      }
    }
    assert.ok(worst<1e-11);
    const middle=Math.floor(result.wavelength_um.length/2);
    for(const [name,ok] of [['Passivity diagnostic',result.rows[middle].passive],['Reciprocity diagnostic',result.rows[middle].reciprocal]]) {
      const box=dialog.locator('.study-summary > div').filter({has:page.getByText(name,{exact:true})});
      assert.equal(await box.locator('dd').innerText(),ok?'Within tolerance':'Exceeds tolerance');
    }
    for(let i=0;i<2;i++)for(let j=0;j<2;j++){
      const cells=dialog.locator('[data-matrix="'+i+'-'+j+'"] td');
      assert.equal(await cells.nth(1).innerText(),num(result.s_real[middle][i][j]));
      assert.equal(await cells.nth(2).innerText(),num(result.s_imag[middle][i][j]));
    }
    await select('Plot quantity').selectOption('phase');
    const dots=await dialog.locator('.circuit-spectrum circle').evaluateAll(nodes=>nodes.map(n=>[+n.dataset.bin,+n.dataset.value]));
    const phases=result.s_real.flatMap((r,i)=>result.phase_valid[i]?.[1][0]?[[i,Math.atan2(result.s_imag[i][1][0],r[1][0])]]:[]);
    assert.deepEqual(dots.map(d=>d[0]),phases.map(p=>p[0]));
    const phaseResidual=Math.max(0,...dots.map((d,i)=>Math.abs(d[1]-phases[i][1])));
    assert.ok(phaseResidual<5e-15,'Cross-runtime atan2 display mismatch above 5e-15 rad');
    const archive=await exportFile(button('Export circuit Python + notebook'));const directory=archive.toString('latin1');
    assert.equal(archive.toString('ascii',0,2),'PK');
    for(const name of ['network.json','reference.json','run.py','compact_network.py','network.ipynb','requirements.txt'])assert.ok(directory.includes(name),name);
    for(const width of [390,1440]){
      await page.setViewportSize({width,height:1000});
      assert.ok(await dialog.evaluate(el=>el.getBoundingClientRect().right<=innerWidth+1 && el.scrollWidth<=el.clientWidth+1),'Dialog must fit '+width+' px');
    }
    if(screenshot)await dialog.getByRole('region',{name:'Calculated circuit response'}).screenshot({path:screenshot});
    // Declared analytical matrices, separate from the native evidence. Their circuit has a pole,
    // an explicitly excluded row, and ideal matched throughs with exactly zero reflection.
    const control=structuredClone(actual),m=Object.values(control.models)[0];
    m.source={kind:'analytical',label:'Ideal mirror and matched-through numerical controls'};m.name='Analytical two-port controls';
    m.basis_id='analytical-guided-channel';
    for(const p of m.ports){p.profile_id='analytical-profile';p.neff_real.fill(1.5);p.neff_imag.fill(0);}
    for(let i=0;i<m.wavelength_um.length;i++){
      m.valid_bin[i]=i!==1;m.s_real[i]=i===0?[[1,0],[0,1]]:i===1?null:[[0,1],[1,0]];
      m.s_imag[i]=i===1?null:[[0,0],[0,0]];
    }
    const analytical=await solve(()=>label('Open saved circuit').setInputFiles(file('analytical-masks-and-pole.json',control)));
    assert.deepEqual(analytical.rows.slice(0,3).map(r=>r.status),['ill-conditioned','masked','qualified']);
    await select('Inspect wavelength').selectOption('0');
    assert.match(await dialog.locator('.circuit-status').innerText(),/ill-conditioned/);
    assert.ok((await dialog.locator('[data-matrix="0-0"]').innerText()).includes('Unresolved'));
    await select('Inspect wavelength').selectOption('1');assert.match(await dialog.locator('.circuit-status').innerText(),/masked/);
    await select('Inspect wavelength').selectOption('2');await select('Outgoing port').selectOption('0');await select('Plot quantity').selectOption('phase');
    assert.equal(await dialog.locator('.circuit-spectrum circle').count(),0);
    assert.match(await dialog.locator('[data-matrix="0-0"]').innerText(),/Unresolved/);
    const recovered=await solve(()=>label('Open saved circuit').setInputFiles(file('native-network.json',network)));
    assert.deepEqual(recovered,result);
    await page.keyboard.press('Escape');await dialog.waitFor({state:'detached'});
    assert.equal(await trigger.evaluate(el=>el===document.activeElement),true);
    assert.deepEqual(errors,[]);assert.deepEqual(jobs,[]);
    console.log(JSON.stringify({passed:true,native_job:id,wavelengths:result.wavelength_um.length,added_guide_um:[0,.3],
      input_download_sha256:sha(circuitBytes),response_download_sha256:sha(responseBytes),
      max_closed_form_s21_error:worst,max_chrome_node_atan2_delta_rad:phaseResidual,gui_matrix_and_phase_match:true,middle_wavelength_um:result.wavelength_um[middle],
      middle_reciprocity_residual:result.rows[middle].reciprocity_max_abs,middle_reciprocal:result.rows[middle].reciprocal,diagnostic_tolerance:result.diagnostic_tolerance,portable_network_and_bundle:true,
      tested_analytical_statuses:analytical.rows.map(r=>r.status),unresolved_zero_reflection:true,width_px:[1440,390],solver_jobs:jobs.length}));
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
