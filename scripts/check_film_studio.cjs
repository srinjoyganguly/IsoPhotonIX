/** Run two physical Meep coupons in an isolated local Studio and check the visible results. */
const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const fs = require('node:fs/promises');
const {chromium} = require('playwright');

async function main() {
  const [origin,screenshot,receiptPath]=process.argv.slice(2);
  assert.ok(['127.0.0.1','localhost','[::1]'].includes(new URL(origin).hostname));
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
  const receipt={schema:'isophotonix-causal-film-studio-verification-v1',procedure:'scripts/check_film_studio.cjs',
    method:'Installed Studio and headless Chrome. Edit a real film, run vacuum-reference and device pulses, inspect stored field samples and spectra, then repeat with a near-vacuum Lorentz material. Errors are against the infinite homogeneous slab solution in vacuum.',jobs:[]};
  const hash=bytes=>crypto.createHash('sha256').update(bytes).digest('hex');
  const round=v=>String(Number(v.toPrecision(7)));
  const unknown='Unresolved';
  try {
    const page=await browser.newPage({viewport:{width:1440,height:1000},acceptDownloads:true});
    const errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    const label=s=>page.getByLabel(s,{exact:true});
    const button=s=>page.getByRole('button',{name:s,exact:true});
    const select=s=>page.getByRole('combobox',{name:s,exact:true});
    async function dl(control) {
      const [file]=await Promise.all([page.waitForEvent('download'),control.click()]);
      return fs.readFile(await file.path());
    }
    function verifyCode(zip) {
      assert.equal(zip.subarray(0,2).toString(),'PK');
      for(const k of ['.py','.ipynb','project.json','bundle-manifest.json'])assert.ok(zip.toString('latin1').includes(k),k);
    }
    const design=()=>button('Design').click(),studies=()=>button('Studies & results').click();
    async function editMaterial() {
      await button('Edit assigned material').click();
      const editor=page.locator('.material-custom');
      if(await editor.getAttribute('open')===null)await editor.locator('summary').click();
    }
    async function faces() {
      const panel=page.getByLabel('Planar film geometry check');
      await panel.getByText('0.625 µm',{exact:true}).waitFor();
      for(const value of ['-0.3125 µm','0.3125 µm'])await panel.getByText(value,{exact:true}).waitFor();
      assert.match(await panel.innerText(),/uniformly across x and y/);
    }
    async function fieldValue(name,v) {
      const input=label(name);await input.fill(String(v));await input.press('Enter');
      assert.equal(Number(await input.inputValue()),v);
    }
    const result=page.getByRole('region',{name:'Measured and analytic film response'});
    const keys=['R','T','A','r_real','r_imag','t_real','t_imag','r_phase','t_phase'];
    function expectValue(data,which,k,i) {
      if(k.endsWith('_phase')){
        const key=k[0];
        if(!data.phase_valid[key][i])return unknown;
        return round(Math.atan2(data[which][key+'_imag'][i],data[which][key+'_real'][i]));
      }
      const v=data[which][k][i];
      return v===null?'—':round(v);
    }
    async function runAndCheck(weak) {
      await faces();
      const submitted=page.waitForResponse(r=>r.request().method()==='POST'&&new URL(r.url()).pathname.endsWith('/jobs'));
      await button('Run causal-film study').click();
      const reply=await submitted;
      assert.ok(reply.ok(),await reply.text());
      const job=(await reply.json()).id;
      await page.getByText('Run status · completed',{exact:true}).waitFor({timeout:120000});
      await result.waitFor();
      const api=await page.request.get(origin+'/api/jobs/'+job+'/causal-film');
      assert.ok(api.ok(),await api.text());
      const r=await api.json();
      assert.equal(r.metadata.actual_device,'CPU');
      assert.equal(r.metadata.dimensions,1);
      assert.deepEqual(r.metadata.face_z_um,[-.3125,.3125]);
      assert.deepEqual(r.metadata.monitors_z_um,[-1.5,1.5]);
      assert.equal(r.metadata.source_z_um,-2.25);
      assert.ok(r.valid_bin.every(Boolean));
      if(weak){assert.ok(r.phase_valid.r.every(v=>!v));assert.ok(r.phase_valid.t.every(Boolean));}
      else {assert.ok(r.phase_valid.r.every(Boolean) && r.phase_valid.t.every(Boolean));}
      for(let i=0;i<r.wavelength_um.length;i++){
        await select('Film wavelength').selectOption(String(i));
        for(const k of keys){
          const actual=await result.locator('[data-observable="'+k+'"] td').allTextContents();
          assert.deepEqual(actual,['measured','analytic'].map(which=>expectValue(r,which,k,i)),k+' at '+i);
        }
      }
      await select('Film observable').selectOption('r_phase');
      const dots=await result.locator('svg circle[data-bin]').evaluateAll(nodes=>nodes.map(n=>[Number(n.dataset.bin),Number(n.dataset.value)]));
      const expectedDots=r.phase_valid.r.flatMap((ok,i)=>ok?[[i,Math.atan2(r.measured.r_imag[i],r.measured.r_real[i])]]:[]);
      assert.deepEqual(dots.map(v=>v[0]),expectedDots.map(v=>v[0]));
      dots.forEach((d,i)=>assert.ok(Math.abs(d[1]-expectedDots[i][1])<5e-15));
      const middle=Math.floor(r.wavelength_um.length/2);
      await select('Film wavelength').selectOption(String(middle));
      await select('Film observable').selectOption('T');
      const profile=r.field_profile;
      assert.equal(profile.ex.length,r.metadata.grid_cells);
      assert.equal(profile.ex.length,profile.z_um.length);
      assert.ok(profile.time_fs>0 && Math.max(...profile.ex.map(Math.abs))>0);
      const details=result.locator('details');
      await details.locator('summary').click();
      for(const key of ['Home','End']){
        await label('Final field sample').focus();await label('Final field sample').press(key);
        const i=key==='Home'?0:profile.z_um.length-1;
        await details.getByText('z = '+round(profile.z_um[i])+' µm · Ex = '+round(profile.ex[i]),{exact:true}).waitFor();
      }
      await details.locator('summary').click();
      const exported=await dl(button('Export film spectrum JSON'));
      assert.deepEqual(JSON.parse(exported),r);
      verifyCode(await dl(page.getByRole('link',{name:'Download run Python + notebook'})));
      const projectBytes=await dl(button('Save project file'));
      const p=JSON.parse(projectBytes),m=p.geometry.materials.find(material=>material.id===p.geometry.objects[0].material_id);
      assert.deepEqual(m,r.metadata.material_record);
      assert.equal(m.poles.length,1);
      if(weak)assert.equal(m.epsilon_inf,1.00000001);else assert.equal(m.poles[0].gamma_per_um,.065);
      await page.setViewportSize({width:390,height:850});
      await result.scrollIntoViewIfNeeded();
      const dimensions=await result.evaluate(el=>{const a=el.getBoundingClientRect();return {x:a.x,right:a.right,w:window.innerWidth};});
      assert.ok(dimensions.x>=-1 && dimensions.right<=dimensions.w+1,JSON.stringify(dimensions));
      await select('Film observable').selectOption('r_phase');
      await page.setViewportSize({width:1440,height:1000});
      await select('Film observable').selectOption('T');
      if(!weak&&screenshot)await result.screenshot({path:screenshot});
      const nr=r.measured.R.length;
      receipt.jobs.push({id:job,condition:weak?'near-vacuum phase-mask control':'edited passive oscillator',project_sha256:hash(projectBytes),
        spectrum_json_sha256:hash(exported),solver:r.metadata.solver,device:r.metadata.actual_device,resolution:r.metadata.resolution,
        finite_z_cells:r.metadata.grid_cells,thickness_um:.625,native_study:r.metadata.config,time_stable_samples:r.valid_bin.filter(Boolean).length,
        wavelength_um:r.wavelength_um,measured:r.measured,analytic:r.analytic,phase_valid:r.phase_valid,
        phase_masked_r:r.phase_valid.r.filter(v=>!v).length,phase_masked_t:r.phase_valid.t.filter(v=>!v).length,
        max_abs_power_residual:Object.fromEntries(['R','T','A'].map(k=>[k,Math.max(...r.measured[k].map((v,i)=>Math.abs(v-r.analytic[k][i])))])),
        max_r_amplitude:Math.max(...r.measured.r_real.map((v,i)=>Math.hypot(v,r.measured.r_imag[i]))),
        max_analytic_r_amplitude:Math.max(...r.analytic.r_real.map((v,i)=>Math.hypot(v,r.analytic.r_imag[i]))),
        inspected_table_values:nr*keys.length*2,stored_field_samples:profile.ex.length,final_field_time_fs:profile.time_fs,
        measured_stages:r.metadata.stage_records,source_and_monitor_planes_um:[r.metadata.source_z_um,...r.metadata.monitors_z_um]});
    }
    await page.goto(origin);
    await label('Project name').fill('Causal film browser verification');
    await select('Starting geometry').selectOption('film');
    await button('Create project').click();
    await page.locator('.geometry-3d-host canvas').waitFor();
    await page.locator('.geo-object-select').first().click();
    await fieldValue('Size Z',.625);
    await editMaterial();
    await button('Add oscillator').click();await button('Remove oscillator 2').click();
    await label('Oscillator 1 Damping (cycles/µm)').fill('.065');
    await button('Update shared material').click();
    await page.getByLabel('Optical material editor').getByRole('status').filter({hasText:'Material updated'}).waitFor();
    await studies();
    assert.equal(await select('Film solid').inputValue(),'film');
    assert.equal(await select('Execution target').inputValue(),'');
    assert.ok(await button('Add study').isDisabled());
    await page.waitForFunction(()=>Array.from(document.querySelectorAll('.study-content option')).some(o=>o.value==='meep/cpu'&&!o.disabled),null,{timeout:180000});
    await select('Execution target').selectOption('meep/cpu');
    assert.deepEqual(await select('Execution target').locator('option').evaluateAll(a=>a.map(o=>o.value)),['','meep/cpu']);
    await label('Study name').fill('Verified infinite planar film');
    await faces();
    await label('Minimum wavelength (µm)').fill('1.3');
    await page.getByRole('alert').filter({hasText:'entirely inside the declared material band'}).waitFor();
    assert.ok(await button('Add study').isDisabled());
    await label('Minimum wavelength (µm)').fill('1.42');await faces();
    await button('Add study').click();await faces();
    verifyCode(await dl(button('Export Python + notebook')));
    const before=JSON.parse(await dl(button('Save project file')));
    assert.equal(before.schema_version,2);assert.equal(before.studies[0].settings.study_type,'causal-film-1d');
    await button('‹ Projects').click();
    await page.locator('.studio-recent button').filter({hasText:before.name}).click();await studies();await faces();
    assert.deepEqual(JSON.parse(await dl(button('Save project file'))),before);
    await design();await fieldValue('Position Z',.25);await studies();
    await page.getByRole('alert').filter({hasText:'centered full-XY'}).waitFor();
    assert.ok(await button('Run causal-film study').isDisabled());
    assert.ok(await button('Export Python + notebook').isDisabled());
    await design();await button('Undo').click();await studies();
    await runAndCheck(false);
    await design();await editMaterial();
    await label('High-frequency permittivity ε∞').fill('1.00000001');
    await label('Oscillator 1 Strength Δε').fill('0.00000001');
    await label('Oscillator 1 Resonance (cycles/µm)').fill('.05');
    await button('Update shared material').click();
    await page.getByLabel('Optical material editor').getByRole('status').filter({hasText:'Material updated'}).waitFor();
    await studies();await runAndCheck(true);
    assert.deepEqual(errors,[]);
    receipt.checked={explicit_execution_target:true,material_editor:true,geometry_validation_and_undo:true,
      project_saved_and_reopened:true,measured_and_analytic_tables:true,spectral_phase_masks:true,
      mobile_width_px:390,desktop_width_px:1440,actual_field_probes:true,project_and_completed_code_exports:true};
    if(screenshot)receipt.screenshot_sha256=hash(await fs.readFile(screenshot));
    if(receiptPath)await fs.writeFile(receiptPath,JSON.stringify(receipt,null,2)+'\n');
    console.log(JSON.stringify(receipt));
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
