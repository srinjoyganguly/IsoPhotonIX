/** Exercise geometry-backed modal studies and inspect a real saved local worker result. */
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const { chromium } = require('playwright');

async function check() {
  const [origin, projectPath, jobId, screenshot] = process.argv.slice(2);
  if (!origin || Boolean(projectPath) !== Boolean(jobId)) {
    throw Error('Supply a loopback Studio URL and optionally a real saved project JSON, job ID and screenshot path.');
  }
  assert.ok(['127.0.0.1','localhost','[::1]'].includes(new URL(origin).hostname));
  const browser = await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL || undefined});
  const requested = process.env.ISOPHOTONIX_BROWSER_TARGET || 'meep/cpu';
  const checks = {target:requested}, errors = [];
  try {
    const page = await browser.newPage({viewport:{width:1440,height:980},acceptDownloads:true});
    page.setDefaultTimeout(30000);
    page.on('pageerror', error => errors.push(error.message));
    const label = name => page.getByLabel(name,{exact:true});
    const select = name => page.getByRole('combobox',{name,exact:true});
    const button = name => page.getByRole('button',{name,exact:true});
    const studyPage = () => button('Studies & results').click();
    const design = () => button('Design').click();
    async function download(control) {
      const [item] = await Promise.all([page.waitForEvent('download'),control.click()]);
      return fs.readFile(await item.path());
    }
    async function checkedJson(route) {
      const response=await page.request.get(origin+route);
      assert.ok(response.ok(),await response.text());
      return response.json();
    }
    function checkBundle(data) {
      assert.ok(data.length>500 && data.subarray(0,2).toString()==='PK');
      // The export's ZIP central directory carries member names in plain text.
      const directory=data.toString('latin1');
      for (const name of ['.ipynb','.py','project.json','bundle-manifest.json']) assert.ok(directory.includes(name),name);
    }
    function geometryGap(project) {
      const [left,right] = project.studies[0].settings.core_object_ids.map(id=>project.geometry.objects.find(s=>s.id===id));
      return (right.position.x-right.size.x/2) - (left.position.x+left.size.x/2);
    }
    async function expectGap(value) {
      const check=page.getByLabel('Two-port geometry check');
      await check.locator('div').filter({has:page.getByText('Gap',{exact:true})}).getByText(value+' µm',{exact:true}).waitFor();
      for (const name of ['Port 1','Port 2','Aperture (y × z)']) await check.getByText(name,{exact:true}).waitFor();
      assert.match(await check.innerText(),/4 solves/);
    }
    async function commitNumber(name,value) {
      const field=label(name);
      await field.fill(String(value)); await field.press('Enter');
      assert.equal(Number(await field.inputValue()),value);
    }
    await page.goto(origin);
    await label('Project name').fill('Two-port browser verification');
    await select('Starting geometry').selectOption('gap');
    await button('Create project').click();
    await page.locator('.geometry-3d-host canvas').waitFor();
    await studyPage();
    assert.equal(await select('Left or straight core').inputValue(),'core');
    assert.equal(await select('Right core (optional)').inputValue(),'core-right');
    assert.equal(await select('Substrate (optional)').inputValue(),'');
    assert.equal(await select('Execution target').inputValue(),'');
    assert.ok(await button('Add study').isDisabled());
    await page.waitForFunction(value=>Array.from(document.querySelectorAll('.study-content select option')).some(o=>o.value===value && !o.disabled),requested,{timeout:180000});
    await select('Execution target').selectOption(requested);
    await label('Study name').fill('Gap scattering reference');
    await expectGap(.25);
    await label('Minimum wavelength (µm)').fill('1.66');
    await page.getByRole('alert').filter({hasText:'Minimum wavelength must be below maximum wavelength'}).waitFor();
    assert.ok(await button('Add study').isDisabled());
    await label('Minimum wavelength (µm)').fill('1.45');
    await expectGap(.25);
    await button('Add study').click();
    const initial=JSON.parse(await download(button('Save project file')));
    assert.equal(initial.schema_version,2);
    assert.equal(initial.studies.length,1);
    const settings=initial.studies[0].settings;
    assert.equal(initial.studies[0].name,'Gap scattering reference');
    assert.equal(settings.solver+'/'+settings.device,requested);
    assert.deepEqual(settings.core_object_ids,['core','core-right']);
    assert.equal(settings.substrate_object_id,null);
    assert.equal(geometryGap(initial),.25);
    assert.ok(!Object.hasOwn(settings,'gap_um'));
    checks.explicit_route_and_physical_checks=true;

    await design();
    const selector=page.locator('.geo-object-select');
    assert.equal(await selector.count(),2);
    await selector.nth(1).click();
    await button('Delete object').click();
    await studyPage();
    await page.getByRole('alert').filter({hasText:'Every scene solid must be bound'}).waitFor();
    assert.ok(await button('Run two-port study').isDisabled());
    assert.ok(await button('Export Python + notebook').isDisabled());
    await design(); await button('Undo').click();
    await studyPage(); await expectGap(.25);

    // Resize both access blocks, keeping their outer faces at ±domain.x/2.
    await design();
    const editedGap=.375, span=initial.geometry.domain.x;
    for (const [idx,sign] of [[0,-1],[1,1]]) {
      await selector.nth(idx).click();
      await commitNumber('Size X',(span-editedGap)/2);
      await commitNumber('Position X',sign*(span+editedGap)/4);
    }
    await studyPage(); await expectGap(editedGap);
    checkBundle(await download(button('Export Python + notebook')));
    const edited=JSON.parse(await download(button('Save project file')));
    assert.equal(geometryGap(edited),editedGap);
    assert.deepEqual(edited.studies,initial.studies);
    await button('‹ Projects').click();
    await page.locator('.studio-recent button').filter({hasText:initial.name}).click();
    await studyPage(); await expectGap(editedGap);
    const reopened=JSON.parse(await download(button('Save project file')));
    assert.deepEqual(reopened,edited);
    checks.geometry_edit_delete_undo_reopen_um=editedGap;

    if (jobId) {
      const saved=JSON.parse(await fs.readFile(projectPath,'utf8'));
      await label('Open project file').setInputFiles({name:'saved-modal.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(saved))});
      await page.waitForFunction(name=>document.querySelector('.studio-project-name')?.value===name,saved.name);
      await studyPage();
      await expectGap(geometryGap(saved));
      await select('Saved runs').selectOption(jobId);
      const matrix=page.locator('.modal-results');
      await matrix.getByRole('heading',{name:'Measured complex S-matrix'}).waitFor();
      assert.equal(await matrix.getAttribute('data-run-id'),jobId);
      const measured=await checkedJson('/api/jobs/'+jobId+'/sparameters');
      const sample=label('Modal spectral sample');
      for (const index of [0,measured.wavelength_um.length-1]) {
        await sample.focus(); await sample.press(index===0?'Home':'End');
        for (const entry of ['S11','S12','S21','S22']) {
          const cell=matrix.locator('[data-matrix-entry="'+entry+'"]');
          for (const part of ['real','imag']) {
            const ref=measured.parameters[entry][part][index];
            const number=ref===null?'Undefined':ref.toPrecision(6);
            assert.equal(await cell.locator('[data-complex="'+part+'"]').innerText(),(part==='real'?'Re ':'Im ')+number);
          }
        }
      }
      await select('S-parameter plot quantity').selectOption('phase_unwrapped_rad');
      let masked=0;
      for (const entry of ['S11','S12','S21','S22']) {
        const expected=measured.parameters[entry].phase_unwrapped_rad;
        const dots=await matrix.locator('[data-entry="'+entry+'"] circle').evaluateAll(nodes=>nodes.map(n=>[Number(n.dataset.bin),Number(n.dataset.value)]));
        assert.deepEqual(dots,expected.flatMap((v,i)=>v===null?[]:[[i,v]]));
        masked+=expected.filter(v=>v===null).length;
      }
      const csv=await page.request.get(origin+'/api/jobs/'+jobId+'/sparameters.csv');
      assert.ok(csv.ok()); assert.deepEqual(await download(matrix.getByRole('link',{name:'Export complex CSV'})),await csv.body());
      assert.deepEqual(JSON.parse(await download(matrix.getByRole('button',{name:'Export complex JSON'}))),measured);
      checkBundle(await download(page.getByRole('link',{name:'Download run Python + notebook'})));
      if (screenshot) await matrix.screenshot({path:screenshot});
      await page.getByText('Inspect forward-device 3D fields',{exact:true}).click();
      await select('3D slice plane').selectOption('yz');
      await page.locator('.slice3d-canvas[data-plane="yz"]').waitFor();
      checks.saved_result={id:jobId,device:measured.metadata.actual_device,bins:measured.wavelength_um.length,undefined_phase_entries:masked,
        complex_components_and_downloads_match:true,actual_yz_field_slice:true};
    }
    assert.deepEqual(errors,[]);
    console.log(JSON.stringify({passed:true,...checks}));
  } finally { await browser.close(); }
}
check().catch(e=>{console.error(e);process.exitCode=1;});
