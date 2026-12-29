// Call on a disposable project in Design, with both panels open.
const assert = require('node:assert/strict');
const {readFile} = require('node:fs/promises');

module.exports = async function checkSceneExplorer(page) {
  const button = name => page.getByRole('button',{name,exact:true});
  const search = page.getByRole('searchbox',{name:'Find solids'});
  const results = page.getByRole('list',{name:'Geometry objects'}).getByRole('listitem');
  const inspector = page.getByLabel('Object name',{exact:true});
  const visible = n => page.waitForFunction(count =>
    document.querySelector('.geometry-3d-host canvas')?.dataset.visibleObjects === String(count), n);
  const focused = () => page.locator('.scene-search input:focus').waitFor();
  await page.getByRole('button',{name:/Ring & bus/}).click();
  await visible(3);
  await require('./check-studio-contrast.cjs')(page,['.material-editor>label','.material-editor select',
    '.material-custom summary','.material-note','.film-study summary']);
  const canvas = page.locator('.geometry-3d-host canvas');
  await button('Orthographic').click();
  await button('Top view (XY)').click();
  const readScale = async () => {
    const bar = page.locator('.geometry-scale i');
    await bar.waitFor();
    const span = Number(await canvas.getAttribute('data-span-um'));
    const units = Number(await bar.getAttribute('data-length-um'));
    const size = await canvas.boundingBox();
    const pitch = span / size.width;
    assert.ok(Math.abs((await bar.boundingBox()).width - units / pitch) < .1);
    return {pitch,size};
  };
  const {size,pitch} = await readScale();
  assert.ok(Math.abs(pitch - 1.21*Math.max(12/size.width,8/size.height)) < 1e-5);
  await canvas.click({position:{x:size.width/2,y:size.height/2 + 2.05/pitch}});
  assert.equal(await inspector.inputValue(),'Bus waveguide');
  await button('Fit selection').click();
  assert.equal(Number((await canvas.getAttribute('data-camera')).split(',')[4]),-2.05);
  await button('Right view (YZ)').click();
  await button('Fit selection').click();
  await page.getByTitle('Projected width').waitFor();
  const axis = id=>page.locator('.geometry-3d-axis-key g[data-axis='+id+'] circle');
  assert.ok(Math.abs(Number(await axis('x').getAttribute('cx')))<1e-3);
  assert.ok(Number(await axis('z').getAttribute('cy'))<-29.99);
  await button('Orthographic').click();
  const [eyeX,,,targetX,targetY] = (await canvas.getAttribute('data-camera')).split(',').map(Number);
  assert.ok(eyeX-targetX>5,'Eye must clear the near end of the ten micron bus');
  assert.equal(targetY,-2.05);
  await button('Orthographic').click();
  await button('Top view (XY)').click();
  assert.ok(Number(await axis('x').getAttribute('cx'))>29.99);
  assert.ok(Number(await axis('y').getAttribute('cy'))<-29.99);
  await button('Measure').click();
  const picked = page.locator('.surface-readout');
  const eye = await canvas.getAttribute('data-camera');
  assert.ok(await canvas.evaluate(el=>el===document.activeElement));
  for (const key of ['Enter','ArrowRight','Shift+ArrowRight','Enter']) await canvas.press(key);
  await picked.getByText(/^Distance /).waitFor();
  const distance = Number((await picked.innerText()).match(/Distance ([\d.]+)/)[1]);
  assert.ok(Math.abs(distance-9*pitch)<.03*pitch,'Keyboard and projection scale must agree');
  assert.equal(eye,await canvas.getAttribute('data-camera'));
  await canvas.press('Home');
  assert.equal(await page.locator('.surface-target').evaluate(el=>el.style.left),'50%');
  await canvas.press('Escape');
  assert.equal(await picked.count(),0);
  await button('Measure').click();
  for (const x of [0,1.35]) await canvas.click({position:{x:size.width/2+x/pitch,y:size.height/2}});
  const label = await picked.innerText();
  assert.match(label,/A · Substrate .*?-0\.11\)/);
  assert.match(label,/B · Ring core .*?0\.11\)/);
  assert.ok(Math.abs(Number(label.match(/Distance ([\d.]+)/)[1])-Math.hypot(1.35,.22))<2*pitch);
  assert.equal(await inspector.inputValue(),'Bus waveguide');
  const line = page.locator('.surface-line line');
  const first = Number.parseFloat(await line.getAttribute('x2'))-50;
  await button('Zoom in').click();
  assert.ok(Math.abs((Number.parseFloat(await line.getAttribute('x2'))-50)/first-1.25)<1e-4);
  await button('Fit view').click();
  assert.equal(await picked.innerText(),label);
  await button('Measure').click();
  assert.equal(await line.count(),0);
  await canvas.click({position:{x:size.width/2 + 1.35/pitch,y:size.height/2}});
  assert.equal(await inspector.inputValue(),'Ring core');
  await button('Fit selection').click();
  const focusedPitch = (await readScale()).pitch;
  assert.ok(focusedPitch<pitch);
  await button('Zoom in').click();
  assert.ok(Math.abs((await readScale()).pitch/focusedPitch-.8)<1e-5);
  await button('Orthographic').click();
  await page.locator('.geometry-scale').waitFor({state:'detached'});
  await button('Isometric view').click();
  assert.equal(await canvas.getAttribute('data-projection'),'perspective');
  await button('Hide Substrate').click();
  await visible(2);
  await page.locator('.panel-controls summary').click();
  await page.getByRole('checkbox',{name:'Scene',exact:true}).uncheck();
  await page.locator('.panel-controls summary').click();
  await page.keyboard.press('/');
  await focused();
  await search.fill('Substrate 1.44');
  await button('Filter solids').click();
  const shape = page.getByRole('combobox',{name:'Shape',exact:true});
  await shape.selectOption('ring');
  assert.equal(await results.count(),0);
  await shape.selectOption('box');
  await page.getByRole('combobox',{name:'Saved visibility'}).selectOption('hidden');
  assert.equal(await results.count(),1);
  await search.press('Enter');
  assert.equal(await inspector.inputValue(),'Substrate');
  await button('Isolate selection').click();
  await visible(1);
  assert(await button('Show Substrate').isDisabled());
  await button('Draw in XY').click();
  assert.deepEqual(await page.locator('[data-plan-object]').evaluateAll(rows =>
    rows.map(row=>row.dataset.planObject)), ['substrate']);
  const [download] = await Promise.all([page.waitForEvent('download'),button('Export geometry').click()]);
  const saved = JSON.parse(await readFile(await download.path(),'utf8'));
  assert.deepEqual(saved.objects.map(o=>[o.id,o.visible]),[['substrate',false],['ring',true],['bus',true]]);
  await button('3D view').click();
  await search.press('Escape');
  assert.equal(await results.count(),3);
  await search.press('ArrowUp');
  assert.equal(await inspector.inputValue(),'Bus waveguide');
  await page.keyboard.press('ArrowUp');
  assert.equal(await inspector.inputValue(),'Ring core');
  await visible(1);
  await button('Restore view').click();
  await visible(2);
  await page.keyboard.press('Control+k');
  await page.getByRole('button',{name:/Find a solid/}).click();
  await focused();
  await search.fill('BUS box');
  assert.equal(await results.count(),1);
  await button('Reveal selection').click();
  assert.equal(await inspector.inputValue(),'Ring core');
  await button('Undo').click();
  await visible(3);
  assert(await button('Redo').isEnabled());

  // Import a local two-solid component fixture and search via both port and material.
  const component = {id:'example',family:'preview',generator_version:1,parameters:{},material_id:'mat',
    object_ids:['ring','bus'],placement:{x:0,y:0,z:0,rotation_deg:0},
    ports:[{name:'test-port',x:-5,y:-2.05,z:0,angle_deg:180,width_um:.5}]};
  const fixture = {...saved,schema_version:2,components:[component],
    materials:[{id:'mat',name:'Example dielectric',reference_wavelength_um:1.55,model:'constant-nk',
      n:saved.objects[1].refractive_index,k:0,source:'Test',notes:''}],
    objects:saved.objects.map(o=>o.id==='substrate'?{...o,visible:true}:{...o,component_id:'example',material_id:'mat'})};
  await page.getByLabel('Import geometry file').setInputFiles({
    name:'example.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(fixture))});
  await page.getByLabel('Select component',{exact:true}).waitFor();
  await search.fill('test-PORT dielectric');
  assert.equal(await results.count(),2);
  await search.press('Enter');
  await button('Isolate selection').click();
  await visible(1);
  await page.getByLabel('Include component').check();
  await visible(2);
  await button('Restore view').click();
  await visible(3);
  await button('Clear filters').click();
  await button('Undo').click();
  assert.equal(await page.getByLabel('Select component',{exact:true}).count(),0);
};
