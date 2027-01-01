/** Exercise a new, unsaved project. The section must not affect any geometry bytes. */
const assert = require('node:assert/strict');
const {readFile} = require('node:fs/promises');

module.exports = async (page, origin) => {
  const button = name=>page.getByRole('button',{name,exact:true});
  const file = async()=>{
    const [d] = await Promise.all([page.waitForEvent('download'),button('Export geometry').click()]);
    return readFile(await d.path(),'utf8');
  };
  await page.goto(origin);
  await page.getByLabel('Project name').fill('Transverse sections');
  await button('Create project').click();
  const canvas=page.locator('.geometry-3d-host canvas');
  await canvas.waitFor();
  await page.getByRole('button',{name:/Ring & bus/}).click();
  const original=await file();
  await button('Section').click();
  const section=page.getByRole('group',{name:'Section plane'});
  await section.getByText('3 solids cut').waitFor();
  await section.getByText('Ring core · 0.22 µm²').waitFor();
  if(await page.evaluate(()=>document.fullscreenEnabled)){
    const height = (await canvas.boundingBox()).height;
    await button('Full screen').click();
    await button('Exit full screen').waitFor();
    await page.waitForFunction(h=>document.querySelector('.geometry-3d-host canvas').clientHeight>h,height);
    await button('Exit full screen').click();
    await button('Full screen').waitFor();
    await page.waitForFunction(h=>Math.abs(document.querySelector('.geometry-3d-host canvas').clientHeight-h)<1,height);
  }
  await button('Orthographic').click();
  await button('Right view (YZ)').click();
  await button('Measure').click();
  const readout=page.locator('.surface-readout');
  await canvas.press('Enter');
  // The centre ray goes through the hole and strikes the retained inner wall.
  await readout.getByText(/A · Ring core \(-1\.1, 0, 0\)/).waitFor();
  const box=await canvas.boundingBox();
  const pitch=Number(await canvas.getAttribute('data-span-um'))/box.width;
  await canvas.click({position:{x:box.width/2+1.35/pitch,y:box.height/2}});
  await readout.getByText(/B · Ring core · cut face \(0,/).waitFor();
  // Check the first DOM update, even if the old ruler disappears by the next frame.
  const transition=await section.evaluateHandle(root=>{
    const plane=root.querySelector('strong');
    const viewport=root.closest('.geometry-3d');
    const result={};
    const observer=new MutationObserver(()=>{
      if (!plane.textContent.includes('≥')) return;
      observer.disconnect();
      result.readout=viewport.querySelector('.surface-readout').innerText;
      result.line=!!viewport.querySelector('.surface-line');
    });
    observer.observe(plane,{subtree:true,childList:true,characterData:true});
    return result;
  });
  await button('Flip side').click();
  await section.getByText('X ≥ 0 µm').waitFor();
  const first=await transition.jsonValue();
  await transition.dispose();
  assert.equal(first.line,false);
  assert.doesNotMatch(first.readout,/A ·|B ·|Distance /);
  assert.doesNotMatch(await readout.innerText(),/A ·/);
  await button('Measure').click();
  await button('Flip side').click();
  await section.getByLabel('Section axis').selectOption('z');
  await section.getByText('2 solids cut').waitFor();
  const area=Number((await section.innerText()).match(/Ring core · ([\d.]+) µm²/)[1]);
  assert(Math.abs(area-Math.PI*(1.6**2-1.1**2))<.002);
  const offset=section.getByLabel('Section offset (µm)');
  await offset.fill('-0.5');
  await section.getByText('Z ≤ -0.5 µm').waitFor();
  await page.locator('button:disabled').filter({hasText:'Fit selection'}).waitFor();
  await button('Through selection').click();
  assert.equal(Number(await offset.inputValue()),0);
  await button('Fit selection').click();
  await offset.fill('8');
  await section.getByRole('alert').waitFor();
  await offset.press('Enter');
  assert.equal(await offset.inputValue(),'1.25');
  await button('Through selection').click();
  assert.equal(Number(await offset.inputValue()),0);
  await section.getByRole('slider').press('ArrowRight');
  assert(Number(await offset.inputValue())>0);
  await button('Centre').click();
  await button('Isolate selection').click();
  await section.getByText('1 solid cut').waitFor();
  await button('Restore view').click();
  await section.getByText('2 solids cut').waitFor();
  assert.equal(await file(),original);
  for(const width of [390,1440]){
    await page.setViewportSize({width,height:900});
    assert(await section.evaluate(el=>el.scrollWidth<=el.clientWidth+1));
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  }
  await button('Section').click();
  await section.waitFor({state:'detached'});
  assert.equal(await file(),original);
  console.log('3D section, surface picks, reversals, isolation, offset limits and intact geometry verified.');
};
