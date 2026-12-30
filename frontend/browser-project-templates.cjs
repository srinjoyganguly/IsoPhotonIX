/** Exercise catalogue navigation, explicit target choice and native file import in a clean context. */
const assert = require('node:assert/strict');
const contrast = require('./check-studio-contrast.cjs');

module.exports = async function validateTemplates(page, origin) {
  const button = name => page.getByRole('button',{name,exact:true});
  const list = page.getByRole('combobox',{name:'Starting geometry',exact:true});
  const search = page.getByRole('searchbox',{name:'Search templates'});
  const cards = page.locator('.template-grid>button');
  const name = page.getByRole('textbox',{name:'Project name'});
  await page.goto(origin);
  await list.waitFor();
  const options = await list.locator('option').allTextContents();
  assert.equal(options.length,27);
  const seen=[];
  const selectors=['.template-groups button','.template-library small','.template-grid strong',
    '.template-grid span','.template-nav button[aria-current]','.open-card p','.project-setup .primary'];
  await contrast(page,selectors);
  await button('Dark appearance').click();
  await contrast(page,selectors);
  await button('Light appearance').click();
  for (let n=0;n<5;n++) {
    if(n) await button('Next templates').click();
    const labels=await cards.evaluateAll(c=>c.map(e=>e.getAttribute('aria-label')));
    seen.push(...labels);
  }
  assert.deepEqual(seen,options);
  assert.ok(await button('Next templates').isDisabled());
  await button('Previous templates').click();
  await button('Modes').click();
  assert.equal(await cards.count(),6);
  await page.keyboard.press('/');
  assert.ok(await search.evaluate(e=>document.activeElement===e));
  await search.fill('meep');
  assert.equal(await cards.count(),0);
  await button('Clear filters').click();
  await search.fill('NVIDIA Meep');
  await search.press('Enter');
  assert.equal(await list.inputValue(),'guide');
  assert.ok(await name.evaluate(e=>document.activeElement===e));
  await name.fill('Geometry selection');
  const target=page.getByRole('combobox',{name:'Execution target',exact:true});
  await target.waitFor();
  assert.equal(await target.inputValue(),'');
  assert.ok(await button('Create project').isDisabled());
  await list.selectOption('empty');
  assert.equal(await name.inputValue(),'Geometry selection');
  assert.ok(await button('Create project').isEnabled());
  await search.fill('');
  await cards.nth(2).click();
  assert.equal(await list.inputValue(),'vector');
  await list.selectOption('guide');
  await target.waitFor();
  assert.equal(await target.inputValue(),'');
  await list.selectOption('empty');
  for (const width of [360,390,768,1024,1440]) {
    await page.setViewportSize({width,height:870});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth &&
      [...document.querySelectorAll('.template-grid button,.template-library,.project-setup select')]
        .every(el=>el.scrollWidth<=el.clientWidth+1 && el.scrollHeight<=el.clientHeight+1)),
      'Template layout clipped at '+width);
  }
  async function drop(contents) {
    await page.locator('.open-card').evaluate((el,files)=>{
      const dataTransfer=new DataTransfer();
      for(const data of files)dataTransfer.items.add(new File([data],'design.json',{type:'application/json'}));
      el.dispatchEvent(new DragEvent('drop',{dataTransfer,bubbles:true,cancelable:true}));
    },contents);
  }
  await drop(['{}','{}']);
  await page.getByText(/Drop one project/).waitFor();
  const example=await page.request.post(origin+'/api/projects/new',{data:{name:'Imported by drop'}});
  assert.equal(example.status(),200);
  await drop([await example.text()]);
  await button('Save project file').waitFor();
  await page.getByText('Saved in this browser',{exact:true}).waitFor();
  assert.equal(await page.locator('.studio-project-name').inputValue(),'Imported by drop');
  await button('‹ Projects').click();
  const recent=page.locator('.studio-recent button').filter({hasText:'Imported by drop'}).first();
  await recent.waitFor();
  const held='**/api/projects/validate';
  async function pauseValidation(){
    let release;
    const gate=new Promise(r=>release=r);
    await page.route(held,async route=>{await gate;await route.continue();},{times:1});
    return {release,blocked:page.waitForRequest(held)};
  }
  await button('Help').click();
  await button('Local engineering guides').click();
  const strip=page.locator('details[data-guide="strip-modes"]');
  await strip.locator('summary').click();
  const guide=await pauseValidation();
  try{
    await strip.getByRole('button',{name:'Open as new project'}).click();
    await guide.blocked;
    await button('Close').click();
    await recent.click();
    await button('Save project file').waitFor();
  }finally{guide.release();}
  await page.waitForLoadState('networkidle');
  assert.equal(await page.locator('.studio-project-name').inputValue(),'Imported by drop');
  await button('‹ Projects').click();
  for(const session of [false,true]){
    const expected=session?'Next project':'Delayed project';
    const next=await page.request.post(origin+'/api/projects/new',{data:{name:expected}});
    const json=await next.text();
    const {blocked,release}=await pauseValidation();
    if(session)await page.locator('input[aria-label="Open project file"]').setInputFiles({
      name:'slow.json',mimeType:'application/json',buffer:Buffer.from(json)});
    else await drop([json]);
    try{
      await blocked;
      await page.getByText('Opening project…',{exact:true}).waitFor();
      if(session){
        assert(await page.locator('.studio-main').evaluate(el=>el.inert));
        assert(await page.locator('button.back').isDisabled());
      }else{
        assert(await recent.isDisabled());
        assert(await button('Help').isDisabled());
        await recent.evaluate(el=>el.click());
      }
      await page.keyboard.press('Control+o');
      assert(await page.locator('input[aria-label="Open project file"]').isDisabled());
    }finally{release();}
    await page.getByText('Opening project…',{exact:true}).waitFor({state:'detached'});
    await button('Save project file').waitFor();
    assert.equal(await page.locator('.studio-project-name').inputValue(),expected);
  }
  console.log('All 27 project templates, keyboard, 5 widths, target reset and local file import passed.');
};
