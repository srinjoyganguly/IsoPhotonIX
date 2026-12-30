/** Check batch triage, signed bars, gzip limits, and the complete offline export. */
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const path=require('node:path');
const {gzipSync,gunzipSync}=require('node:zlib');
async function check(page,origin,source,dir){
  const button=name=>page.getByRole('button',{name,exact:true});
  const packed=await fs.readFile(source);
  const raw=gunzipSync(packed);
  const input=JSON.parse(raw);
  await page.goto(origin);
  await page.getByLabel('Project name').fill('Compare straight guides');
  await page.getByLabel('Starting geometry').selectOption('eme');
  await button('Create project').click();
  await button('Studies & results').click();
  await button('Compare propagation').click();
  const dlg=page.getByRole('dialog',{name:'Compare propagation'});
  const file=dlg.getByLabel('Propagation comparison file');
  const alert=dlg.getByRole('alert');
  const rows=dlg.locator('tbody tr');
  let posts=0;
  page.on('request',r=>{if(r.url().includes('/api/analysis/propagation?'))posts++;});
  for(const [buffer,pattern] of [[packed.subarray(0,packed.length-2),/gzip/],
      [gzipSync(Buffer.alloc(4194305,32)),/4 MiB/],[Buffer.alloc(4194305),/4 MiB/]]){
    await file.setInputFiles({name:'bad.json.gz',mimeType:'application/gzip',buffer});
    await alert.filter({hasText:pattern}).waitFor();
    await dlg.getByText('Processing comparison…').waitFor({state:'hidden'});
  }
  assert.equal(posts,0);
  await file.setInputFiles(source);
  const total=dlg.getByText('44 passed · 76 failed · 0 inconclusive');
  await total.waitFor();
  assert.equal(await rows.count(),12);
  await button('Next').click();
  await dlg.getByText('Page 2 of 10').waitFor();
  await dlg.getByLabel('Show results').selectOption('fail');
  await dlg.getByText('Page 1 of 7').waitFor();
  await dlg.getByLabel('Order by').selectOption('error');
  assert.equal(await dlg.locator('tr[data-status=fail]').count(),12);
  const ordered=input.comparisons.map(r=>({...r,delta:2*Math.PI*(r.case.n_eff-r.reference.n_eff)*
    r.propagation_length_um/r.case.wavelength_um})).sort((a,b)=>Math.abs(b.delta)-Math.abs(a.delta));
  const scale=Math.max(...ordered.map(r=>Math.max(Math.abs(r.delta),r.phase_tolerance_rad)));
  for(let i=0;i<12;i++){
    const row=rows.nth(i);
    assert.equal(await row.locator('th').getAttribute('title'),ordered[i].id);
    const x=Number(await row.locator('circle').getAttribute('cx'));
    assert.ok(Math.abs(x-(50+48*ordered[i].delta/scale))<1e-8);
  }
  const first=rows.first().locator('th');
  await dlg.locator('.phase-filters').evaluate(el=>el.scrollIntoView({block:'start'}));
  assert.ok(await first.isVisible());
  await page.screenshot({path:path.join(dir,'ranked.png')});
  for(const [name,output] of [['Save input JSON','batch.json'],['Export CSV','batch.csv']]){
    const [download]=await Promise.all([page.waitForEvent('download'),button(name).click()]);
    await download.saveAs(path.join(dir,output));
  }
  assert.deepEqual(await fs.readFile(path.join(dir,'batch.json')),raw);
  assert.equal((await fs.readFile(path.join(dir,'batch.csv'),'utf8')).trim().split('\n').length,121);
  const search=dlg.getByLabel('Find a comparison');
  await search.fill(ordered[0].id);
  assert.equal(await rows.count(),1);
  await dlg.getByLabel('Show results').selectOption('inconclusive');
  await dlg.getByText(/No matching comparisons/).waitFor();
  await file.setInputFiles({name:'same.json',mimeType:'application/json',buffer:raw});
  await total.waitFor();
  assert.equal(await search.inputValue(),'');
  assert.equal(await dlg.getByLabel('Show results').inputValue(),'all');
  await page.setViewportSize({width:390,height:844});
  assert.ok(await dlg.evaluate(d=>d.scrollWidth<=d.clientWidth+1));
  await dlg.locator('.phase-table').evaluate(el=>el.scrollIntoView({block:'start'}));
  assert.ok(await dlg.locator('.phase-table').evaluate(el=>el.scrollWidth<=el.clientWidth+1));
  assert.ok(await rows.first().locator('svg').isVisible());
  await page.screenshot({path:path.join(dir,'narrow.png')});
  const unqualified=input.comparisons.slice(0,1);
  unqualified[0].case.qualified=false;
  await file.setInputFiles({name:'masked.json',mimeType:'application/json',
    buffer:Buffer.from(JSON.stringify({...input,comparisons:unqualified}))});
  await dlg.getByText('0 passed · 0 failed · 1 inconclusive').waitFor();
  assert.equal(await rows.locator('svg').count(),0);
  console.log('120 input rows, 76 failures, 12 signed bars, two full exports, three refusals and one masked input.');
}
(async()=>{
  const [origin,source,dir]=process.argv.slice(2);
  assert.equal(new URL(origin).hostname,'127.0.0.1');
  const browser=await chromium.launch({headless:true});
  const page=await browser.newPage({viewport:{width:1280,height:1000},acceptDownloads:true});
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  try{
    await check(page,origin,source,dir);
    assert.deepEqual(errors,[]);
  }catch(e){
    await page.screenshot({path:path.join(dir,'failure.png')});
    throw e;
  }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
