/** Confirm every installed guide downloads intact and opens from Home without scheduling a job. */
const fs=require('node:fs/promises'),path=require('node:path'),crypto=require('node:crypto');
const assert=require('node:assert/strict'),{chromium}=require('playwright');
const hash=b=>crypto.createHash('sha256').update(b).digest('hex');
async function main(){
 const [origin,out,receipt]=process.argv.slice(2);assert.equal(new URL(origin).hostname,'127.0.0.1');
 await fs.mkdir(out,{recursive:true});const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
 try{
  const page=await browser.newPage({viewport:{width:1440,height:960},acceptDownloads:true});
  const errors=[],remote=[],jobs=[];
  page.on('pageerror',e=>errors.push(e.message));page.on('request',r=>{
   if(/^https?:/.test(r.url())&&new URL(r.url()).origin!==origin)remote.push(r.url());
   if(r.method()==='POST'&&r.url().endsWith('/jobs'))jobs.push(r.url());
  });
  const button=n=>page.getByRole('button',{name:n,exact:true}),select=n=>page.getByRole('combobox',{name:n,exact:true});
  const download=async control=>{const [d]=await Promise.all([page.waitForEvent('download'),control.click()]);return fs.readFile(await d.path());};
  const api=await (await page.request.get(origin+'/api/guides')).json();assert(api.guides.length>=7);
  const files=[];for(const g of api.guides){
   const resources={};for(const [key,r] of Object.entries({document:g.document,project:g.project})){
    if(!r)continue;const res=await page.request.get(origin+r.url);assert.ok(res.ok());const bytes=await res.body();
    assert.equal(bytes.length,r.bytes);assert.equal(hash(bytes),r.sha256);resources[key]={bytes:r.bytes,sha256:r.sha256};
    if(key==='project'){const json=JSON.parse(bytes),validated=await page.request.post(origin+'/api/projects/validate',{data:json});assert.ok(validated.ok(),await validated.text());}
   }
   files.push({id:g.id,resources});
  }
  await page.goto(origin);await button('Help').click();await button('Local engineering guides').click();
  const region=page.getByRole('region',{name:'Installed engineering guides'});await region.waitFor();
  const search=region.getByRole('searchbox',{name:'Search guides'});
  await search.fill('unlisted-meteorite');assert.equal(await region.locator('details').count(),0);
  await button('Clear filters').click();assert.equal(await region.locator('details').count(),api.guides.length);
  const g=api.guides.find(row=>row.id==='strip-modes');assert.ok(g&&g.project);
  await select('Method').selectOption(g.method);await select('Level').selectOption(g.level);await search.fill('strip');
  const entry=region.locator('details[data-guide="strip-modes"]');
  await entry.locator('summary').focus();await page.keyboard.press('Enter');
  assert.equal(hash(await download(entry.getByRole('link',{name:/Guide Markdown/}))),g.document.sha256);
  const template=await download(entry.getByRole('link',{name:/Project JSON/}));assert.equal(hash(template),g.project.sha256);
  const dialog=page.getByRole('dialog');await dialog.screenshot({path:path.join(out,'desktop.png')});
  await page.setViewportSize({width:390,height:844});const rect=await dialog.boundingBox();assert(rect.x>=-1&&rect.x+rect.width<=391);
  await dialog.screenshot({path:path.join(out,'mobile.png')});await button('Open as new project').click();
  await page.locator('.geometry-3d-host canvas').waitFor();
  const actual=JSON.parse(await download(button('Save project file'))),reference=JSON.parse(template);
  assert.notEqual(actual.id,reference.id);assert.deepEqual(actual.geometry,reference.geometry);assert.deepEqual(actual.studies,reference.studies);
  await button('Help').click();await button('Local engineering guides').click();await region.waitFor();
  assert.equal(await button('Open as new project').count(),0);await page.keyboard.press('Escape');await dialog.waitFor({state:'hidden'});
  for(const items of [errors,remote,jobs])assert.deepEqual(items,[]);
  await fs.writeFile(receipt,JSON.stringify({schema:'isophotonix-installed-guide-browser-v1',guides:files,opened:g.id,
   project_copy_has_new_id:true,matched_geometry_and_studies:true,keyboard:true,viewports:[1440,390],page_errors:errors,external_requests:remote,submitted_jobs:jobs},null,2)+'\n');
  console.log(files.length+' offline guides verified at both viewport widths');
 }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
