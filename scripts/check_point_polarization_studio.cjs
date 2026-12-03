/** Open the actual saved steady field project and verify every displayed ellipse against its physical reader. */
const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const crypto=require('node:crypto');
const {chromium}=require('playwright');
async function main(){
 const [origin,projectPath,originalJob,out]=process.argv.slice(2);let job=originalJob;
 assert.ok(['127.0.0.1','localhost','[::1]'].includes(new URL(origin).hostname));
 const raw=await fs.readFile(projectPath),doc=JSON.parse(raw);
 const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
 try{
  const page=await browser.newPage({acceptDownloads:true,viewport:{width:1440,height:960}});const errors=[];
  page.on('pageerror',e=>errors.push(e.message));const button=name=>page.getByRole('button',{name,exact:true});
  await page.goto(origin);await page.getByLabel('Open project file',{exact:true}).setInputFiles({name:'crystal.json',mimeType:'application/json',buffer:raw});
  await button('Studies & results').click();await page.locator('.study-link').filter({hasText:doc.studies[0].name}).click();
  const prior=await page.request.get(origin+'/api/jobs/'+originalJob);
  if(prior.status()===404){
    const submit=page.waitForResponse(r=>r.request().method()==='POST'&&new URL(r.url()).pathname.endsWith('/jobs'));
    await button('Run field study').click();const native=await submit;assert.ok(native.ok(),await native.text());
    job=(await native.json()).id;await page.getByText('Run status · completed',{exact:true}).waitFor({timeout:260000});
  }else{assert.ok(prior.ok(),await prior.text());const saved=page.locator('.studio-run-list select');await saved.selectOption(job);}
  const region=page.getByRole('region',{name:'Local polarization ellipse'});await region.waitFor();
  const plane=region.getByRole('combobox',{name:'Projection plane'}),start=region.getByLabel('Window start (fs)'),stop=region.getByLabel('Window stop (fs)');
  const fit=region.getByRole('button',{name:'Fit polarization ellipse',exact:true});const rows={};
  const tstop=await stop.inputValue();
  for(const choice of ['xy','xz','yz']){
   await plane.selectOption(choice);
   const pending=page.waitForResponse(q=>new URL(q.url()).pathname.endsWith('/polarization'));
   await fit.click();const resp=await pending;assert.ok(resp.ok(),await resp.text());const result=await resp.json();
   await region.getByText('Qualified harmonic ellipse',{exact:true}).waitFor();
   assert.equal(result.plane,choice);assert.equal(result.status,'qualified');
   assert.deepEqual((await region.locator('[data-normalized-stokes]').getAttribute('data-normalized-stokes')).split(',').map(Number),result.ellipse.normalized_stokes);
   assert.equal(Number(await region.locator('[data-signed-ellipticity]').getAttribute('data-signed-ellipticity')),result.ellipse.signed_minor_major);
   assert.ok(await region.getByRole('img',{name:'Coherent projected electric-field ellipse'}).isVisible());
   rows[choice]={stokes:result.ellipse.normalized_stokes,signed_minor_major:result.ellipse.signed_minor_major};
  }
  const [file]=await Promise.all([page.waitForEvent('download'),region.getByRole('link',{name:'Download polarization Python + notebook'}).click()]);
  const zip=await fs.readFile(await file.path());assert.equal(zip.subarray(0,2).toString(),'PK');
  await start.fill(String(Number(tstop)-.5));await fit.click();
  await region.getByText('Inconclusive harmonic fit',{exact:true}).waitFor();
  assert.ok(await region.getByText(/Fewer than four measured cycles/).isVisible());
  assert.equal(await region.locator('[data-signed-ellipticity]').count(),0);
  await stop.fill('500');await fit.click();await region.getByRole('alert').waitFor();assert.match(await region.getByRole('alert').innerText(),/time window/);
  await page.setViewportSize({width:390,height:850});const rect=await region.boundingBox();assert.ok(rect.x>=-1&&rect.x+rect.width<=391);
  assert.deepEqual(errors,[]);
  const report={schema:'isophotonix-point-polarization-studio-v1',job,source_sha256:crypto.createHash('sha256').update(raw).digest('hex'),
    checked:{three_measured_planes:rows,weak_window_withheld:true,outside_time_interval_rejected:true,mobile_width_px:390},
    downloaded_bundle_sha256:crypto.createHash('sha256').update(zip).digest('hex')};
  await fs.writeFile(out,JSON.stringify(report,null,2)+'\n',{flag:'wx'});console.log(JSON.stringify({job,planes:Object.keys(rows)}));
 }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
