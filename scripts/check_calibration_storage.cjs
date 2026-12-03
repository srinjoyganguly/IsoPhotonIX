/** Check the optional archive catalog in an installed Studio without contacting a download host. */
const assert=require('node:assert/strict');
const {chromium}=require('playwright');
const fs=require('node:fs/promises');
async function main(){
  const [origin,receipt]=process.argv.slice(2);assert.ok(['127.0.0.1','localhost'].includes(new URL(origin).hostname));
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
  try{
    const page=await browser.newPage({viewport:{width:1440,height:1000}}),external=[],errors=[];
    page.on('request',r=>{if(new URL(r.url()).hostname!==new URL(origin).hostname)external.push(r.url());});
    page.on('pageerror',e=>errors.push(e.message));await page.goto(origin);await page.getByRole('button',{name:'Local storage',exact:true}).click();
    const dialog=page.getByRole('dialog',{name:'Local storage'});await dialog.getByText('Historical calibration archives',{exact:true}).click();
    const region=dialog.getByLabel('Historical numerical archives');await region.waitFor();
    const response=await page.request.get(origin+'/api/datasets/calibration');assert.ok(response.ok());const rows=(await response.json()).files;
    assert.equal(rows.length,89);assert.equal(rows.reduce((a,r)=>a+r.bytes,0),708043460);
    const search=region.getByLabel('Search archive names'),choose=region.getByRole('combobox',{name:'Numerical archive',exact:true});
    await search.fill('lumerical-mirror-r20');assert.equal(await choose.locator('option').count(),2);
    const row=rows.find(r=>r.id.endsWith('v014-grating3d-lumerical-mirror-r20-return-windows-arrays.npz'));
    await choose.selectOption(row.id);await region.getByText(row.sha256,{exact:true}).waitFor();
    assert.equal(await region.getByRole('link',{name:'Download this pinned archive'}).getAttribute('href'),row.url);
    assert.ok((await region.locator('pre').innerText()).includes('--id '+row.id+' --checkout .'));
    await search.fill('no-such-sample');await region.getByRole('status').filter({hasText:'No archive name'}).waitFor();await search.fill('v011-ring-arrays');
    assert.equal(await choose.locator('option').count(),1);
    await page.setViewportSize({width:390,height:850});const box=await dialog.boundingBox();assert.ok(box.x>=-1&&box.x+box.width<=391);
    await dialog.getByRole('button',{name:'Close'}).click();assert.equal(await page.getByRole('dialog').count(),0);
    assert.deepEqual(errors,[]);assert.deepEqual(external,[]);
    const report={schema:'isophotonix-calibration-catalog-studio-v1',procedure:'scripts/check_calibration_storage.cjs',
      archive_count:rows.length,optional_bytes:708043460,selected_id:row.id,size_bytes:row.bytes,sha256:row.sha256,
      origin_revision:row.revision,network_requests_outside_localhost:0,checks:['catalog','search','empty search','pinned data link','digest','explicit restore command','390 and 1440 px viewports']};
    if(receipt)await fs.writeFile(receipt,JSON.stringify(report,null,2)+'\n');console.log(JSON.stringify(report));
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
