/** Run real local vector modes and inspect the registered failed mesh-area criterion in Studio. */
const fs=require('node:fs/promises'), path=require('node:path'), crypto=require('node:crypto');
const assert=require('node:assert/strict'), {chromium}=require('playwright');
async function main(){
  const [origin,out,receipt]=process.argv.slice(2);
  assert.equal(new URL(origin).hostname,'127.0.0.1');
  await fs.mkdir(out,{recursive:true});
  const browser=await chromium.launch({channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined,headless:true});
  try{
    const p=await browser.newPage({viewport:{width:1440,height:1000},acceptDownloads:true});
    const remote=[],errors=[];
    p.on('pageerror',e=>errors.push(e.message));
    p.on('request',r=>{if(/^https?:/.test(r.url())&&new URL(r.url()).origin!==origin)remote.push(r.url());});
    const label=name=>p.getByLabel(name,{exact:true}),button=name=>p.getByRole('button',{name,exact:true});
    const select=name=>p.getByRole('combobox',{name,exact:true});
    await p.goto(origin);await label('Project name').fill('Finite strip mesh qualification');
    await select('Starting geometry').selectOption('vector');await button('Create project').click();
    await p.locator('.geometry-3d-host canvas').waitFor();await button('Studies & results').click();
    await select('Cross-section execution target').selectOption('mpb/cpu');await select('Mode family').selectOption('quasi-TM');
    await label('Transverse cells per µm').fill('48');await button('Add study').click();
    await p.getByText('Parameter sweep',{exact:true}).click();
    await button('Set up strip mesh check').click();
    await label('Values, separated by commas').fill('48, 64, 96');
    await label('Relative index limit (%)').fill('0.5');await label('Relative area limit (%)').fill('1');
    const [pp]=await Promise.all([p.waitForResponse(r=>new URL(r.url()).pathname.endsWith('/sweep/plan')),button('Preview sweep').click()]);
    assert(pp.ok(),await pp.text());const plan=await pp.json();
    assert.deepEqual(plan.sampling.strip_mesh_limits,{relative_neff:.005,relative_area:.01});
    await label('Relative area limit (%)').fill('2');assert.equal(await button('Queue sweep').count(),0);
    await label('Relative area limit (%)').fill('1');await button('Preview sweep').click();
    const [qq]=await Promise.all([p.waitForResponse(r=>new URL(r.url()).pathname.endsWith('/sweep/queue')),button('Queue sweep').click()]);
    assert(qq.ok(),await qq.text());const queued=await qq.json();
    await p.getByText('3 of 3 cases completed.',{exact:true}).waitFor({timeout:240000});
    const region=p.getByRole('region',{name:'Strip sweep results'}),table=region.getByRole('table',{name:'Native strip modes'});
    assert.equal(await table.getByRole('row').count(),4);
    const report=(await (await p.request.get(origin+'/api/analysis/project-sweeps/'+queued.request_id)).json());
    assert.equal(report.mesh_comparison.status,'exceeds limits');
    for(const c of report.cases){
      const row=table.getByRole('row').nth(c.index+1);
      assert((await row.innerText()).includes(Number(c.mode.n_eff.toPrecision(7)).toString()));
      assert((await row.innerText()).includes(Number(c.mode.mode_area_um2.toPrecision(7)).toString()));
      assert(c.mode.qualified);assert((await row.innerText()).includes('Qualified'));
    }
    assert.equal(await p.getByRole('region',{name:'Scrollable sweep measurements'}).count(),0);
    const pairs=report.mesh_comparison.pairs;
    assert.deepEqual(pairs.map(v=>v.status),['within limits','exceeds limits']);
    const download=p.getByRole('link',{name:'Export sweep Python and notebook'});
    const [d]=await Promise.all([p.waitForEvent('download'),download.click()]);const bytes=await fs.readFile(await d.path());
    await fs.writeFile(path.join(out,'measured-mesh.zip'),bytes);
    await region.scrollIntoViewIfNeeded();await region.screenshot({path:path.join(out,'desktop.png')});
    await p.setViewportSize({width:390,height:820});assert(await region.isVisible());
    assert(await p.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth));
    assert.equal(await table.getByRole('row').count(),4);await region.screenshot({path:path.join(out,'mobile.png')});
    assert.deepEqual(remote,[]);assert.deepEqual(errors,[]);
    await fs.writeFile(receipt,JSON.stringify({schema:'isophotonix-strip-mode-sweep-studio-qualification',version:1,
      request_id:queued.request_id,plan_sha256:plan.plan_sha256,threshold_edit_invalidated_preview:true,
      axes:report.axes,limits:report.mesh_comparison.criteria,mesh_status:report.mesh_comparison.status,
      jobs:report.cases.map(c=>({id:c.job_id,mode:c.mode})),pairs,desktop_mobile_matched:true,
      archive_sha256:crypto.createHash('sha256').update(bytes).digest('hex'),external_requests:remote.length,page_errors:errors},null,2)+'\n',{flag:'wx'});
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1});
