/** Inspect native modal-mesh planning and four recorded acquisitions through the installed Studio. */
const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const crypto=require('node:crypto');
const {chromium}=require('playwright');
async function main(){
  const [origin,projectFile,idsFile,screenshot,receiptFile]=process.argv.slice(2);
  assert.ok(['127.0.0.1','localhost','[::1]'].includes(new URL(origin).hostname));
  const ids=Object.values(JSON.parse(await fs.readFile(idsFile,'utf8'))),project=JSON.parse(await fs.readFile(projectFile,'utf8'));
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
  try{
    const page=await browser.newPage({viewport:{width:1440,height:990},acceptDownloads:true});
    const errors=[];page.on('pageerror',e=>errors.push(e.message));
    const button=name=>page.getByRole('button',{name,exact:true}),label=name=>page.getByLabel(name,{exact:true});
    const jobIdsBox=page.locator('details.modal-mesh textarea');
    const select=name=>page.getByRole('combobox',{name,exact:true});
    const hash=bytes=>crypto.createHash('sha256').update(bytes).digest('hex');
    async function dl(action){const [d]=await Promise.all([page.waitForEvent('download'),action.click()]);return fs.readFile(await d.path());}
    await page.goto(origin);
    let second,stock;
    const resumed=process.env.ISOPHOTONIX_MESH_RESUME_PROJECT;
    if(resumed){
      stock=JSON.parse(await fs.readFile(resumed,'utf8'));
      const old=await (await page.request.get(origin+'/api/projects/'+stock.id+'/jobs')).json();
      assert.equal(old.length,2);
      const individual=await (await page.request.get(origin+'/api/jobs/'+old[0].id)).json();
      const id=individual.queue.mesh_request.request_id;
      const reopen=await page.request.post(origin+'/api/projects/'+stock.studies[0].id+'/mesh/queue?resolution=16&resolution=18&request_id='+id,{data:stock});
      assert.ok(reopen.ok(),await reopen.text());second=await reopen.json();
      assert.deepEqual(second.jobs.map(j=>j.id).sort(),old.map(j=>j.id).sort());assert.equal(second.request_id,id);
    }else{
    await label('Project name').fill('Quarter-micrometre mesh verification');
    await select('Starting geometry').selectOption('gap');await button('Create project').click();
    await button('Studies & results').click();
    await page.waitForFunction(()=>Array.from(document.querySelectorAll('.study-content option')).some(o=>o.value==='meep/cpu'&&!o.disabled),null,{timeout:180000});
    await select('Execution target').selectOption('meep/cpu');await button('Add study').click();
    await page.getByText('Mesh convergence',{exact:true}).click();
    await label('Mesh resolutions (cells/µm)').fill('16,18');await button('Preview mesh series').click();
    const attempts=[];let first;
    // Deliver the first request to the real scheduler, then drop only its HTTP response.
    await page.route('**/mesh/queue?**',async route=>{
      attempts.push(new URL(route.request().url()).searchParams.get('request_id'));
      if(attempts.length===1){
        const backend=await route.fetch();assert.ok(backend.ok(),await backend.text());first=await backend.json();
        await route.abort('failed');
      }else await route.continue();
    });
    await button('Queue this mesh series').click();
    await page.getByRole('alert').filter({hasText:/fetch|network/i}).waitFor();
    assert.equal(first.jobs.length,2);assert.ok(first.complete);
    const retry=page.waitForResponse(r=>r.url().includes('/mesh/queue?'));
    await button('Queue this mesh series').click();const accepted=await retry;assert.ok(accepted.ok());
    second=await accepted.json();assert.ok(second.complete);
    assert.deepEqual(second.jobs.map(j=>j.id),first.jobs.map(j=>j.id));assert.equal(attempts[0],attempts[1]);
    await page.unroute('**/mesh/queue?**');
    stock=JSON.parse(await dl(button('Save project file')));
    const list=await (await page.request.get(origin+'/api/projects/'+stock.id+'/jobs')).json();
    assert.equal(list.length,2);console.log('Two real mesh jobs admitted:',second.jobs.map(j=>j.id).join(', '));
    await button('‹ Projects').click();
    }
    await label('Open project file').setInputFiles({name:'gap-project.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(project))});
    await button('Studies & results').click();await page.getByText('Mesh convergence',{exact:true}).click();
    await label('Mesh resolutions (cells/µm)').fill('16, 14');await button('Preview mesh series').click();
    await page.getByRole('alert').filter({hasText:'increasing'}).waitFor();
    await label('Mesh resolutions (cells/µm)').fill('14,16,18,20');
    const req=page.waitForResponse(r=>r.url().includes('/mesh/plan?'));
    await button('Preview mesh series').click();const planned=await req;assert.ok(planned.ok());const cost=await planned.json();
    const table=page.getByRole('region',{name:'Mesh series estimate'});
    await table.waitFor();assert.equal(await table.locator('tbody tr').count(),4);
    for(let i=0;i<cost.cases.length;i++){
      const c=cost.cases[i],cells=await table.locator('tbody tr').nth(i).locator('th,td').allTextContents();
      assert.equal(cells[0],String(c.resolution));assert.equal(cells[1],c.estimate.grid.join(' × '));assert.equal(Number(cells[3]),4);
      assert.ok(await table.getByText(c.estimate.maximum_steps_per_stage.toLocaleString(),{exact:true}).count()>=1);
    }
    await label('Mesh resolutions (cells/µm)').fill('14, 16');await table.waitFor({state:'hidden'});
    await jobIdsBox.fill(ids[0]+','+ids[0]);await button('Compare mesh results').click();
    await page.getByRole('alert').filter({hasText:'distinct local job IDs'}).waitFor();
    await jobIdsBox.fill('');
    const selector=select('Add a completed two-port run');
    const visible=await selector.locator('option').evaluateAll(a=>a.map(o=>o.value));
    const local=ids.filter(id=>visible.includes(id));assert.ok(local.length>0);
    for(const id of local)await selector.selectOption(id);
    assert.deepEqual((await jobIdsBox.inputValue()).trim().split(/\s+/),local);
    await jobIdsBox.fill(ids.join(','));
    const parsed=page.waitForResponse(r=>r.url().includes('/api/analysis/modal-mesh?'));
    await button('Compare mesh results').click();const compared=await parsed;assert.ok(compared.ok(),await compared.text());const report=await compared.json();
    const matrix=page.getByRole('region',{name:'Measured mesh comparison'});await matrix.waitFor();
    const fmt=v=>v===null?'Unresolved':String(Number(v.toPrecision(7)));
    const verdict=v=>v===null?'Unresolved':v?'Pass':'Fail';
    let rows=0;
    for(let i=0;i<report.pairs.length;i++){
      const pair=report.pairs[i];await select('Mesh pair').selectOption(String(i));
      for(const k of ['power','phase'])assert.deepEqual(await matrix.locator('[data-mesh-count='+k+'] td').allTextContents(),['pass','fail','unresolved'].map(t=>String(pair[k][t])));
      for(let j=0;j<report.wavelength_um.length;j++){
        await select('Mesh wavelength').selectOption(String(j));
        for(const [k,x] of Object.entries(pair.entries)){
          assert.deepEqual(await matrix.locator('[data-mesh-entry='+k+'] td').allTextContents(),[fmt(x.power_fine_minus_coarse[j]),verdict(x.power_pass[j]),fmt(x.phase_fine_minus_coarse_rad[j]),verdict(x.phase_pass[j])]);rows++;
        }
      }
    }
    const raw=await dl(button('Export mesh comparison JSON'));assert.deepEqual(JSON.parse(raw),report);
    await page.setViewportSize({width:390,height:850});const mobile=await matrix.evaluate(el=>{const a=el.getBoundingClientRect();return [a.left,a.right,innerWidth];});
    assert.ok(mobile[0]>=-1&&mobile[1]<=mobile[2]+1,JSON.stringify(mobile));await page.setViewportSize({width:1440,height:990});
    await select('Mesh pair').selectOption(String(report.pairs.length-1));await select('Mesh wavelength').selectOption(String(Math.floor(report.wavelength_um.length/2)));
    if(screenshot)await matrix.screenshot({path:screenshot});
    await page.evaluate(async ({origin,jobs})=>{
      for(let i=0;i<850;i++){
        const result=await Promise.all(jobs.map(j=>fetch(origin+'/api/jobs/'+j.id).then(r=>r.json())));
        const bad=result.find(j=>['failed','cancelled'].includes(j.status));if(bad)throw Error(bad.error||bad.status);
        if(result.every(j=>j.status==='completed'))return;
        await new Promise(ok=>setTimeout(ok,1000));
      }
      throw Error('Local mesh series did not finish within its verification window.');
    },{origin,jobs:second.jobs});
    const stockQuery=new URLSearchParams(second.jobs.map(j=>['job_id',j.id]));
    const stockResponse=await page.request.get(origin+'/api/analysis/modal-mesh?'+stockQuery);
    assert.ok(stockResponse.ok(),await stockResponse.text());const stockComparison=await stockResponse.json();
    assert.deepEqual(stockComparison.runs.map(j=>j.resolution),[16,18]);assert.equal(stockComparison.pairs.length,1);
    assert.equal((await (await page.request.get(origin+'/api/projects/'+stock.id+'/jobs')).json()).length,2);
    assert.deepEqual(errors,[]);
    const checked={schema:'isophotonix-modal-mesh-studio-verification-v1',procedure:'scripts/check_modal_mesh_studio.cjs',native_jobs:report.runs.map(v=>({id:v.job_id,resolution:v.resolution,actual_device:v.actual_device,native_wall_s:v.native_wall_s})),
      thresholds:report.thresholds,pairs:report.pairs.map(p=>({resolutions:p.resolutions,outcome:p.outcome,matched_planes:p.matched_planes,power:p.power,phase:p.phase})),
      planned_max_cell_updates:cost.maximum_total_cell_updates,inspected_native_entry_wavelength_rows:rows,repeated_delivery_same_uuid:true,
      actual_quarter_micrometre_gap_batch:{request_id:second.request_id,jobs:second.jobs.map(j=>j.id),case_count_after_retry:2,
        runs:stockComparison.runs.map(r=>({resolution:r.resolution,actual_device:r.actual_device,native_wall_s:r.native_wall_s})),
        pair:{outcome:stockComparison.pairs[0].outcome,power:stockComparison.pairs[0].power,phase:stockComparison.pairs[0].phase}},
      queue_test_scope:'Real two-run queue submission. Its first successful HTTP reply was deliberately dropped; retrying the same UUID returned the original job identities. Comparison also exercised four independently recorded 0.375 µm gap runs.',
      downloaded_report_sha256:hash(raw),screenshot_sha256:screenshot?hash(await fs.readFile(screenshot)):null,mobile_width_px:390,desktop_width_px:1440};
    if(receiptFile)await fs.writeFile(receiptFile,JSON.stringify(checked,null,2)+'\n');console.log(JSON.stringify(checked));
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
