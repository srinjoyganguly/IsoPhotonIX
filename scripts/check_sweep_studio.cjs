/** Drive the four physical grating cases through the installed Studio and download the whole batch. */
const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const path=require('node:path');
const {chromium}=require('playwright');

async function main(){
  const [base,out]=process.argv.slice(2);
  assert.ok(['localhost','127.0.0.1'].includes(new URL(base).hostname));
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
  try{
    const p=await browser.newPage({viewport:{width:1440,height:1000},acceptDownloads:true});
    const errors=[],external=[];p.on('pageerror',e=>errors.push(e.message));
    p.on('request',r=>{if(/^https?:/.test(r.url())&&new URL(r.url()).origin!==base)external.push(r.url());});
    const btn=n=>p.getByRole('button',{name:n,exact:true});
    const field=n=>p.getByLabel(n,{exact:true});
    await p.goto(base);
    await field('Project name').fill('Four-case grating tolerance study');
    await p.getByRole('combobox',{name:'Starting geometry',exact:true}).selectOption('blazed');
    await btn('Create project').click();await p.locator('.geometry-3d-host canvas').waitFor();
    await btn('Studies & results').click();
    await field('Fourier orders on each side').fill('15');await p.getByRole('combobox',{name:'Execution target',exact:true}).selectOption('cpu');
    await field('Periodic geometry check').waitFor();await btn('Add study').click();
    await p.locator('summary',{hasText:'Parameter sweep'}).click();
    const panel=p.locator('.sweep-panel');const values=panel.getByLabel('Values, separated by commas');
    await values.nth(0).fill('0, 0');await btn('Preview sweep').click();await panel.getByRole('alert').waitFor();
    assert.match(await panel.getByRole('alert').textContent(),/distinct/i);
    await values.nth(0).fill('0, 8');await btn('Add second parameter').click();
    await panel.getByRole('listbox',{name:/Solids to change together/}).selectOption('layer-1');
    await values.nth(1).fill('0.49, 0.519');
    const planEvent=p.waitForResponse(r=>r.url().includes('/sweep/plan')&&r.status()===200);
    await btn('Preview sweep').click();const plan=await (await planEvent).json();
    assert.equal(plan.cases.length,4);assert.equal(plan.solver,'fourier-modal');assert.equal(plan.device,'cpu');
    const queueEvent=p.waitForResponse(r=>r.url().includes('/sweep/queue')&&r.status()===202);
    await btn('Queue sweep').click();const queued=await (await queueEvent).json();
    await fs.writeFile(path.join(out,'queued.json'),JSON.stringify({plan,queued},null,2));
    assert.equal(new Set(queued.jobs.map(j=>j.job_id)).size,4);assert.ok(queued.fully_submitted);
    const complete=panel.getByText('4 of 4 cases completed.',{exact:true});await complete.waitFor({timeout:180000});
    await panel.getByLabel('Signed order').fill('-1');await panel.getByText('T order -1',{exact:true}).first().waitFor();
    const again=p.waitForResponse(r=>r.url().includes('/sweep/queue')&&r.status()===202);
    await btn('Resume same sweep').click();const retry=await(await again).json();assert.deepEqual(retry.jobs.map(j=>j.job_id),queued.jobs.map(j=>j.job_id));
    await complete.waitFor();await panel.getByText('T order -1',{exact:true}).first().waitFor();
    await panel.screenshot({path:path.join(out,'sweep.png')});
    const report=await(await p.request.get(base+'/api/analysis/project-sweeps/'+queued.request_id+'?order=-1')).json();
    assert.ok(report.complete);const rows=await panel.locator('tbody tr').allTextContents();assert.equal(rows.length,4);
    const [download]=await Promise.all([p.waitForEvent('download'),panel.getByRole('link',{name:'Export sweep Python and notebook'}).click()]);
    await download.saveAs(path.join(out,'sweep.zip'));
    await p.setViewportSize({width:390,height:844});
    assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth+1));
    assert.deepEqual(errors,[]);assert.deepEqual(external,[]);
    await fs.writeFile(path.join(out,'studio.json'),JSON.stringify({plan_sha256:plan.plan_sha256,request_id:queued.request_id,
      jobs:queued.jobs,rendered_rows:rows,report,retry_same_ids:true,duplicate_values_rejected:true,widths_px:[1440,390],page_errors:errors,external_requests:external},null,2)+'\n');
    console.log(queued.request_id,rows);
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
