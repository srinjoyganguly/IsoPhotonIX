/** Open an actual local multilayer project, acquire a basis sequence and inspect both verdicts. */
const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const path=require('node:path');
const {chromium}=require('playwright');

async function main() {
  const [origin, projectPath, out]=process.argv.slice(2);
  assert.equal(new URL(origin).hostname,'127.0.0.1');
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
  try {
    const page=await browser.newPage({viewport:{width:1440,height:1000},acceptDownloads:true});
    const errors=[],external=[];
    page.on('pageerror',e=>errors.push(e.message));
    page.on('request',r=>{if(/^https?:/.test(r.url())&&new URL(r.url()).origin!==origin)external.push(r.url());});
    await page.goto(origin);
    await page.getByLabel('Open project file',{exact:true}).setInputFiles({name:'multiorder.isophotonix.json',mimeType:'application/json',buffer:await fs.readFile(projectPath)});
    const button=name=>page.getByRole('button',{name,exact:true});
    await button('Studies & results').click();
    await page.locator('summary',{hasText:'Parameter sweep'}).click();
    await button('Set up basis convergence').click();
    await button('Preview sweep').click();
    const submission=page.waitForResponse(r=>r.url().includes('/sweep/queue?')&&r.status()===202);
    await button('Queue sweep').click();
    const ticket=await(await submission).json();
    assert.equal(ticket.jobs.length,4);
    const panel=page.getByRole('region',{name:'Fourier basis convergence'});
    await panel.getByText('Basis stability passed',{exact:true}).waitFor({timeout:180000});
    const rows=panel.locator('tbody tr');assert.equal(await rows.count(),3);
    const original=await(await page.request.get(origin+await panel.getByText('Export convergence data').getAttribute('href'))).json();
    assert.deepEqual(original.pairs.map(p=>p.status),['failed','passed','passed']);
    assert.equal(original.recommended_half_orders,63);
    await panel.locator('summary',{hasText:'Comparison tolerances'}).click();
    await panel.getByLabel('Absolute order power change').fill('0.000000000001');
    await panel.getByLabel('Wrapped phase change (rad)').fill('0.0000000001');
    await button('Apply tolerances').click();
    await panel.getByText('Basis stability failed',{exact:true}).waitFor();
    const strict=await(await page.request.get(origin+await panel.getByText('Export convergence data').getAttribute('href'))).json();
    assert.equal(strict.recommended_half_orders,null);
    const link=panel.getByText('Export convergence Python and notebook');
    const zipped=await page.request.get(origin+await link.getAttribute('href'));
    assert.equal(zipped.status(),200);assert.equal((await zipped.body()).subarray(0,2).toString(),'PK');
    await panel.getByLabel('Absolute order power change').fill('0.005');
    await panel.getByLabel('Wrapped phase change (rad)').fill('0.08');
    await button('Apply tolerances').click();
    await panel.getByText('Basis stability passed',{exact:true}).waitFor();
    await panel.locator('summary',{hasText:'Comparison tolerances'}).click();
    await panel.scrollIntoViewIfNeeded();
    await panel.screenshot({path:path.join(out,'basis-convergence.png')});
    await page.setViewportSize({width:390,height:844});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth));
    assert.deepEqual(errors,[]);assert.deepEqual(external,[]);
    await fs.writeFile(path.join(out,'basis-studio.json'),JSON.stringify({schema:'isophotonix-basis-installed-studio-v1',
      request_id:ticket.request_id,source_project:original.plan_sha256,job_ids:ticket.jobs.map(j=>j.job_id),default_status:original.status,
      strict_status:strict.status,reported_half_orders:original.recommended_half_orders,native_pairs:original.pairs.length,
      actual_target:original.cases[0].actual_device,viewports:[1440,390],page_errors:errors,external_requests:external},null,2)+'\n');
  } finally {await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
