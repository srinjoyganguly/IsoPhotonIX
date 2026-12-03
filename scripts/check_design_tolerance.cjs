/** Open the saved physical grating, select controlled width variations, and evaluate the registered band objective. */
const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const path=require('node:path');
const {chromium}=require('playwright');
async function main(){
  const [origin,projectFile,out,mode]=process.argv.slice(2);
  assert.equal(new URL(origin).hostname,'127.0.0.1');
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
  try{
    const page=await browser.newPage({viewport:{width:1440,height:1050},acceptDownloads:true});
    const errors=[],external=[];
    page.on('pageerror',e=>errors.push(e.message));
    page.on('request',r=>{if(/^https?:/.test(r.url())&&new URL(r.url()).origin!==origin)external.push(r.url());});
    await page.goto(origin);
    let old;
    if(mode==='resume'){
      old=JSON.parse(await fs.readFile(path.join(out,'uniform-ticket.json')));
      const project=JSON.parse(await fs.readFile(projectFile));
      const key='isophotonix.sweep.'+project.id+'.'+project.studies[0].id;
      await page.evaluate(([key,ticket])=>localStorage.setItem(key,JSON.stringify(ticket)),[key,{id:old.request_id,plan:old.plan_sha256}]);
    }
    await page.getByLabel('Open project file',{exact:true}).setInputFiles({name:'design-search.json',mimeType:'application/json',buffer:await fs.readFile(projectFile)});
    const btn=n=>page.getByRole('button',{name:n,exact:true});
    await btn('Studies & results').click();await page.locator('summary',{hasText:'Parameter sweep'}).click();
    const panel=page.locator('.sweep-panel');
    await panel.getByRole('combobox',{name:/Sampling method/}).selectOption('independent-uniform');
    await panel.getByLabel('Number of trials').fill('32');await panel.getByLabel('Random seed').fill('416550');
    await btn('Add second parameter').click();
    for(const [i,values] of ['0.447, 0.453','1.395, 1.405'].entries()){
      const group=panel.getByRole('group',{name:'Axis '+(i+1)});
      await group.getByRole('combobox',{name:/Parameter/}).selectOption('size.x');
      await group.getByRole('listbox',{name:/Solids to change together/}).selectOption('layer-'+(i+1));
      await group.getByLabel('Values, separated by commas').fill(values);
    }
    const planned=page.waitForResponse(r=>r.url().includes('/sweep/plan')&&r.status()===200);
    await btn('Preview sweep').click();const plan=await(await planned).json();
    assert.equal(plan.sampling.seed,416550);assert.equal(plan.cases.length,32);
    const submitted=page.waitForResponse(r=>r.url().includes('/sweep/queue')&&r.status()===202,{timeout:120000});
    await btn(old?'Resume same sweep':'Queue sweep').click();const queued=await(await submitted).json();
    if(old)assert.deepEqual(old.jobs.map(j=>j.job_id),queued.jobs.map(j=>j.job_id));
    await fs.writeFile(path.join(out,'uniform-ticket.json'),JSON.stringify({request_id:queued.request_id,plan_sha256:plan.plan_sha256,jobs:queued.jobs},null,2));
    assert.ok(queued.fully_submitted);assert.equal(new Set(queued.jobs.map(v=>v.job_id)).size,32);
    await panel.getByText('32 of 32 cases completed.',{exact:true}).waitFor({timeout:300000});
    await panel.getByLabel('Signed order').fill('-1');
    const design=panel.getByRole('region',{name:'Measured design objective'});
    await design.locator('[data-tolerance-interval]').waitFor();
    const url=origin+'/api/analysis/project-sweeps/'+queued.request_id+'/objective?order=-1';
    const expected=await(await page.request.get(url)).json();
    await page.waitForFunction(score=>Number(document.querySelector('[data-design-score]')?.getAttribute('data-design-score'))===score,expected.best_measured.score);
    await design.screenshot({path:path.join(out,'objective.png')});
    assert.equal(await design.locator('[data-tolerance-interval]').getAttribute('data-tolerance-interval'),expected.process_uncertainty.confidence_interval.join(','));
    const [dl]=await Promise.all([page.waitForEvent('download'),design.getByRole('link',{name:'Download objective and uncertainty'}).click()]);
    assert.deepEqual(JSON.parse(await fs.readFile(await dl.path())),expected);
    await design.getByRole('combobox',{name:/Band objective/}).selectOption('minimize-maximum');
    await design.getByLabel(/Acceptance threshold/).fill('0.01');
    await design.getByText(/0 met the threshold/).waitFor();
    await page.setViewportSize({width:390,height:844});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth+1));
    assert.deepEqual(errors,[]);assert.deepEqual(external,[]);
    await fs.writeFile(path.join(out,'uniform-objective.json'),JSON.stringify(expected,null,2)+'\n');
    await fs.writeFile(path.join(out,'uniform-studio.json'),JSON.stringify({request_id:queued.request_id,plan_sha256:plan.plan_sha256,
      widths_px:[1440,390],fully_submitted:true,distinct_jobs:32,recovered_same_jobs_after_upgrade:!!old,registered_score:expected.best_measured.score,
      failed_adverse_threshold:true,objective_download_equal:true,errors,external_requests:external},null,2)+'\n');
    console.log(queued.request_id,expected.passed,expected.failed,expected.process_uncertainty.confidence_interval);
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
