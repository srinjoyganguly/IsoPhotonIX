/** Import a finite open step as a normal Studio project, solve it and verify the withheld third-port phase. */
const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const {chromium}=require('playwright');

async function main(){
  const [origin,projectPath,receipt]=process.argv.slice(2);
  assert.equal(new URL(origin).hostname,'127.0.0.1');
  const project=await fs.readFile(projectPath);
  const browser=await chromium.launch({channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||'chrome',headless:true});
  try {
    const page=await browser.newPage({viewport:{width:1440,height:900}}),errors=[],external=[];
    page.on('pageerror',e=>errors.push(e.message));
    page.on('request',r=>{if(/^https?:/.test(r.url())&&new URL(r.url()).origin!==origin)external.push(r.url());});
    await page.goto(origin);
    await page.getByLabel('Open project file',{exact:true}).setInputFiles({name:'open-port-study.json',mimeType:'application/json',buffer:project});
    await page.locator('.geometry-3d-host canvas').waitFor({timeout:60000});
    await page.getByRole('button',{name:'Studies & results',exact:true}).click();
    const run=page.getByRole('button',{name:'Run full-vector expansion',exact:true});
    let id;
    for(let attempt=0;attempt<4&&!id;attempt++){
      await page.waitForFunction(async()=>!(await (await fetch('/api/jobs')).json()).some(s=>['running','starting'].includes(s.status)),null,{timeout:300000,polling:1000});
      const [response]=await Promise.all([page.waitForResponse(r=>r.request().method()==='POST'&&new URL(r.url()).pathname.endsWith('/jobs')),run.click({timeout:30000})]);
      if(response.status()===409&&(await response.text()).includes('already active'))continue;
      assert.ok(response.ok(),await response.text());id=(await response.json()).id;
    }
    assert.ok(id);
    const status=page.getByText(/^Run status · (completed|failed|interrupted|cancelled)$/);
    await status.waitFor({timeout:600000});assert.equal(await status.innerText(),'Run status · completed');
    const result=page.locator('section[aria-label="Full-vector scattering results"]');
    await result.getByLabel('Incident channel').selectOption('2');
    const signed=result.locator('details').filter({has:page.locator('[data-s-real]')});
    await signed.locator(':scope > summary').click();
    const response=await page.request.get(origin+'/api/jobs/'+id+'/vector-eme?section=0&channel=2&fraction=0.5');
    assert.ok(response.ok());
    const q=await response.json();assert.equal(q.S_re[0].length,6);
    const from=2,to=5,continuity=q.status[0].native_continuity_residuals[0][from];
    assert.ok(continuity>.10);assert.equal(await signed.locator('[data-s-phase]').textContent(),'Withheld');
    assert.equal(await signed.locator('[data-s-real]').textContent(),q.S_re[0][to][from].toPrecision(8));
    assert.equal(await signed.locator('[data-s-imag]').textContent(),q.S_im[0][to][from].toPrecision(8));
    const passport=await (await page.request.get(origin+'/api/jobs/'+id+'/passport')).json();
    const recorded=passport.numerical.open_port_identities;assert.equal(recorded.length,6);
    assert.ok(recorded.every(r=>r.tangential_EH_overlap>=.95&&r.margin_over_other_seeds>=.05&&r.rejected_initial_poles.length>0));
    await result.getByLabel('Incident channel').selectOption('0');
    await page.waitForFunction(()=>{const l=document.querySelector('a[download="full-vector-response.json"]');return l&&new URL(l.href).searchParams.get('channel')==='0';});
    const first=await (await page.request.get(origin+'/api/jobs/'+id+'/vector-eme?section=0&channel=0&fraction=0.5')).json();
    assert.equal(await signed.locator('[data-s-phase]').textContent(),Math.atan2(first.S_im[0][3][0],first.S_re[0][3][0]).toFixed(7));
    assert.deepEqual(errors,[]);assert.deepEqual(external,[]);
    await fs.writeFile(receipt,JSON.stringify({native_job:id,reference_planes_um:q.reference_planes_x_um,measured_modes_per_terminal:3,
      recovered_terminal_records:recorded.length,minimum_seed_overlap:Math.min(...recorded.map(r=>r.tangential_EH_overlap)),
      third_incident_continuity:continuity,third_port_phase:'Withheld',first_port_phase_verified:true,
      native_result_qualification:q.qualified,errors,external},null,2)+'\n');
  } finally {await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
