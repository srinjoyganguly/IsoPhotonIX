/** Exercise coupled component widths and a real exported two-port sweep in installed Studio. */
const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const path=require('node:path');
const {chromium}=require('playwright');

async function main(){
  const [origin,projectFile,out]=process.argv.slice(2);
  assert.equal(new URL(origin).hostname,'127.0.0.1');
  const project=JSON.parse(await fs.readFile(projectFile,'utf8'));
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
  try{
    const page=await browser.newPage({viewport:{width:1440,height:1000},acceptDownloads:true});
    const errors=[],external=[];
    page.on('pageerror',e=>errors.push(e.message));
    page.on('request',r=>{if(/^https?:/.test(r.url())&&new URL(r.url()).origin!==origin)external.push(r.url());});
    await page.goto(origin);
    await page.getByLabel('Open project file',{exact:true}).setInputFiles({name:'parametric-gap.isophotonix.json',mimeType:'application/json',buffer:await fs.readFile(projectFile)});
    const btn=name=>page.getByRole('button',{name,exact:true});
    await btn('Studies & results').click();
    await page.locator('summary',{hasText:'Parameter sweep'}).click();
    const panel=page.locator('.sweep-panel'), axis=panel.getByRole('group',{name:'Axis 1'});
    await axis.getByRole('combobox',{name:'Parameter',exact:true}).selectOption('component.width_um');
    const selection=axis.getByRole('listbox',{name:'Components to change together'});
    await selection.selectOption(project.geometry.components.map(c=>c.id));
    await axis.getByLabel('Values, separated by commas').fill('0.001, 0.75');
    await btn('Preview sweep').click();await panel.getByRole('alert').waitFor();
    assert.match(await panel.getByRole('alert').textContent(),/width|finite number/i);
    await axis.getByLabel('Values, separated by commas').fill('0.625, 0.75');
    const preview=page.waitForResponse(r=>r.url().includes('/sweep/plan')&&r.status()===200);
    await btn('Preview sweep').click();const plan=await(await preview).json();
    assert.equal(plan.axes[0].unit,'µm');assert.deepEqual(plan.axes[0].objects,project.geometry.components.map(c=>c.id));
    const submitted=page.waitForResponse(r=>r.url().includes('/sweep/queue')&&r.status()===202);
    await btn('Queue sweep').click();const ticket=await(await submitted).json();
    await fs.writeFile(path.join(out,'ticket.json'),JSON.stringify(ticket,null,2)+'\n');
    await panel.getByText('2 of 2 cases completed.',{exact:true}).waitFor({timeout:1800000});
    const report=await(await page.request.get(origin+'/api/analysis/project-sweeps/'+ticket.request_id+'?parameter=S21')).json();
    assert.ok(report.complete&&report.cases.every(c=>c.samples.length===5&&c.samples.every(s=>s.valid)));
    const download=page.waitForEvent('download');await panel.getByRole('link',{name:'Export sweep Python and notebook'}).click();
    await(await download).saveAs(path.join(out,'recipe.zip'));
    await page.setViewportSize({width:390,height:844});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth+1));
    await panel.getByRole('combobox',{name:'Port coefficient',exact:true}).selectOption('S11');
    await page.waitForFunction(()=>[...document.querySelectorAll('.sweep-panel tbody tr')].some(r=>r.textContent.includes('S11')));
    await panel.screenshot({path:path.join(out,'recipe.png')});
    assert.deepEqual(external,[]);assert.deepEqual(errors,[]);
    await fs.writeFile(path.join(out,'ui.json'),JSON.stringify({plan_sha256:plan.plan_sha256,request_id:ticket.request_id,
      components:plan.axes[0].objects,invalid_width_rejected:true,widths_px:[1440,390],export_downloaded:true,
      native_jobs:report.cases.map(c=>c.job_id),errors,external},null,2)+'\n');
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
