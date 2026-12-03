/** Reopen the measured real GDS-derived project, preserve all rails and verify their native planes. */
const fs=require('node:fs/promises'),assert=require('node:assert/strict');
const {chromium}=require('playwright');
async function main(){
  const [origin,projectPath,reportPath]=process.argv.slice(2);
  assert.ok(['127.0.0.1','localhost'].includes(new URL(origin).hostname));
  const doc=JSON.parse(await fs.readFile(projectPath,'utf8'));
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
  try {
    const page=await browser.newPage({viewport:{width:1440,height:980},acceptDownloads:true});const errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    const select=name=>page.getByRole('combobox',{name,exact:true});
    const button=name=>page.getByRole('button',{name,exact:true});
    await page.goto(origin);
    await page.getByLabel('Open project file',{exact:true}).setInputFiles(projectPath);
    await page.locator('.geometry-3d-host canvas').waitFor();await button('Studies & results').click();
    await button('Edit study').click();
    const rails=doc.studies[0].settings.core_object_ids;
    assert.equal(await select('Left or straight core').inputValue(),rails[0]);
    assert.equal(await select('Middle core (double gap)').inputValue(),rails[1]);
    assert.equal(await select('Right core (optional)').inputValue(),rails[2]);
    await page.waitForFunction(()=>[...document.querySelectorAll('option')].some(o=>o.value==='meep/cpu'&&!o.disabled));
    assert.equal(await select('Execution target').inputValue(),'meep/cpu');
    const admission=page.getByLabel('Two-port geometry check',{exact:true});await admission.waitFor();
    const view=await admission.innerText();assert.match(view,/3\.5 µm/);assert.match(view,/-3\.5 µm/);assert.match(view,/0\.5 µm/);
    await select('Middle core (double gap)').selectOption('');
    await page.getByRole('alert').filter({hasText:'Every scene solid'}).waitFor();assert.ok(await button('Apply settings').isDisabled());
    await select('Middle core (double gap)').selectOption(rails[1]);await admission.waitFor();
    await button('Apply settings').click();
    const [download]=await Promise.all([page.waitForEvent('download'),button('Save project file').click()]);
    const saved=JSON.parse(await fs.readFile(await download.path(),'utf8'));
    assert.deepEqual(saved,doc);assert.deepEqual(errors,[]);
    const report={schema:'isophotonix-mask-ports-studio-v1',project:doc.id,rails_reopened:rails,
      three_dimensional_canvas:true,saved_project_identical:true,state_after_unbound_middle:'blocked',readout:view,errors};
    await fs.writeFile(reportPath,JSON.stringify(report,null,2)+'\n',{flag:'wx'});
    console.log(JSON.stringify(report));
  }finally{await browser.close();}
}
main().catch(err=>{console.error(err);process.exitCode=1;});
