/** Round-trip the causal interface rule through the actual Studio editor and project export. */
const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const {chromium}=require('playwright');
async function main(){
  const [origin,projectFile,receiptFile]=process.argv.slice(2);
  assert.equal(new URL(origin).hostname,'127.0.0.1');
  const project=JSON.parse(await fs.readFile(projectFile));
  const browser=await chromium.launch({channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined,headless:true});
  const errors=[],remote=[],records=[];
  try{
    const page=await browser.newPage({acceptDownloads:true});
    const button=name=>page.getByRole('button',{name,exact:true});
    page.on('pageerror',e=>errors.push(e.message));
    page.on('request',r=>{if(/^https?:/.test(r.url())&&new URL(r.url()).origin!==origin)remote.push(r.url());});
    await page.goto(origin);
    await page.getByLabel('Open project file',{exact:true}).setInputFiles({name:'causal-guide.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(project))});
    await button('Studies & results').click();
    for(const target of ['meep/cpu','fdtdx/cpu']){
      await button('Edit study').click();
      await page.getByRole('combobox',{name:'Execution target',exact:true}).selectOption(target);
      const sampling=page.locator('select[name=sampling]');
      await sampling.selectOption('cell-center');
      await sampling.selectOption('yee-half-open');
      await page.getByText('Native electric update sites on each voxel face receive the same Lorentz material label in both solvers.',{exact:true}).waitFor();
      await page.getByText('The solver accepts the scene, source and physical probe.',{exact:true}).waitFor({timeout:90000});
      await button('Apply settings').click();
      const [download]=await Promise.all([page.waitForEvent('download'),button('Save project file').click()]);
      const saved=JSON.parse(await fs.readFile(await download.path()));
      const settings=saved.studies[0].settings;
      assert.equal(settings.interface_sampling,'yee-half-open');
      assert.equal(settings.solver+'/'+settings.device,target);
      assert.deepEqual(saved.geometry,project.geometry);
      records.push({target,sampling:settings.interface_sampling});
    }
    assert.deepEqual(errors,[]);assert.deepEqual(remote,[]);
    await fs.writeFile(receiptFile,JSON.stringify({records,errors,remote},null,2)+'\n');
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
