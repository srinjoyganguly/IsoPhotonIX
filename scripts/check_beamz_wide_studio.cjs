/** Check the two measured wider-guide geometries through the local Studio starter and export. */
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const {chromium} = require('playwright');

async function main() {
  const [origin, output] = process.argv.slice(2);
  assert(['localhost','127.0.0.1','[::1]'].includes(new URL(origin).hostname));
  const browser = await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL || undefined});
  const records = [];
  try {
    for (const [value,id] of [['beamzWide','wide-gap'],['beamzWeak','weak-insert']]) {
      const page = await browser.newPage({acceptDownloads:true});
      page.setDefaultTimeout(90000);
      const errors = [];
      page.on('pageerror', error => errors.push(error.message));
      page.on('response',async response => {
        if(response.status()>=400 && new URL(response.url()).pathname.startsWith('/api/'))
          console.error('Studio response',response.status(),new URL(response.url()).pathname,(await response.text()).slice(0,600));
      });
      const button = name => page.getByRole('button',{name,exact:true});
      await page.goto(origin);
      await page.getByLabel('Project name',{exact:true}).fill('Wider planar validation '+id+' '+Date.now());
      await page.getByRole('combobox',{name:'Starting geometry'}).selectOption(value);
      await button('Create project').click();
      await page.locator('.geometry-3d-host canvas').waitFor();
      await button('Studies & results').click();
      const target = page.getByRole('combobox',{name:'Execution target',exact:true});
      assert.equal(await target.inputValue(),'');
      await target.selectOption('cpu');
      await page.getByLabel('Planar propagation geometry check',{exact:true}).waitFor();
      await button('Add study').click();
      await button('Run planar pulse study').waitFor();
      const [d] = await Promise.all([page.waitForEvent('download'),button('Save project file').click()]);
      const project = JSON.parse(await fs.readFile(await d.path()));
      const objects = project.geometry.objects;
      const study = project.studies[0].settings;
      assert.equal(study.input_core_object_id,'launch');
      assert.equal(study.output_core_object_id,'receive');
      assert.equal(study.device,'cpu');
      assert(objects.every(o=>o.size.y===1.5));
      if(id==='weak-insert') {
        const insert=objects.find(o=>o.id==='segment');
        assert.equal(insert.size.x,.5);assert.equal(insert.refractive_index,1.98);
      } else {
        assert.equal(objects.length,2);
      }
      const exportCode=button('Export Python + notebook');
      await exportCode.waitFor();
      await page.waitForFunction(()=>[...document.querySelectorAll('button')].some(b=>b.textContent==='Export Python + notebook' && !b.disabled),{},{timeout:30000})
        .catch(async error=>{throw new Error(error.message+' '+(await page.locator('main').innerText()).slice(-5000));});
      const [code] = await Promise.all([page.waitForEvent('download'),exportCode.click()]);
      assert((await fs.readFile(await code.path())).toString('latin1').includes('study.ipynb'));
      assert.deepEqual(errors,[]);
      records.push({id,objects:objects.map(o=>({id:o.id,length_um:o.size.x,width_um:o.size.y,index:o.refractive_index})),device:study.device,exported_program:true});
      await page.close();
    }
  } finally {await browser.close();}
  await fs.writeFile(output,JSON.stringify({records},null,2)+'\n',{flag:'wx'});
}
main().catch(error=>{console.error(error);process.exitCode=1;});
