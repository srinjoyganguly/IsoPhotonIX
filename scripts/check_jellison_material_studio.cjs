/** Exercise the specimen-specific fit and independently sourced optical comparison. */
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const {chromium} = require('playwright');

async function main() {
  const [base, destination]=process.argv.slice(2);
  assert.equal(new URL(base).hostname,'127.0.0.1');
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
  const report={views:[]};
  try {
    for (const width of [1440,390]) {
      const page=await browser.newPage({viewport:{width,height:900},acceptDownloads:true});
      const errors=[];
      page.on('pageerror',e=>errors.push(e.message));
      await page.goto(base);
      await page.getByLabel('Project name').fill('Jellison measured film');
      await page.getByLabel('Starting geometry').selectOption('fit');
      await page.getByRole('combobox',{name:/^Optical table/i}).selectOption('jellison-room-temperature');
      await page.getByText(/21 wavelengths/).waitFor();
      await page.getByLabel('Pole frequencies').selectOption('continuous-variable-projection');
      await page.getByLabel('Absorption weighting').selectOption('absolute-and-relative');
      await page.getByRole('button',{name:'Evaluate held-out wavelengths'}).click();
      await page.getByRole('heading',{name:'Held-out limits missed'}).waitFor();
      await page.getByLabel('Execution target').selectOption('meep/cpu');
      await page.getByText(/Available locally/).waitFor();
      assert.equal(await page.getByRole('button',{name:'Prepare film project'}).isDisabled(),true);
      await page.getByText('Compare independent optical measurements',{exact:true}).click();
      const comparison=page.getByRole('region',{name:'Independent optical measurements'});
      await comparison.getByText(/Jellison.*and Crystalline silicon/).waitFor();
      assert.equal(Number(await comparison.getByLabel('First table k reporting step').inputValue()),.001);
      assert.equal(Number(await comparison.getByLabel('Second table k reporting step').inputValue()),.0000001);
      await comparison.getByRole('button',{name:'Compare measurements'}).click();
      await comparison.getByRole('table').first().waitFor();
      const ready=page.getByRole('button',{name:'Export fit Python and notebook'});
      const [archive]=await Promise.all([page.waitForEvent('download'),ready.click()]);
      assert.equal(archive.suggestedFilename(),'measured-material.zip');
      await archive.saveAs(destination+'-'+width+'.zip');
      assert.deepEqual(errors,[]);
      report.views.push({width,samples:21,held_out:7,fit_qualified:false,explicit_override_required:true,
        second_source:'Schinke, 295 K',download:archive.suggestedFilename()});
      await page.close();
    }
  } finally {await browser.close();}
  await fs.writeFile(destination+'.json',JSON.stringify(report,null,2)+'\n');
}
main().catch(error=>{console.error(error);process.exitCode=1});
