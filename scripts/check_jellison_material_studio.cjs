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
      const evidence = page.getByRole('region',{name:'Scope of material evidence'});
      await evidence.getByText(/misses at least one external uncertainty check/).waitFor();
      const summaries = await evidence.locator('summary').allInnerTexts();
      assert.equal(summaries.length,3);
      assert.ok(summaries.some(s=>s.includes('835 nm extension · 0/1 central · 0/1 at both endpoints')));
      assert.ok(summaries.some(s=>s.includes('4/11 central · 1/11 at both endpoints')));
      assert.ok(summaries.some(s=>s.includes('4/9 central · 0/9 at both endpoints')));
      for (const row of await evidence.locator('summary').all()) {
        await row.click();
        const rows=await row.locator('..').locator('tbody tr').count();
        assert.equal(rows,Number((await row.innerText()).match(/\/(\d+) central/)[1]));
        await row.click();
      }
      await page.getByLabel('Execution target').selectOption('meep/cpu');
      await page.getByText(/Available locally/).waitFor();
      assert.equal(await page.getByRole('button',{name:'Prepare film project'}).isDisabled(),true);
      const allow=page.getByLabel('Use this failed fit for an exploratory film');
      await allow.check();
      const low=page.getByLabel('Minimum wavelength (µm)',{exact:true});
      const old=await low.inputValue();
      await low.fill('0.51');
      await page.getByText(/This fit cannot be extrapolated/).waitFor();
      assert.equal(await page.getByRole('button',{name:'Prepare film project'}).isDisabled(),true);
      await low.fill(old);
      assert.equal(await page.getByRole('button',{name:'Prepare film project'}).isEnabled(),true);
      await allow.uncheck();
      await page.getByText('Compare independent optical measurements',{exact:true}).click();
      const comparison=page.getByRole('region',{name:'Independent optical measurements'});
      await comparison.getByText(/Jellison.*and Crystalline silicon/).waitFor();
      assert.equal(Number(await comparison.getByLabel('First table k reporting step').inputValue()),.001);
      assert.equal(Number(await comparison.getByLabel('Second table k reporting step').inputValue()),.0000001);
      await comparison.getByRole('button',{name:'Compare measurements'}).click();
      await comparison.getByRole('table').first().waitFor();
      await comparison.getByRole('region',{name:'Predicted film power'}).waitFor();
      await page.getByRole('dialog',{name:'Optical measurement comparison'}).getByRole('button',{name:'Close'}).click();
      const ready=page.getByRole('button',{name:'Export fit Python and notebook'});
      const [archive]=await Promise.all([page.waitForEvent('download'),ready.click()]);
      assert.equal(archive.suggestedFilename(),'measured-material.zip');
      await archive.saveAs(destination+'-'+width+'.zip');
      assert.deepEqual(errors,[]);
      report.views.push({width,samples:21,held_out:7,fit_qualified:false,explicit_override_required:true,
        external:summaries,extrapolation_rejected:true,
        second_source:'Schinke, 295 K',download:archive.suggestedFilename()});
      await page.close();
    }
  } finally {await browser.close();}
  await fs.writeFile(destination+'.json',JSON.stringify(report,null,2)+'\n');
}
main().catch(error=>{console.error(error);process.exitCode=1});
