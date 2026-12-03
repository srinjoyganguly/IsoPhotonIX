/** Check the installed strip-area table against its saved measurements. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {chromium} = require('playwright');

async function main() {
  const [, , base, output] = process.argv;
  const browser = await chromium.launch({headless: true, channel: process.env.ISOPHOTONIX_BROWSER_CHANNEL || 'chrome'});
  const receipt = {schema: 'isophotonix-strip-area-browser-check', version: 1, views: []};
  try {
    for (const viewport of [{width: 1440,height: 900}, {width: 390,height: 844}]) {
      const page = await browser.newPage({viewport, acceptDownloads: true});
      const errors = [], submitted = [];
      page.on('pageerror', error => errors.push(error.message));
      page.on('request', req => {
        if (req.method() === 'POST' && /\/jobs(?:\?|$)/.test(req.url())) submitted.push(req.url());
      });
      await page.goto(new URL('?workspace=legacy', base).href);
      const region = page.getByRole('region', {name: 'Public mode benchmark evidence'});
      const component = region.locator('details[aria-label="Published component comparisons"]');
      await component.locator(':scope > summary').click();
      const evidence = component.locator('details[aria-label="Native strip mode-area evidence"]');
      await evidence.locator(':scope > summary').focus();
      await page.keyboard.press('Enter');
      const data = await (await page.request.get(new URL('/api/component-benchmarks',base).href)).json();
      const report = data.strip_area;
      assert.ok(report?.rows?.length === 6);
      const checks = [];
      for (const mode of [1,0]) {
        const select = evidence.getByRole('combobox',{name:'Strip polarization'});
        if (mode === 1) assert.equal(await select.inputValue(),'1');
        else await select.selectOption('0');
        const displayed = await evidence.locator('[data-strip-area]').allTextContents();
        assert.deepEqual(displayed.map(Number),report.rows.map(r=>Number(r.area_um2[mode].toPrecision(7))));
        const observation=evidence.getByRole('region',{name:'Interface observation of the strip'});
        await observation.waitFor();
        const rawObservation=report.observation_grid.default_samples;
        const values=await observation.locator('tbody tr').allTextContents();
        assert.deepEqual(values,rawObservation.map(row=>String(row.source)+String(Number(row.point_area_um2[mode].toPrecision(7)))+String(Number(row.conserved_area_um2[mode].toPrecision(7)))));
        const pol=mode===0?'quasi_TE':'quasi_TM';
        const face=report.interface_observation.modes[pol].observations[0];
        assert.ok((await observation.innerText()).includes(String(face.boundary_nodes)+' points'));
        assert.ok((await observation.innerText()).includes(String(Number(face.area_um2.equal_field.toPrecision(7)))));
        const status = await evidence.getByRole('status').innerText();
        assert.ok(status.startsWith(mode === 1 ? 'Open' : 'Passed'));
        const independent=report.conforming_fem[mode===0?'quasi_TE':'quasi_TM'];
        const areaPanel=evidence.getByRole('region',{name:'Independent conforming Maxwell solution'});
        const areaText=await areaPanel.innerText();
        assert.ok(areaText.includes(String(Number(independent.full_area_um2.toPrecision(7)))));
        assert.ok(areaText.includes(independent.printed_one_percent_pass?'Within the 1%':'Outside the 1%'));
        if(mode===1)assert.ok(areaText.includes('interface-resolved MPB'));
        checks.push({mode:report.order[mode], finest_area_um2:Number(displayed.at(-1)), displayed_gates:status,
          independent_area_um2:independent.full_area_um2,printed_one_percent_pass:independent.printed_one_percent_pass});
      }
      const link = component.getByRole('link',{name:'Download values, sources and refinement evidence'});
      const [download] = await Promise.all([page.waitForEvent('download'),link.click()]);
      const stream = await download.createReadStream(), chunks = [];
      for await (const chunk of stream) chunks.push(chunk);
      assert.deepEqual(JSON.parse(Buffer.concat(chunks).toString()).strip_area,report);
      const layout = await evidence.evaluate(el=>{
        const bounds=el.getBoundingClientRect();
        return {panel_width_px:Math.round(bounds.width), viewport_width_px:document.documentElement.clientWidth,
                document_width_px:document.documentElement.scrollWidth,
                controls_inside_panel:[...el.querySelectorAll('select,summary')].every(c=>c.getBoundingClientRect().right<=bounds.right+1)};
      });
      assert.ok(layout.controls_inside_panel);
      assert.deepEqual(submitted,[]);assert.deepEqual(errors,[]);
      receipt.views.push({viewport,checks,layout,download:download.suggestedFilename(),native_jobs_submitted:0,page_errors:0});
      receipt.measurement_hashes=report.hashes;
      await page.close();
    }
  } finally {await browser.close();}
  fs.writeFileSync(output,JSON.stringify(receipt,null,2)+'\n');
}
main().catch(error=>{console.error(error);process.exitCode=1;});
