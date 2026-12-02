/** Exercise the installed local phase check against the CLI's CSV for the same measured input. */
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const { chromium } = require('playwright');

async function check() {
  const [origin, inputPath, cliCsv, evidence] = process.argv.slice(2);
  if (!origin || !inputPath || !cliCsv) throw new Error('Supply the loopback studio URL, comparison input and verified CLI CSV.');
  const input = await fs.readFile(inputPath);
  const expected = JSON.parse(input);
  const browser = await chromium.launch({headless:true, channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL || undefined});
  try {
    const page = await browser.newPage({viewport:{width:1440,height:1000},acceptDownloads:true});
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    await page.goto(origin);
    await page.getByRole('textbox').first().fill('Propagation qualification');
    await page.getByRole('button',{name:'Create project'}).click();
    await page.getByRole('button',{name:'Studies & results'}).click();
    const open = page.getByRole('button',{name:'Compare propagation',exact:true});
    await open.focus();
    await page.keyboard.press('Enter');
    const dialog = page.getByRole('dialog',{name:'Compare propagation'});
    await dialog.getByLabel('Case effective index').fill('2.015');
    await dialog.getByLabel('Reference effective index').fill('2.0');
    await dialog.getByLabel('Path length (µm)').fill('10');
    await dialog.getByRole('button',{name:'Compare indices'}).click();
    await dialog.getByText('0 passed · 0 failed · 1 inconclusive').waitFor();
    await dialog.getByRole('checkbox').check();
    await dialog.getByRole('button',{name:'Compare indices'}).click();
    await dialog.getByText('0 passed · 1 failed · 0 inconclusive').waitFor();
    assert.equal(Number(await dialog.locator('tbody td').nth(3).innerText()).toFixed(6), (2*Math.PI*10*.015/1.55).toFixed(6));

    const bad = structuredClone(expected);
    bad.comparisons[0].reference.wavelength_um += .01;
    await dialog.getByLabel('Propagation comparison file').setInputFiles({name:'mismatched.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(bad))});
    await dialog.getByRole('alert').waitFor();
    assert.equal(await dialog.locator('tbody tr').count(), 0);
    await dialog.getByLabel('Propagation comparison file').setInputFiles({name:'Measured straight guides.json',mimeType:'application/json',buffer:input});
    await dialog.getByRole('heading',{name:'Measured straight guides.json'}).waitFor();
    const report = await (await page.request.post(origin + '/api/analysis/propagation', {data:expected})).json();
    await dialog.getByText(report.counts.pass+' passed · '+report.counts.fail+' failed · '+report.counts.inconclusive+' inconclusive').waitFor();
    assert.equal(await dialog.locator('tbody tr').count(), Math.min(12,expected.comparisons.length));
    if (expected.comparisons.length > 12) {
      await dialog.getByRole('button',{name:'Next',exact:true}).click();
      await dialog.getByRole('button',{name:'Previous',exact:true}).click();
    }
    async function exported(button) {
      const [download]=await Promise.all([page.waitForEvent('download'),dialog.getByRole('button',{name:button}).click()]);
      return fs.readFile(await download.path());
    }
    assert.deepEqual(await exported('Export CSV'), await fs.readFile(cliCsv));
    assert.deepEqual(await exported('Save input JSON'), input);
    if (evidence) {
      await dialog.evaluate(el => { el.scrollTop = 0; });
      await dialog.screenshot({path:evidence});
    }
    for (const width of [1280,390]) {
      await page.setViewportSize({width,height:850});
      const fits = await dialog.evaluate(el=> el.getBoundingClientRect().right<=innerWidth && el.clientWidth+1>=el.scrollWidth);
      assert.ok(fits,'Dialog must fit the viewport; the data table scrolls independently.');
    }
    await page.keyboard.press('Escape');
    await dialog.waitFor({state:'detached'});
    await page.waitForFunction(el => document.activeElement===el, await open.elementHandle());
    assert.deepEqual(errors,[]);
    console.log(JSON.stringify({measured_pairs:expected.comparisons.length,counts:report.counts,manual:true,
      mismatch_rejected:true,exports_match:true,keyboard:true,widths:[1440,1280,390]}));
  } finally { await browser.close(); }
}
check().catch(e => { console.error(e); process.exitCode=1; });
