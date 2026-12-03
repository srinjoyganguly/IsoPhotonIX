/** Send a real doubly periodic cell through Studio and inspect both transverse responses. */
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const {chromium} = require('playwright');

async function main() {
  const [origin, output] = process.argv.slice(2);
  assert.equal(new URL(origin).hostname, '127.0.0.1');
  const browser = await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL || undefined});
  try {
    const page = await browser.newPage({acceptDownloads:true});
    const errors = [];
    page.on('pageerror', err => errors.push(err.message));
    const button = name => page.getByRole('button', {name, exact:true});
    await page.goto(origin);
    await page.getByLabel('Project name', {exact:true}).fill('Vector polarization acceptance');
    await page.getByRole('combobox', {name:'Starting geometry',exact:true}).selectOption('vectorCell');
    await button('Create project').click();
    await page.locator('.geometry-3d-host canvas').waitFor();
    await button('Studies & results').click();
    await page.getByLabel('Cells per µm', {exact:true}).fill('16');
    await page.getByRole('combobox', {name:'Execution target',exact:true}).selectOption('cpu');
    await button('Add study').click({timeout:90000});
    const run = button('Run periodic polarization');
    let job;
    for (let attempt = 0; attempt < 100; attempt++) {
      const [response] = await Promise.all([page.waitForResponse(r => r.request().method() === 'POST' &&
          new URL(r.url()).pathname.endsWith('/jobs')), run.click({timeout:90000})]);
      if (response.ok()) {job = (await response.json()).id; break;}
      const message = await response.text();
      if (response.status() !== 409 || !/running|busy|active|already|capacity/i.test(message)) throw Error(message);
      await new Promise(resolve => setTimeout(resolve, 5000));
    }
    assert(job, 'The queue did not admit the real simulation.');
    const state = page.getByText(/^Run status · (completed|failed|interrupted|cancelled)$/);
    await state.waitFor({timeout:600000});
    assert.equal(await state.innerText(), 'Run status · completed');
    const region = page.getByLabel('Vector polarization measurement');
    await region.getByRole('combobox', {name:'Incident polarization',exact:true}).selectOption('y');
    await region.getByRole('combobox', {name:'Field component',exact:true}).selectOption('x');
    await region.getByRole('img', {name:'Magnitude of transmitted Ex under y incidence'}).waitFor();
    const [download] = await Promise.all([page.waitForEvent('download'),
      region.getByRole('link', {name:'Download measured field and coefficients'}).click()]);
    const data = JSON.parse(await fs.readFile(await download.path()));
    assert.equal(data.source, 'y'); assert.equal(data.component, 'x');
    assert.equal(data.magnitude.length, data.y_um.length);
    assert.equal(data.magnitude[0].length, data.x_um.length);
    assert(Math.max(...data.magnitude.flat()) > 0);
    assert(data.phase_rad.flat().every(Number.isFinite));
    assert.equal(data.measurement.t.length, 2);
    assert.equal(data.measurement.t[0].length, 2);
    assert(data.measurement.zero_order_power_sum.every(v => Math.abs(1-v) < .05));
    assert.deepEqual(errors, []);
    await fs.writeFile(output, JSON.stringify({job, field:[data.x_um.length,data.y_um.length],
      peak_received:Math.max(...data.magnitude.flat()), sums:data.measurement.zero_order_power_sum,
      source:data.source, component:data.component, errors}, null, 2)+'\n');
  } finally {await browser.close();}
}
main().catch(error => {console.error(error); process.exitCode=1;});
