/** Verify the normal browser entry point of an installed local wheel. */
const assert = require('node:assert/strict');
const { chromium } = require('playwright');

async function run() {
  const origin = process.argv[2];
  if (!origin) throw new Error('Supply the running local application URL.');
  const browser = await chromium.launch({headless: true, channel: process.env.ISOPHOTONIX_BROWSER_CHANNEL || undefined});
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    page.on('response', response => {
      if (response.url().startsWith(origin + '/assets/') && response.status() >= 400) errors.push(response.url());
    });
    const health = await page.request.get(origin + '/api/health', {maxRetries: 10});
    assert.equal(health.status(), 200);
    await page.goto(origin);
    await page.getByRole('heading', {name:'Recent projects'}).waitFor();
    await page.getByRole('textbox').first().fill('Installed studio smoke');
    await page.getByRole('button', {name:'Create project'}).click();
    await page.getByRole('button', {name:'Save project file', exact:true}).waitFor();
    await page.getByText('Saved in this browser', {exact:true}).waitFor();
    await page.getByRole('button', {name:'Studies & results'}).click();
    await page.getByRole('button', {name:'Studies & results'}).waitFor();
    await page.reload();
    await page.getByRole('button', {name:/Installed studio smoke/}).first().waitFor();
    assert.deepEqual(errors, []);
    console.log('Installed project, lazy workspace, studies and browser persistence passed.');
    const templates = await browser.newPage();
    templates.on('pageerror', error=>errors.push(error.message));
    await require('../frontend/browser-project-templates.cjs')(templates, origin);
    const geometry = await browser.newPage({viewport:{width:1440,height:900},acceptDownloads:true});
    geometry.on('pageerror', error=>errors.push(error.message));
    await require('../frontend/browser-geometry-section.cjs')(geometry,origin);
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}

run().catch(error => { console.error(error); process.exitCode = 1; });
