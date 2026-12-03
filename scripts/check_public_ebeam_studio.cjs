/** Exercise the complete original EBeam deck through the local Studio. */
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const { chromium } = require('playwright');

async function main() {
  const [origin, project, oasis, output] = process.argv.slice(2);
  assert.ok(['127.0.0.1', 'localhost'].includes(new URL(origin).hostname));
  const browser = await chromium.launch({headless: true, channel: process.env.ISOPHOTONIX_BROWSER_CHANNEL || undefined});
  try {
    const page = await browser.newPage({viewport: {width: 1440, height: 920}, acceptDownloads: true});
    page.setDefaultTimeout(90000);
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    const button = name => page.getByRole('button', {name,exact:true});
    async function download(name) {
      const [item] = await Promise.all([page.waitForEvent('download'), button(name).click()]);
      return fs.readFile(await item.path());
    }
    await page.goto(origin);
    await page.getByLabel('Open project file', {exact: true}).setInputFiles(project);
    await page.locator('.geometry-3d-host canvas').waitFor();
    await page.getByText('Process layers & GDS', {exact: true}).click();
    await page.getByText('Design-rule checks', {exact: true}).click();
    const panel = page.getByRole('region', {name: 'Public SiEPIC EBeam rules', exact: true});
    const outputPanel = panel.getByRole('region', {name: 'EBeam results'});
    async function check(top, expected) {
      const [r] = await Promise.all([page.waitForResponse(v => new URL(v.url()).pathname === '/api/gds/ebeam-drc'), button('Check public EBeam rules').click()]);
      assert.ok(r.ok(), await r.text());
      const received = await r.json();
      await outputPanel.getByRole('heading', {name: top+' · '+expected+' markers'}).waitFor();
      assert.equal(received.top_cell, top);
      assert.equal(received.total_markers, expected);
      assert.equal(Object.keys(received.categories).length, 13);
      const rows = await outputPanel.locator('tbody tr').allTextContents();
      assert.deepEqual(rows, Object.entries(received.categories).map(([k,v]) => k+v));
      assert.deepEqual(JSON.parse(await download('Export EBeam report')), received);
      return received;
    }
    const a = await check('GOOD', 0);
    await panel.getByLabel('Mask input').selectOption('DEFECTS');
    await outputPanel.waitFor({state:'hidden'});
    const b = await check('DEFECTS', 13);
    for(const marker of b.markers) {
      await panel.getByLabel('Inspect marker category').selectOption(marker.category);
      await panel.getByText(marker.cell+' · '+marker.geometry.join(' · '), {exact:true}).waitFor();
    }
    const gdsBundle = await download('Export EBeam Python + notebook');
    await fs.writeFile(output+'-gds.zip', gdsBundle);
    await panel.getByLabel('Mask input').selectOption('upload');
    await panel.getByLabel('Native mask file').setInputFiles(oasis);
    await panel.getByLabel('Top cell',{exact:true}).fill('ABSENT');
    await button('Check public EBeam rules').click();
    await panel.getByRole('alert').waitFor();
    await panel.getByLabel('Top cell',{exact:true}).fill('DEFECTS');
    const c = await check('DEFECTS',13);
    assert.equal(c.format,'oas');
    assert.deepEqual(c.markers,b.markers);
    await fs.writeFile(output+'-oas.zip',await download('Export EBeam Python + notebook'));
    await page.setViewportSize({width:390,height:850});
    await outputPanel.scrollIntoViewIfNeeded();
    const bounds=await outputPanel.evaluate(e=>{const r=e.getBoundingClientRect();return [r.left,r.right,innerWidth];});
    assert.ok(bounds[0]>=-1 && bounds[1]<=bounds[2]+1, JSON.stringify(bounds));
    assert.deepEqual(errors,[]);
    await fs.writeFile(output+'.json',JSON.stringify({runtime:b.version,categories:b.categories,passing:a.categories,coordinates_match_across_streams:true,missing_top_rejected:true,desktop_width:1440,phone_width:390,gds_sha256:b.mask_sha256,oasis_sha256:c.mask_sha256,original_deck_sha256:b.deck_sha256},null,2)+'\n');
    console.log(b.version, 'public deck, desktop, phone and both exports passed');
  } finally { await browser.close(); }
}
main().catch(e=>{console.error(e);process.exitCode=1;});
