/** Inspect the authored Pages HTML at ordinary and narrow sizes without starting an application or reaching the network. */
const fs = require('node:fs/promises');
const path = require('node:path');
const assert = require('node:assert/strict');
const {chromium} = require('playwright');

async function main() {
  const [docRoot, receipt] = process.argv.slice(2);
  const source = await fs.readFile(path.join(docRoot, 'index.html'));
  const htmlUrl = 'http://127.0.0.1:18997/IsoPhotonIX/';
  const browser = await chromium.launch({headless:true, channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL || undefined});
  const result = {procedure:'scripts/check_local_guide_page.cjs', source:'docs/index.html', screens:[]};
  try {
    for (const width of [1440,320]) {
      const page = await browser.newPage({viewport:{width,height:800}});
      const unexpected=[];
      await page.route('**/*', async route => {
        const url = new URL(route.request().url());
        if (url.origin !== new URL(htmlUrl).origin) {
          unexpected.push(url.origin);
          return route.abort();
        }
        if (url.pathname === '/IsoPhotonIX/') return route.fulfill({status:200,contentType:'text/html',body:source});
        const file = url.pathname.slice('/IsoPhotonIX/'.length);
        if (['application.webp','journey-blender.webp'].includes(file))
          return route.fulfill({status:200,contentType:'image/webp',body:await fs.readFile(path.join(docRoot,file))});
        return route.fulfill({status:204});
      });
      await page.goto(htmlUrl+'#blender-journey');
      const heading = page.locator(':target');
      assert.equal(await heading.innerText(),'The journey, in 24 seconds');
      const clip = page.getByRole('region',{name:'Engineering guides'});
      assert.equal(await clip.getByRole('link',{name:'Choose a measurement'}).getAttribute('href'),
        'https://github.com/srinjoyganguly/IsoPhotonIX/blob/main/docs/PROJECT_FILE.md#choose-a-physical-measurement');
      await page.goto(htmlUrl+'#guides');
      assert.equal(await page.locator(':target').getAttribute('id'),'guides');
      const view = await page.evaluate(() => ({width:innerWidth,total:document.documentElement.scrollWidth,
        top:document.querySelector(':target').getBoundingClientRect().top,viewportHeight:innerHeight}));
      assert(view.total<=view.width+1 && view.top<view.viewportHeight);
      assert.deepEqual(unexpected,[]);
      result.screens.push({width,actual_target_ids:['blender-journey','guides'],choose_measurement_link:true,
        document_width:view.total,external_requests:0});
      await page.close();
    }
  } finally {await browser.close();}
  await fs.writeFile(receipt, JSON.stringify(result,null,2)+'\n');
}
main().catch(e => {console.error(e);process.exitCode=1;});
