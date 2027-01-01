/* Inspect the extracted film report with network access blocked. */
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const path = require("node:path");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright");

async function inspect(input, folder) {
  await fs.mkdir(folder);
  const browser = await chromium.launch({headless:true, args:["--disable-gpu"]});
  const result = {version:browser.version(), checks:[]};
  try {
    const url = pathToFileURL(path.resolve(input)).href;
    for (const width of [320,390,960,1440]) {
      const page = await browser.newPage({viewport:{width,height:900}, javaScriptEnabled:false});
      const errors = [];
      page.on("pageerror",e => errors.push(e.message));
      page.on("request",req => { if (req.url()!==url) errors.push(req.url()); });
      await page.route("**/*",route => route.request().url()===url ? route.continue() : route.abort());
      await page.goto(url);
      assert.match(await page.title(),/IsoPhotonIX/);
      const dims = await page.evaluate(() => ({
        width:document.documentElement.scrollWidth,height:document.documentElement.scrollHeight,
        tables:document.querySelectorAll("table").length,
        clipped:[...document.querySelectorAll(".scroll")].some(q=>q.scrollWidth>q.clientWidth),
        lines:document.querySelectorAll("polyline").length,
      }));
      assert.equal(dims.width,width);
      assert.equal(dims.tables,3);
      assert(!dims.clipped);
      assert.equal(dims.lines,4);
      assert.match(await page.locator("main").innerText(),/Optical constants · Passed/);
      assert.match(await page.locator("main").innerText(),/Thermal changes · Failed/);
      for (const key of ["t","r","a","low"]) {
        const line=page.locator(".plot ."+key);
        assert(await line.isVisible());
        await page.locator("#"+key).focus();
        await page.keyboard.press("Space");
        assert(!(await line.isVisible()));
        await page.keyboard.press("Space");
        assert(await line.isVisible());
      }
      await page.locator("details").last().locator("summary").click();
      assert(await page.locator("details").last().locator("p").first().isVisible());
      const decisions=page.locator("details").first();
      await decisions.locator("summary").click();
      assert.equal(await decisions.locator("tbody tr").count(),20);
      assert(await decisions.locator(".scroll").evaluate(q=>q.scrollWidth<=q.clientWidth));
      await decisions.locator("summary").click();
      assert.deepEqual(errors,[]);
      await page.screenshot({path:path.join(folder,width+".png"),fullPage:true});
      result.checks.push(dims);
      await page.close();
    }
    console.log(JSON.stringify(result));
  } finally {
    await browser.close();
  }
}
inspect(...process.argv.slice(2)).catch(err => { console.error(err); process.exitCode=1; });
