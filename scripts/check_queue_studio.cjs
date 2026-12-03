/** Check the explicit, cancellable queue in an isolated service with its worker lease held by the test harness. */
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const { chromium } = require('playwright');

async function main() {
  const [origin, projectPath] = process.argv.slice(2);
  assert.equal(new URL(origin).hostname, '127.0.0.1');
  const project = JSON.parse(await fs.readFile(projectPath, 'utf8'));
  const browser = await chromium.launch({headless: true, channel: process.env.ISOPHOTONIX_BROWSER_CHANNEL || undefined});
  const ids = [];
  const page = await browser.newPage({viewport:{width:1280,height:880}});
  try {
    await page.goto(origin);
    await page.getByLabel('Open project file',{exact:true}).setInputFiles({
      name:'queue-project.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(project))
    });
    await page.getByRole('button',{name:'Studies & results',exact:true}).click();
    await page.getByText('Schedule a study',{exact:true}).click();
    const priority = page.getByRole('combobox',{name:'Queue priority'});
    await priority.selectOption('low');
    async function enqueue() {
      const [response] = await Promise.all([page.waitForResponse(r=>r.url().includes('/queue?') && r.request().method()==='POST'),
        page.getByRole('button',{name:'Add to local queue'}).click()]);
      assert.equal(response.status(),202,await response.text());
      const job=await response.json();
      ids.push(job.id);
      assert.equal(job.status,'queued');
      return job;
    }
    const first=await enqueue();
    assert.equal(first.queue.priority,'low');
    await priority.selectOption('high');
    await page.getByRole('combobox',{name:'Run after'}).selectOption(first.id);
    const second=await enqueue();
    assert.deepEqual(second.queue.after,[first.id]);
    const chosen=page.getByRole('combobox',{name:'Saved runs'});
    await chosen.selectOption(first.id);
    await page.getByRole('button',{name:'Cancel run',exact:true}).click();
    await page.getByText('Run status · cancelled',{exact:true}).waitFor();
    await chosen.selectOption(second.id);
    await page.getByText('Run status · failed',{exact:true}).waitFor();
    await page.getByRole('alert').filter({hasText:'prerequisite'}).waitFor();
    assert.deepEqual((await (await page.request.get(origin+'/api/queue')).json()).jobs,[]);
    const result={queued:ids.length, priorities:['low','high'],cancelled:first.id,prerequisite_failed:second.id};
    console.log(JSON.stringify(result));
  } finally {
    for (const id of ids) {
      const response=await page.request.get(origin+'/api/jobs/'+id);
      if (response.ok() && ['running','queued'].includes((await response.json()).status)) {
        await page.request.post(origin+'/api/jobs/'+id+'/cancel');
      }
    }
    await browser.close();
  }
}
main().catch(error=>{console.error(error);process.exitCode=1;});
