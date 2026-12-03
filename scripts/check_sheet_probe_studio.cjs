/** Exercise coordinate editing, physical execution, actual signed charts and both local exports. */
const fs = require('node:fs/promises');
const crypto = require('node:crypto');
const assert = require('node:assert/strict');
const {chromium} = require('playwright');

async function main() {
  const [origin, fixture, output, platform='cpu', drive='default'] = process.argv.slice(2);
  assert(['cpu','gpu'].includes(platform));
  assert(['localhost','127.0.0.1'].includes(new URL(origin).hostname));
  const guided = drive === "guided-reverse";
  const custom = drive === "signed-reverse" || guided;
  assert(custom || drive === "default");
  const points = custom?[[-1,.09,-.06],[1,.09,-.06]]:[[-.317, .089, -.043], [.693, -.107, .073]];
  const browser = await chromium.launch({headless:true, channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL || undefined});
  try {
    const page = await browser.newPage({viewport:{width:1440,height:1000},acceptDownloads:true});
    const errors = [], external = [];
    page.on('pageerror', e => errors.push(e.message));
    page.on('request', r => {if (/^https?:/.test(r.url()) && new URL(r.url()).origin !== origin) external.push(r.url());});
    const button = name => page.getByRole('button',{name,exact:true});
    await page.goto(origin);
    await page.getByLabel('Open project file',{exact:true}).setInputFiles({
      name:'finite-guide.json',mimeType:'application/json',buffer:await fs.readFile(fixture),
    });
    await button('Studies & results').click();
    await button('Edit study').click();
    await page.getByRole('combobox',{name:/^Execution target/}).selectOption('fdtdx/'+platform);
    if(custom){
      await page.getByRole('checkbox',{name:'Edit sheet source'}).check();
      await page.getByLabel('Sheet X (µm)',{exact:true}).fill('0');
      await page.getByRole('combobox',{name:/^Sheet polarization/}).selectOption(guided?'Ey':'Ez');
      await page.getByLabel('Signed sheet amplitude',{exact:true}).fill('-0.5');
      await page.getByRole('combobox',{name:/^Plane direction/}).selectOption('-');
    }
    if(guided){
      await page.getByLabel('Duration (fs)',{exact:true}).fill('100');
      const coordinates=[-1,-.5,.5,1];
      for(const [i,x] of coordinates.entries()){
        await button('Add modal receiver').click();
        await page.getByLabel('Modal receiver '+(i+1)+' X (µm)',{exact:true}).fill(String(x));
      }
    }
    await button('Add field probe').click();
    await page.getByLabel('Probe 1 X (µm)',{exact:true}).fill('10');
    await page.getByRole('alert').filter({hasText:/probe.*nonabsorbing/i}).waitFor();
    assert(await button('Apply settings').isDisabled());
    await button('Remove field probe 1').click();
    for (const [i,point] of points.entries()) {
      await button('Add field probe').click();
      for (const [j,axis] of ['X','Y','Z'].entries()) {
        await page.getByLabel('Probe '+(i+1)+' '+axis+' (µm)',{exact:true}).fill(String(point[j]));
      }
    }
    await button('Apply settings').click();
    const download = page.waitForEvent('download');
    await button('Save project file').click();
    const saved = JSON.parse(await fs.readFile(await (await download).path()));
    const settings = saved.studies[0].settings;
    assert.equal(settings.solver,'fdtdx');
    assert.equal(settings.device,platform);
    assert.deepEqual(settings.sheet_probes_um.map(p=>[p.x_um,p.y_um,p.z_um]),points);
    if(custom)assert.deepEqual(settings.sheet_source,{x_um:0,component:guided?'Ey':'Ez',amplitude:-.5,direction:'-'});
    if(guided)assert.deepEqual(settings.sheet_modal_x_um,[-1,-.5,.5,1]);
    const worker = page.waitForResponse(r=>r.request().method()==='POST' && r.url().endsWith('/jobs') && r.ok());
    await button('Run native waveguide study').click();
    const id = (await (await worker).json()).id;
    const heading = page.getByRole('heading',{name:'Measured point fields',exact:true});
    await heading.waitFor({timeout:420000});
    const section = page.locator('section').filter({has:heading}).last();
    assert.equal(await section.locator(':scope > details > table > tbody > tr').count(),12);
    const hashes = [];
    for (const [i,point] of points.entries()) {
      const card = section.locator(':scope > details').nth(i);
      assert((await card.locator(':scope > summary').textContent()).includes(point.join(', ')));
      await card.getByRole('combobox',{name:'Trace component'}).selectOption('5');
      assert.equal(await card.getByRole('img',{name:'Measured Hz signed time envelope'}).count(),1);
      assert((await card.textContent()).includes('comparison passed'));
      if(custom){
        const flow=card.locator(':scope > details').filter({hasText:'Local spectral energy flow'});
        await flow.locator('summary').click();
        assert.equal(await flow.locator('tbody tr').count(),3);
        const sx=Number(await flow.locator('tbody tr').first().locator('td').nth(1).innerText());
        if(i===0)assert(sx<0);
      }
      hashes.push(crypto.createHash('sha256').update(await card.locator(':scope > table > tbody').innerText()).digest('hex'));
    }
    if(guided){
      const modes=page.locator('section').filter({has:page.getByRole('heading',{name:'Directional modal powers',exact:true})}).last();
      assert.equal(await modes.locator('tbody tr').count(),8);
      const left=modes.locator(':scope > details').first().locator('tbody tr');
      const upper=Number(await left.first().locator('td').last().innerText());
      const lower=Number(await left.last().locator('td').last().innerText());
      assert(lower>9*upper);
    }
    const exports = {};
    for (const [name,endpoint] of [['results','export'],['python_and_notebook','reproduce']]) {
      const response = await page.request.get(origin+'/api/jobs/'+id+'/'+endpoint);
      assert.equal(response.status(),200);
      const body = await response.body();
      assert.equal(body.subarray(0,2).toString(),'PK');
      exports[name]={bytes:body.length,sha256:crypto.createHash('sha256').update(body).digest('hex')};
    }
    assert.equal(errors.length,0);
    assert.equal(external.length,0);
    await fs.writeFile(output,JSON.stringify({procedure:'scripts/check_sheet_probe_studio.cjs',requested_target:'fdtdx/'+platform,
      private_job_id:id,coordinates_um:points,validation_prevented_invalid_submission:true,
      project_round_trip:true,sheet_source:settings.sheet_source,modal_rows:guided?8:undefined,flow_rows:custom?6:undefined,field_rows:12,displayed_row_sha256:hashes,exports,page_errors:errors,external_requests:external},null,2)+'\n');
  } finally {
    await browser.close();
  }
}
main().catch(e=>{console.error(e);process.exitCode=1;});
