/** Exercise the installed Studio and legacy editors against the real local circuit router. */
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const { chromium } = require('playwright');

async function check() {
  const [origin, evidence] = process.argv.slice(2);
  assert.ok(origin && ['127.0.0.1','localhost','[::1]'].includes(new URL(origin).hostname),'Supply the isolated local Studio URL.');
  const browser = await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL || undefined});
  try {
    const page = await browser.newPage({viewport:{width:1440,height:980},acceptDownloads:true});
    const errors = [], jobs = [];
    page.on('pageerror', error=>errors.push(error.message));
    page.on('request', req=>{
      if (req.method()==='POST' && /\/jobs$/.test(new URL(req.url()).pathname)) jobs.push(req.url());
    });
    page.setDefaultTimeout(30000);
    const button = name => page.getByRole('button',{name,exact:true});
    const region = page.getByRole('region',{name:'Bend-aware route'});
    const panel = page.locator('details.port-alignment');
    const rows = panel.locator('[data-connection-id]');
    const radiusInput = region.getByRole('spinbutton',{name:'Minimum bend radius (µm)'});
    async function openPanel() {
      if (!(await panel.evaluate(el=>el.open))) await panel.locator(':scope > summary').click();
    }
    async function downloadProject() {
      const [item] = await Promise.all([page.waitForEvent('download'),button('Save project file').click()]);
      return JSON.parse(await fs.readFile(await item.path(),'utf8'));
    }
    async function openProject(project) {
      await page.getByLabel('Open project file',{exact:true}).setInputFiles({
        name:'route-project.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(project))});
      await page.waitForFunction(name=>document.querySelector('.studio-project-name')?.value===name,project.name);
      await page.locator('.geometry-3d-host canvas').waitFor();
    }
    async function post(endpoint, data) {
      const response=await page.request.post(origin+endpoint,{data});
      assert.ok(response.ok(),await response.text());
      return response.json();
    }
    async function preview(ok) {
      const [response] = await Promise.all([
        page.waitForResponse(r=>r.request().method()==='POST' && new URL(r.url()).pathname==='/api/library/route'),
        region.getByRole('button',{name:'Preview route'}).click(),
      ]);
      assert.equal(response.status(),ok?200:422);
      const data=await response.json();
      if (ok) await region.getByRole('button',{name:'Insert waveguide'}).waitFor();
      else {
        await region.getByRole('alert').waitFor();
        assert.equal(await region.getByRole('alert').innerText(),data.detail);
        assert.equal(await region.getByRole('button',{name:'Insert waveguide'}).count(),0);
      }
      return data;
    }
    function originalComponentsUnchanged(before, after) {
      const ids = new Set(before.components.map(c=>c.id));
      assert.deepEqual(after.components.filter(c=>ids.has(c.id)),before.components);
      assert.deepEqual(after.objects.filter(s=>ids.has(s.component_id)),before.objects);
    }
    await page.goto(origin);
    await page.getByLabel('Project name',{exact:true}).fill('Editable offset waveguide route');
    await page.getByRole('combobox',{name:'Starting geometry'}).selectOption('route');
    await button('Create project').click();
    await page.locator('.geometry-3d-host canvas').waitFor();
    const original=await downloadProject();
    assert.equal(original.geometry.components.length,2);
    assert.equal(original.geometry.connections.length,1);
    await openPanel();
    await rows.getByText('Needs route',{exact:true}).waitFor();
    await button('Route waveguide').click();
    await radiusInput.fill('4');
    assert.match((await preview(false)).detail,/radius/i);
    assert.deepEqual(await downloadProject(),original);
    await radiusInput.fill('2');
    const candidate=await preview(true);
    assert.equal(candidate.metrics.family,'s_bend');
    assert.equal(candidate.metrics.signed_offset_um,2);
    assert.equal(candidate.metrics.forward_span_um,6);
    const expectedRadius=2*6**2/(Math.PI**2*2);
    assert.ok(Math.abs(candidate.metrics.min_radius_um-expectedRadius)<1e-11);
    // Midpoint integration uses a different quadrature from the local router.
    let length=0;
    for (let i=0;i<4096;i++) {
      const t=(i+.5)/4096;
      length+=Math.hypot(6,Math.PI*Math.sin(Math.PI*t))/4096;
    }
    assert.ok(Math.abs(candidate.metrics.length_um-length)<1e-9);
    const measure=region.getByLabel('Proposed route dimensions');
    for (const v of [length, expectedRadius]) await measure.getByText(Number(v.toPrecision(6))+' µm',{exact:true}).waitFor();
    const routeSolid=candidate.geometry.objects.find(s=>s.component_id===candidate.component.id);
    assert.equal(routeSolid.kind,'polygon');
    assert.ok(routeSolid.vertices.length>20);
    assert.equal(await region.locator('[data-route-solid="candidate"] path').getAttribute('d'),routeSolid.vertices.map((p,i)=>(i?'L':'M')+' '+p.x+' '+p.y).join(' ')+' Z');
    assert.deepEqual(await downloadProject(),original);
    await radiusInput.fill('3');
    assert.equal(await region.getByRole('button',{name:'Insert waveguide'}).count(),0);
    await radiusInput.fill('2');
    await region.getByRole('button',{name:'Insert waveguide'}).waitFor();
    for (const width of [390,1440]) {
      await page.setViewportSize({width,height:980});
      assert.ok(await region.evaluate(el=>el.getBoundingClientRect().left>=0 && el.getBoundingClientRect().right<=innerWidth+.5 && el.scrollWidth<=el.clientWidth+1),'Route controls should fit the viewport at '+width);
    }
    if (evidence) await region.screenshot({path:evidence,animations:'disabled'});
    await region.getByRole('button',{name:'Insert waveguide'}).click();
    await rows.getByText('Aligned',{exact:true}).nth(1).waitFor();
    const routed=await downloadProject();
    assert.deepEqual(routed.geometry,candidate.geometry);
    assert.equal(routed.geometry.connections.length,2);
    originalComponentsUnchanged(original.geometry,routed.geometry);
    const statuses=await post('/api/library/connections',{geometry:routed.geometry});
    assert.ok(statuses.connections.every(s=>s.state==='aligned' && s.distance_um<1e-8 && s.angle_error_deg<1e-7));
    await button('Undo').click();
    await rows.getByText('Needs route',{exact:true}).waitFor();
    assert.deepEqual(await downloadProject(),original);
    await button('Redo').click();
    await rows.getByText('Aligned',{exact:true}).nth(1).waitFor();
    await page.getByLabel('Select component',{exact:true}).selectOption(candidate.component.id);
    await button('Delete component').click();
    const removed=await downloadProject();
    originalComponentsUnchanged(original.geometry,removed.geometry);
    assert.equal(removed.geometry.components.length,2);
    assert.equal(removed.geometry.connections.length,0);
    await button('Undo').click();
    assert.deepEqual(await downloadProject(),routed);
    await button('‹ Projects').click();
    await openProject(routed);
    assert.deepEqual(await downloadProject(),routed);
    await openPanel();
    await rows.getByText('Aligned',{exact:true}).nth(1).waitFor();

    const obstruction=await post('/api/library/place',{geometry:original.geometry,component_id:'strip',
      parameters:{length_um:1.5,width_um:.75,height_um:.22},placement:{x:0,y:1,rotation_deg:90}});
    const blocked=await post('/api/projects/new',{name:'Waveguide with an intervening obstacle',geometry:obstruction.geometry});
    await openProject(blocked); await openPanel();
    await button('Route waveguide').click();
    const rejection=await preview(false);
    assert.match(rejection.detail,/obstacle/i);
    assert.ok(rejection.detail.includes(obstruction.component.object_ids[0]));
    assert.deepEqual(await downloadProject(),blocked);

    const legacy=new URL(origin); legacy.searchParams.set('workspace','legacy');
    await page.goto(legacy.href);
    await page.getByLabel('Import geometry file',{exact:true}).setInputFiles({
      name:'pending-routing-geometry.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(original.geometry))});
    await openPanel(); await rows.getByText('Needs route',{exact:true}).waitFor();
    await button('Route waveguide').click();
    const legacyRoute=await preview(true);
    assert.deepEqual(legacyRoute.metrics,candidate.metrics);
    await region.getByRole('button',{name:'Insert waveguide'}).click();
    await rows.getByText('Aligned',{exact:true}).nth(1).waitFor();
    const [download]=await Promise.all([page.waitForEvent('download'),button('Export geometry').click()]);
    assert.deepEqual(JSON.parse(await fs.readFile(await download.path(),'utf8')),legacyRoute.geometry);
    assert.deepEqual(errors,[]); assert.deepEqual(jobs,[]);
    console.log(JSON.stringify({passed:true,desktop_mobile_px:[1440,390],actual_vertices:routeSolid.vertices.length,
      radius_um:expectedRadius,length_um:length,unchanged_terminals:2,aligned_joints:2,
      rejected_tight_radius_and_obstacle:true,undo_redo_delete_reopen:true,legacy:true,submitted_solver_jobs:jobs.length}));
  } finally { await browser.close(); }
}
check().catch(e=>{console.error(e);process.exitCode=1;});
