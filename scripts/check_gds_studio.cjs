/** Verify actual GDSII and editable project round trips against the installed offline editors. */
const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const {createHash}=require('node:crypto');
const {chromium}=require('playwright');

async function main() {
  const [origin,screenshot]=process.argv.slice(2);
  const oasis=process.env.ISOPHOTONIX_CHECK_OASIS==='1';
  const format=oasis?'OASIS':'GDS', key=oasis?'oasis':'gds', ext=oasis?'oas':'gds';
  const action=name=>oasis?name+'-oasis':name;
  assert.ok(origin && ['localhost','127.0.0.1','[::1]'].includes(new URL(origin).hostname),'Supply an isolated local Studio URL.');
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
  try {
    const page=await browser.newPage({viewport:{width:1440,height:1000},acceptDownloads:true});
    const errors=[],jobs=[];
    page.on('pageerror',error=>errors.push(error.message));
    page.on('request',r=>{if(r.method()==='POST' && /\/jobs$/.test(new URL(r.url()).pathname))jobs.push(r.url());});
    page.setDefaultTimeout(30000);
    const button=name=>page.getByRole('button',{name,exact:true});
    const label=name=>page.getByLabel(name,{exact:true});
    const panel=page.locator('details.mask-exchange');
    const maskButton=name=>panel.getByRole('button',{name,exact:true});
    async function showPanel() {if(!(await panel.evaluate(el=>el.open)))await panel.locator(':scope > summary').click();}
    async function download(control) {
      const [value]=await Promise.all([page.waitForEvent('download'),control.click()]);
      return fs.readFile(await value.path());
    }
    const project=async()=>JSON.parse(await download(button('Save project file')));
    const jsonFile=(name,value)=>({name,mimeType:'application/json',buffer:Buffer.from(JSON.stringify(value))});
    async function exchange(action,control,expected=200) {
      const [r]=await Promise.all([page.waitForResponse(r=>r.request().method()==='POST' && new URL(r.url()).pathname==='/api/gds/'+action),control.click()]);
      const body=await r.json();assert.equal(r.status(),expected,JSON.stringify(body).slice(0,260));return body;
    }
    async function preview() {
      const result=await exchange(action('import'),maskButton('Preview '+format+' import'));
      await panel.getByRole('img',{name:'Projected XY contours of the imported geometry'}).waitFor();
      assert.equal(result.report.top_cell,result.hierarchy.top_cell);
      assert.ok(result.report.geometry_xor_area_um2 && Object.values(result.report.geometry_xor_area_um2).every(n=>n===0));
      return result;
    }
    await page.goto(origin);
    await label('Project name').fill('Routed process layer round trip');
    await page.getByRole('combobox',{name:'Starting geometry'}).selectOption('route');
    await button('Create project').click();
    await page.locator('.geometry-3d-host canvas').waitFor();
    await button('Route waveguide').click();await button('Preview route').click();await button('Insert waveguide').click();
    const before=await project();assert.equal(before.geometry.connections.length,2);
    await showPanel();
    const suggestion=await exchange('stack',maskButton('Suggest layers from geometry'));
    assert.equal(suggestion.layers.length,1);assert.ok(await maskButton('Prepare GDS export').isDisabled());
    await label('Layer number 1').fill('42');await label('Datatype 1').fill('7');await label('Layer name 1').fill('Access waveguide mask');
    await maskButton('Add layer').click();await label('Remove layer 2').click();
    await maskButton('Apply layer map').click();
    await maskButton('Download layer map').waitFor();
    const map=JSON.parse(await download(maskButton('Download layer map')));
    assert.equal(map.layers[0].layer,42);assert.equal(map.layers[0].datatype,7);
    const mapped=await project();assert.equal(mapped.schema_version,2);assert.deepEqual(mapped.process,map);assert.deepEqual(mapped.geometry,before.geometry);
    await label('Mask format').selectOption(key);
    const saved=await exchange(action('export'),maskButton('Prepare '+format+' export'));
    const raw=await download(maskButton('Download '+format));
    const identity=JSON.parse(await download(maskButton('Download identity sidecar')));
    if(oasis) assert.equal(raw.subarray(0,13).toString(),'%SEMI-OASIS\r\n');
    else {assert.equal(raw.readUInt16BE(0),6);assert.equal(raw.readUInt16BE(2),2);}
    assert.equal(createHash('sha256').update(raw).digest('hex'),identity[key+'_sha256']);
    assert.deepEqual(raw,Buffer.from(saved[key+'_base64'],'base64'));
    assert.equal(saved.report.layer_polygon_counts['42/7'],3);
    assert.equal(saved.report.cell_count,3);assert.equal(saved.report.reference_count,3);
    const area=saved.report.layer_areas_um2['42/7'];
    assert.ok(area>5.1 && area<5.3);
    await label('GDS file or OASIS file').setInputFiles({name:'routed.'+ext,mimeType:'application/octet-stream',buffer:raw});
    await label('Identity sidecar (optional)').setInputFiles(jsonFile('mismatch.json',{...identity,[key+'_sha256']:'0'.repeat(64)}));
    const bad=await exchange(action('import'),maskButton('Preview '+format+' import'),422);
    await panel.getByRole('alert').waitFor();assert.match(bad.detail,/sidecar/i);assert.deepEqual(await project(),mapped);
    await label('Identity sidecar (optional)').setInputFiles(jsonFile('routed-identity.json',identity));
    const restored=await preview();
    assert.equal(restored.report.identity_restored,true);assert.deepEqual(restored.geometry,mapped.geometry);
    assert.deepEqual(await project(),mapped);
    for (const width of [390,1440]) {
      await page.setViewportSize({width,height:1000});
      assert.ok(await panel.evaluate(el=>el.getBoundingClientRect().left>=0 && el.getBoundingClientRect().right<=innerWidth+1 && el.scrollWidth<=el.clientWidth+1),'GDS controls overflow viewport at '+width);
    }
    if(screenshot)await panel.screenshot({path:screenshot,animations:'disabled'});
    await maskButton('Replace design with imported geometry').click();
    await maskButton('Replace design with imported geometry').waitFor({state:'detached'});
    const withIdentity=await project();assert.deepEqual(withIdentity.geometry,mapped.geometry);assert.deepEqual(withIdentity.gds_hierarchy,restored.hierarchy);
    await button('‹ Projects').click();
    await label('Open project file').setInputFiles(jsonFile('routed-project.json',withIdentity));
    await page.locator('.geometry-3d-host canvas').waitFor();
    assert.deepEqual(await project(),withIdentity);
    await showPanel();
    await label('GDS file or OASIS file').setInputFiles({name:'bare.'+ext,mimeType:'application/octet-stream',buffer:raw});
    const bare=await preview();
    assert.equal(bare.report.identity_restored,false);assert.ok(!bare.geometry.connections?.length);
    let extra=await project();assert.deepEqual(extra,withIdentity);
    await maskButton('Replace design with imported geometry').click();
    await maskButton('Replace design with imported geometry').waitFor({state:'detached'});
    const flattened=await project();
    assert.deepEqual(flattened.geometry,bare.geometry);assert.deepEqual(flattened.gds_hierarchy,bare.hierarchy);
    await label('Mask format').selectOption(key);
    const bareExport=await exchange(action('export'),maskButton('Prepare '+format+' export'));
    assert.deepEqual(bareExport.report.layer_areas_um2,saved.report.layer_areas_um2);
    assert.equal(bareExport.report.reference_count,saved.report.reference_count);
    await button('Undo').click();assert.deepEqual(await project(),withIdentity);
    await button('Redo').click();assert.deepEqual(await project(),flattened);
    await label('Design name').fill('Edited after bare mask import');await label('Design name').press('Enter');
    extra=await project();assert.equal(extra.geometry.name,'Edited after bare mask import');assert.ok(!extra.gds_hierarchy);assert.deepEqual(extra.process,map);
    await button('Undo').click();assert.deepEqual(await project(),flattened);

    const legacy=new URL(origin);legacy.searchParams.set('workspace','legacy');await page.goto(legacy.href);
    await label('Import geometry file').setInputFiles(jsonFile('routed-geometry.json',before.geometry));
    await showPanel();await label('Layer map JSON').setInputFiles(jsonFile('process.json',map));
    await maskButton('Load layer map').click();await maskButton('Apply layer map').click();await maskButton('Download layer map').waitFor();
    await label('Mask format').selectOption(key);
    const legacyMask=await exchange(action('export'),maskButton('Prepare '+format+' export'));
    assert.deepEqual(legacyMask.report.layer_areas_um2,saved.report.layer_areas_um2);
    assert.deepEqual(errors,[]);assert.deepEqual(jobs,[]);
    console.log(JSON.stringify({passed:true,layer:'42/7',width_px:[1440,390],area_um2:area,
      source_components:before.geometry.components.length,restored_joints:withIdentity.geometry.connections.length,
      cells:saved.report.cell_count,references:saved.report.reference_count,stream_format:format,stream_bytes:raw.length,
      identity_rejection:true,bare_mask_xor_um2:bare.report.geometry_xor_area_um2,project_undo_and_reopen:true,legacy:true,solver_jobs:jobs.length}));
  } finally {await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
