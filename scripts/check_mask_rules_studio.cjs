/** Check and export physical mask rules in a local installed Studio. */
const assert=require('node:assert/strict');
const crypto=require('node:crypto');
const fs=require('node:fs/promises');
const {chromium}=require('playwright');
async function main(){
  const [origin,projectFile,screenshot,receiptFile,bundlePath]=process.argv.slice(2);
  assert.ok(['127.0.0.1','localhost','[::1]'].includes(new URL(origin).hostname));
  const project=JSON.parse(await fs.readFile(projectFile,'utf8'));
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
  try{
    const page=await browser.newPage({viewport:{width:1440,height:1000},acceptDownloads:true});
    const errors=[];page.on('pageerror',e=>errors.push(e.message));
    const button=name=>page.getByRole('button',{name,exact:true}),label=name=>page.getByLabel(name,{exact:true});
    const hash=bytes=>crypto.createHash('sha256').update(bytes).digest('hex');
    async function dl(control){const [item]=await Promise.all([page.waitForEvent('download'),control.click()]);return fs.readFile(await item.path());}
    await page.goto(origin);await label('Open project file').setInputFiles({name:'mask-project.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(project))});
    await page.locator('.geometry-3d-host canvas').waitFor();await page.getByText('Process layers & GDS',{exact:true}).click();await page.getByText('Design-rule checks',{exact:true}).click();
    assert.ok(await button('Check physical mask').isDisabled());
    await label('Minimum width 7/3').fill('.5005');await label('Minimum spacing 7/3').fill('.2');
    await button('Check physical mask').click();await page.getByRole('alert').filter({hasText:'integer multiple'}).waitFor();
    await label('Minimum width 7/3').fill('.5');await label('Minimum thickness (optional) 7/3').fill('.22');
    await label('Check layer 30/1').check();await label('Minimum width 30/1').fill('.2');await label('Minimum spacing 30/1').fill('.2');
    async function measure(){const receive=page.waitForResponse(r=>new URL(r.url()).pathname==='/api/gds/drc');await button('Check physical mask').click();const res=await receive;assert.ok(res.ok(),await res.text());return res.json();}
    const a=await measure();assert.equal(a.status,'pass');assert.equal(a.total_violations,0);assert.equal(a.cell_count,3);assert.equal(a.reference_count,3);
    const report=page.getByRole('region',{name:'Physical mask rule report'});await report.getByRole('heading',{name:'Selected rules passed'}).waitFor();
    await label('Minimum width 7/3').fill('.501');await report.waitFor({state:'hidden'});
    await label('Minimum thickness (optional) 7/3').fill('.221');
    await label('Width angle limit 7/3').fill('80');await label('Spacing angle limit 7/3').fill('76');
    const b=await measure();
    assert.equal(b.layers[0].checks.width.ignore_angle_deg,80);assert.equal(b.layers[0].checks.space.ignore_angle_deg,76);assert.equal(b.status,'fail');assert.equal(b.total_violations,3);assert.equal(b.markers.length,2);
    await report.getByRole('heading',{name:'Mask violations found'}).waitFor();
    for(const row of b.layers){
      const values=await report.locator('[data-drc-layer="'+row.layer+'/'+row.datatype+'"] td').allTextContents();
      assert.deepEqual(values,[String(Number(row.thickness_um.toPrecision(8))),String(Number(row.mask_area_um2.toPrecision(8))),
        String(row.checks.width.violations),String(row.checks.space.violations),String(row.checks.thickness?.violations??'—'),row.status]);
    }
    await label('Mask edge marker').selectOption('1');
    assert.ok(await report.getByText(/500 DBU/).isVisible());
    const exported=await dl(button('Export DRC report'));assert.deepEqual(JSON.parse(exported),b);
    const deck=await dl(button('Save rule deck'));assert.deepEqual(JSON.parse(deck),b.rules);
    await label('Minimum width 7/3').fill('.2');
    await label('Load DRC rule deck').setInputFiles({name:'rules.json',mimeType:'application/json',buffer:deck});
    assert.equal(await label('Width angle limit 7/3').inputValue(),'80');
    assert.equal(await label('Spacing angle limit 7/3').inputValue(),'76');
    const restored=await measure();assert.deepEqual(restored,b);
    const code=await dl(button('Export DRC Python + notebook'));assert.equal(code.subarray(0,2).toString(),'PK');
    for(const name of ['check.py','check.ipynb','inputs.json','reference.json'])assert.ok(code.toString('latin1').includes(name));
    if(bundlePath)await fs.writeFile(bundlePath,code);
    await page.setViewportSize({width:390,height:850});await report.scrollIntoViewIfNeeded();
    const bounds=await report.evaluate(el=>{const r=el.getBoundingClientRect();return [r.left,r.right,innerWidth];});
    assert.ok(bounds[0]>=-1&&bounds[1]<=bounds[2]+1,JSON.stringify(bounds));
    await page.setViewportSize({width:1440,height:1000});await label('Mask edge marker').selectOption('1');if(screenshot)await report.screenshot({path:screenshot});
    const saved=JSON.parse(await dl(button('Save project file')));assert.deepEqual(saved.geometry,project.geometry);assert.deepEqual(saved.process,project.process);
    assert.deepEqual(errors,[]);
    const r={schema:'isophotonix-mask-rules-studio-v1',procedure:'scripts/check_mask_rules_studio.cjs',project:'examples/process-mask-project.json',engine:b.engine,version:b.version,
      tested_process_sha256:b.process_sha256,stream_sha256:b.gds_sha256,precision_um:b.precision_um,reference_count:b.reference_count,cell_count:b.cell_count,
      exact_equality:{rules:a.rules,status:a.status,total_violations:a.total_violations},one_nm_over_limit:{rules:b.rules,status:b.status,total_violations:b.total_violations,layers:b.layers,markers:b.markers},
      native_report_sha256:hash(exported),downloaded_code_sha256:hash(code),screenshot_sha256:screenshot?hash(await fs.readFile(screenshot)):null,
      verified:{off_grid_rule_rejected:true,previous_scene_preserved:true,edited_rule_invalidates_old_output:true,rule_deck_roundtrip:true,independent_angular_limits:true,desktop_width_px:1440,mobile_width_px:390}};
    if(receiptFile)await fs.writeFile(receiptFile,JSON.stringify(r,null,2)+'\n');console.log(JSON.stringify(r));
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
