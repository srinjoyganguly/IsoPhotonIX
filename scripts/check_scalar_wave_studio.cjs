/** Exercise the installed scalar optics project from explicit target choice through physical fields and both exports. */
const assert=require('node:assert/strict');
const crypto=require('node:crypto');
const fs=require('node:fs/promises');
const {chromium}=require('playwright');
const hash=b=>crypto.createHash('sha256').update(b).digest('hex');
async function main(){
 const [origin,output]=process.argv.slice(2);
 assert.ok(['localhost','127.0.0.1','[::1]'].includes(new URL(origin).hostname));
 const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
 try{
  const page=await browser.newPage({viewport:{width:1440,height:980},acceptDownloads:true});
  const errors=[];page.on('pageerror',e=>errors.push(e.message));
  const select=name=>page.getByRole('combobox',{name,exact:true});
  const button=name=>page.getByRole('button',{name,exact:true});
  async function downloaded(control){
   const [file]=await Promise.all([page.waitForEvent('download'),control.click()]);
   return fs.readFile(await file.path());
  }
  await page.goto(origin);await page.getByLabel('Project name',{exact:true}).fill('Focused pupil browser verification');
  await select('Starting geometry').selectOption('wave');await button('Create project').click();
  await button('Circular pupil focus').click();
  const target=select('Execution target');assert.equal(await target.inputValue(),'');assert.ok(await button('Add study').isDisabled());
  await target.selectOption('cpu');
  const diameter=page.getByLabel('Pupil diameter (µm)',{exact:true});await diameter.fill('.1');
  await page.getByText(/Resolve every finite aperture dimension with at least four samples/).first().waitFor();
  assert.ok(await button('Add study').isDisabled());
  await diameter.fill('12');await button('Add study').click();
  const project=JSON.parse(await downloaded(button('Save project file')));
  assert.equal(project.studies[0].settings.device,'cpu');assert.deepEqual(project.studies[0].settings.distances_um,[0,40,80]);
  const created=page.waitForResponse(r=>r.request().method()==='POST'&&new URL(r.url()).pathname.endsWith('/jobs'));
  await button('Run scalar wave study').click();const accepted=await created;assert.ok(accepted.ok(),await accepted.text());const job=(await accepted.json()).id;
  const region=page.getByRole('region',{name:'Measured scalar wavefront'});await region.waitFor({timeout:120000});
  assert.equal(await select('Observation plane').inputValue(),'2');const map=region.getByRole('img');await map.waitFor();
  const direct=await (await page.request.get(origin+'/api/jobs/'+job+'/wave-optics?plane=2&samples=128')).json();
  const pick=async()=>{
    const p=region.locator('[data-physical-sample]');const xy=(await p.getAttribute('data-physical-sample')).split(',').map(Number);
    const field=region.locator('[data-field-real]');const i=direct.x_um.indexOf(xy[0]),j=direct.y_um.indexOf(xy[1]);
    assert.ok(i>=0&&j>=0);
    const re=Number(await field.getAttribute('data-field-real')),im=Number(await field.getAttribute('data-field-imag'));
    assert.equal(re,direct.field_real[j][i]);assert.equal(im,direct.field_imag[j][i]);
    assert.equal(Number(await region.locator('[data-intensity]').getAttribute('data-intensity')),re*re+im*im);
    return {xy_um:xy,field_re_im:[re,im]};
  };
  const center=await pick();assert.deepEqual(center.xy_um,[0,0]);
  await map.focus();await map.press('ArrowRight');await map.press('ArrowUp');const offCenter=await pick();
  assert.ok(offCenter.xy_um.every(v=>v>0));
  await select('Wavefront display').selectOption('phase');await region.getByRole('img',{name:'Phase versus transverse x and y'}).waitFor();
  const full=JSON.parse(await downloaded(region.getByRole('link',{name:'Download full plane JSON'})));
  assert.deepEqual(full.full_grid_xy,[192,192]);assert.equal(full.field_real.length,192);assert.equal(full.field_real[0].length,192);
  assert.equal(full.field_real[96][96],center.field_re_im[0]);assert.equal(full.field_imag[96][96],center.field_re_im[1]);
  await select('Observation plane').selectOption('0');await page.waitForFunction(()=>document.querySelector('.wave-results select')?.value==='0'&&document.querySelector('[data-field-real]')?.getAttribute('data-field-real')==='1');
  const rect=await map.boundingBox();await map.click({position:{x:1,y:1}});
  const validity=region.locator('[data-phase-valid]');assert.equal(await validity.getAttribute('data-phase-valid'),'false');assert.equal(await validity.textContent(),'Withheld');
  await select('Wavefront display').selectOption('pupil');await region.getByRole('img',{name:'Input pupil transmission versus transverse x and y'}).waitFor();
  await region.getByText('Sampling and power diagnostics').click();
  const raw=await downloaded(page.getByRole('link',{name:'Download results',exact:true}));
  const code=await downloaded(page.getByRole('link',{name:'Download run Python + notebook',exact:true}));
  assert.ok(raw.includes(Buffer.from('arrays.npz')));assert.ok(code.includes(Buffer.from('study.py'))&&code.includes(Buffer.from('study.ipynb')));
  await page.setViewportSize({width:390,height:844});await map.scrollIntoViewIfNeeded();
  const mobile=await page.evaluate(()=>({width:innerWidth,area:document.querySelector('.wave-results').getBoundingClientRect().width,canvas:document.querySelector('.wave-results canvas').getBoundingClientRect().width}));
  assert.ok(mobile.area<=390&&mobile.canvas<=mobile.area&&mobile.canvas>80);
  assert.deepEqual(errors,[]);
  const report={schema:'isophotonix-scalar-wave-installed-studio',version:1,passed:true,job,project_id:project.id,
    explicit_target_required:true,subgrid_pupil_refused:true,actual_target:direct.actual_device,transverse_grid:full.full_grid_xy,physical_pupil_diameter_um:12,
    recorded_distances_um:full.distances_um,focus_sampling_qualified:full.summary.qualified,center,keyboard_neighbor:offCenter,dark_phase_withheld:true,
    full_resolution_json_shape:[full.field_real.length,full.field_real[0].length],download_sha256:{results:hash(raw),python_and_notebook:hash(code)},
    desktop_canvas_px:[rect.width,rect.height],mobile_canvas_px:mobile.canvas,browser_errors:errors};
  await fs.writeFile(output,JSON.stringify(report,null,2)+'\n');console.log(JSON.stringify(report));
 }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
