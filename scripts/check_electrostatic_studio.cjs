/** Validate the installed electrode-to-field journey on a private loopback server. */
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const crypto = require('node:crypto');
const {chromium} = require('playwright');
const hash = bytes => crypto.createHash('sha256').update(bytes).digest('hex');
const textValue = value => String(Number(value.toPrecision(5)));

async function main() {
  const [origin,reportPath,screenshotPath] = process.argv.slice(2);
  assert.ok(['localhost','127.0.0.1','[::1]'].includes(new URL(origin).hostname));
  const browser = await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
  try {
    const page = await browser.newPage({viewport:{width:1430,height:1000},acceptDownloads:true});
    const errors=[];page.on('pageerror',e=>errors.push(e.message));
    const label = name=>page.getByLabel(name,{exact:true});
    const select = name=>page.getByRole('combobox',{name,exact:true});
    const button = name=>page.getByRole('button',{name,exact:true});
    const save = async control=>{
      const [file]=await Promise.all([page.waitForEvent('download'),control.click()]);
      return fs.readFile(await file.path());
    };
    await page.goto(origin);
    await label('Project name').fill('Electrode field qualification');
    await select('Starting geometry').selectOption('electrostatic');
    await button('Create project').click();
    await button('Studies & results').click();
    const target=select('Execution target'),add=button('Add study');
    assert.equal(await target.inputValue(),'');
    assert.ok(await add.isDisabled());
    await target.selectOption('cpu');
    await page.waitForFunction(()=>document.querySelector('input[type="number"][value="4"]')!==null);
    await label('Strip core εr').fill('6.5');
    await label('Top electrode (V)').fill('-2.5');
    await label('Bottom electrode (V)').fill('0.5');
    await label('Cells across y').fill('63');
    await page.getByRole('alert').filter({hasText:/mesh faces|mesh/i}).waitFor();
    assert.ok(await add.isDisabled());
    await label('Cells across y').fill('64');
    await label('Electrostatic geometry check').waitFor();
    await add.click();
    const project=JSON.parse(await save(button('Save project file')));
    const controls=project.studies[0].settings;
    assert.equal(controls.schema_version,15);assert.equal(controls.top_V,-2.5);assert.equal(controls.bottom_V,.5);
    assert.equal(controls.device,'cpu');assert.deepEqual(Object.values(controls.static_epsilon_by_id),[6.5]);
    const [submitted]=await Promise.all([page.waitForResponse(resp=>
      resp.request().method()==='POST'&&new URL(resp.url()).pathname.endsWith('/jobs')),button('Run electrostatic study').click()]);
    assert.ok(submitted.ok(),await submitted.text());const job=(await submitted.json()).id;
    await label('Electrostatic field results').waitFor({timeout:120000});
    const getField=async(field)=>{
      const response=await page.request.get(origin+'/api/jobs/'+job+'/electrostatics?field='+field+'&samples=128');
      assert.ok(response.ok());return response.json();
    };
    const raw=await getField('potential_V');
    assert.ok(raw.summary.top_charge_C_per_m<0&&raw.summary.bottom_charge_C_per_m>0);
    assert.ok(Math.abs(raw.summary.capacitance_F_per_m/raw.summary.capacitance_energy_F_per_m-1)<1e-9);
    assert.deepEqual(raw.native_shape,[32,64]);
    const observations={};
    const choices={potential_V:'Electric potential',Ey_V_per_m:'Lateral electric field Ey',
      Ez_V_per_m:'Vertical electric field Ez',epsilon_r:'Static relative permittivity'};
    for(const [field,name] of Object.entries(choices)){
      await select('Field to inspect').selectOption(field);
      const image=page.getByRole('img',{name:name+' measured across y and z',exact:true});
      await image.waitFor();
      const response=await getField(field);
      assert.equal(response.array_sha256,raw.array_sha256);
      await label('Sample column').fill('35');await label('Sample row').fill('15');
      const expected=response.values[14][34];
      await page.waitForFunction(({a,b,w})=>{
        const v=document.querySelector('[aria-label="Measured point value"]')?.textContent;
        return !!v&&v.includes('y = '+a+' µm, z = '+b+' µm · '+w);
      },{a:textValue(response.y_um[34]),b:textValue(response.z_um[14]),w:textValue(expected)});
      const colors=await image.evaluate(c=>{
        const ctx=c.getContext('2d');const pixels=ctx.getImageData(0,0,c.width,c.height).data;
        const unique=new Set();
        for(let i=0;i<pixels.length;i+=4*37)unique.add(pixels.slice(i,i+3).join(','));
        return unique.size;
      });
      assert.ok(colors>=2);
      observations[field]={sample:expected,units:response.units,range:response.range,colors};
    }
    assert.ok(observations.Ez_V_per_m.sample>0);
    assert.deepEqual(observations.epsilon_r.range,[1,6.5]);
    await select('Field to inspect').selectOption('potential_V');
    const heatmap=page.getByRole('img',{name:'Electric potential measured across y and z',exact:true});
    await heatmap.waitFor();
    const desktop=await heatmap.boundingBox();assert.ok(desktop.width>180&&desktop.height>70);
    await heatmap.click({position:{x:desktop.width*.65,y:desktop.height*.75}});
    const clicked=await label('Measured point value').textContent();
    assert.notEqual(await label('Sample column').inputValue(),'35');
    await label('Electrostatic field results').scrollIntoViewIfNeeded();
    if(screenshotPath)await label('Electrostatic field results').screenshot({path:screenshotPath});
    const saved=await save(page.getByRole('link',{name:'Download results',exact:true}));
    const exported=await save(page.getByRole('link',{name:'Download run Python + notebook',exact:true}));
    assert.ok(saved.includes(Buffer.from('arrays.npz')));
    assert.ok(exported.includes(Buffer.from('study.py'))&&exported.includes(Buffer.from('study.ipynb')));
    await page.setViewportSize({width:390,height:844});await heatmap.scrollIntoViewIfNeeded();
    const mobile=await heatmap.boundingBox();assert.ok(mobile.width<=390&&mobile.width>100);
    assert.deepEqual(errors,[]);
    const report={schema:'isophotonix-electrostatic-installed-browser',version:1,passed:true,
      job,project_id:project.id,explicit_target_selection:true,off_grid_material_rejected:true,
      actual_device:raw.actual_device,source_arrays_sha256:raw.array_sha256,mesh:raw.native_shape,
      top_V:controls.top_V,bottom_V:controls.bottom_V,static_epsilon_by_id:controls.static_epsilon_by_id,
      signed_measurements:observations,capacitance_F_per_m:raw.summary.capacitance_F_per_m,bottom_C_per_m:raw.summary.bottom_charge_C_per_m,
      top_C_per_m:raw.summary.top_charge_C_per_m,clicked_probe:clicked,desktop:[desktop.width,desktop.height],
      mobile:[mobile.width,mobile.height],raw_zip_sha256:hash(saved),replay_zip_sha256:hash(exported),browser_errors:errors};
    if(screenshotPath)report.local_screenshot_sha256=hash(await fs.readFile(screenshotPath));
    await fs.writeFile(reportPath,JSON.stringify(report,null,2)+'\n');console.log(JSON.stringify(report));
  } finally {await browser.close();}
}
main().catch(err=>{console.error(err);process.exitCode=1;});
