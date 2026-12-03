/** Reproduce the published normal-incidence p-polarized blazed grating from the installed Studio. */
const assert=require('node:assert/strict');
const crypto=require('node:crypto');
const fs=require('node:fs/promises');
const {chromium}=require('playwright');

async function main(){
  const [origin,protocol,screenshot,receipt,archive]=process.argv.slice(2);
  assert.ok(['localhost','127.0.0.1','[::1]'].includes(new URL(origin).hostname));
  const bytes=await fs.readFile(protocol),spec=JSON.parse(bytes),hash=b=>crypto.createHash('sha256').update(b).digest('hex');
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
  try{
    const page=await browser.newPage({viewport:{width:1440,height:1050},acceptDownloads:true});
    const errors=[],devices=[];page.on('pageerror',e=>errors.push(e.message));
    page.on('request',r=>{const u=new URL(r.url());if(u.pathname==='/api/periodic/target')devices.push(u.searchParams.get('device'));});
    const btn=name=>page.getByRole('button',{name,exact:true}),choose=name=>page.getByRole('combobox',{name,exact:true}),by=name=>page.getByLabel(name,{exact:true});
    async function dl(el){const [file]=await Promise.all([page.waitForEvent('download'),el.click()]);return fs.readFile(await file.path());}
    await page.goto(origin);await by('Project name').fill('Published blazed grating · TM');await choose('Starting geometry').selectOption('blazed');
    await btn('Create project').click();await page.locator('.geometry-3d-host canvas').waitFor();
    await btn('Studies & results').click();await choose('Plane-wave polarization').waitFor();
    assert.equal(await choose('Plane-wave polarization').inputValue(),'periodic-tm');assert.equal(await choose('Execution target').inputValue(),'');
    assert.equal(await by('Fourier orders on each side').inputValue(),'31');assert.equal(Number(await by('Vacuum wavelengths (µm)').inputValue()),.416);
    for(const n of ['Incident medium index','Exit medium index','Groove medium index'])assert.equal(Number(await by(n).inputValue()),1);
    assert.deepEqual(devices,[]);await choose('Execution target').selectOption('cpu');
    await by('Periodic geometry check').waitFor();await btn('Add study').click();await by('Periodic geometry check').waitFor();
    const p=JSON.parse(await dl(btn('Save project file')));assert.equal(p.geometry.objects.length,3);assert.equal(p.studies[0].settings.study_type,'periodic-tm');
    const configResp=await page.request.post(origin+'/api/projects/'+p.studies[0].id+'/config',{data:p});assert.ok(configResp.ok());const cfg=await configResp.json();
    for(const [j,o] of spec.geometry.top_to_bottom.entries()){
      const layer=cfg.layers[j];
      assert.ok(Math.abs(layer.fill*cfg.period_um-o.width_um)<1e-12);assert.ok(Math.abs(layer.thickness_um-o.thickness_um)<1e-12);
      const left=cfg.period_um*(layer.centre_fraction-layer.fill/2);assert.ok(Math.abs(left-spec.geometry.left_x_um)<1e-12);
    }
    const submitted=page.waitForResponse(r=>r.request().method()==='POST'&&new URL(r.url()).pathname.endsWith('/jobs'));
    await btn('Run diffraction study').click();const job=(await (await submitted).json()).id;
    await page.getByText('Run status · completed',{exact:true}).waitFor({timeout:120000});
    const result=page.getByLabel('Measured diffraction orders and fields');await result.waitFor();
    await result.getByRole('columnheader',{name:'Real Hy'}).waitFor();
    const raw=await dl(btn('Export diffraction data JSON')),data=JSON.parse(raw);
    const api=await page.request.get(origin+'/api/jobs/'+job+'/periodic');assert.ok(api.ok());assert.deepEqual(data,await api.json());
    const f=data.field,row=data.samples[0];assert.ok(row.valid);assert.equal(f.component,'Hy');assert.equal(data.metadata.field_component,'Hy');
    assert.deepEqual(f.real,f.magnetic_real);assert.deepEqual(f.imag,f.magnetic_imag);assert.equal(f.electric_real,undefined);assert.deepEqual(data.metadata.config,cfg);
    const points=[];let rows=0;
    for(const m of spec.sources[0].orders){
      await choose('Diffraction order').selectOption(String(m));const i=data.orders.indexOf(m),j=spec.sources[0].orders.indexOf(m);
      for(const [key,power] of [['r',row.order_R],['t',row.order_T]]){
        const vals=await result.locator('[data-diffraction-order="'+key+'"] td').allTextContents();const re=row[key+'_real'][i],im=row[key+'_imag'][i];
        const fmt=v=>String(Number(v.toPrecision(7)));
        assert.deepEqual(vals,['Propagating',fmt(power[i]),fmt(re),fmt(im),power[i]>.01?fmt(Math.atan2(im,re)):'Unresolved']);rows++;
      }
      points.push({order:m,T:row.order_T[i],reference_primary:spec.sources[0].T_p_measured[j],reference_web:spec.sources[1].T_p_measured[j]});
    }
    for(const k of ['real','imag','magnitude','epsilon']){
      await choose('Map quantity').selectOption(k);const x=12,z=14;await by('Lateral field sample').fill(String(x));await by('Depth field sample').fill(String(z));
      const v=k==='real'?f.real[z][x]:k==='imag'?f.imag[z][x]:k==='magnitude'?Math.hypot(f.real[z][x],f.imag[z][x]):f.epsilon[z][x];
      assert.equal(Number(await result.locator('[data-field-value]').getAttribute('data-field-value')),v);
    }
    const maxerr=Math.max(...points.map(p=>Math.abs(p.T-p.reference_primary))),rms=Math.sqrt(points.reduce((a,p)=>a+(p.T-p.reference_primary)**2,0)/points.length);
    assert.ok(maxerr<=spec.gates.all_nine_propagating_order_power_errors_vs_primary_le);assert.ok(rms<=spec.gates.order_power_rms_error_vs_primary_le);
    await choose('Diffraction order').selectOption('-1');await choose('Map quantity').selectOption('magnitude');
    await page.setViewportSize({width:390,height:850});const bounds=await result.boundingBox();assert.ok(bounds.x>=-1&&bounds.x+bounds.width<=391);
    await page.setViewportSize({width:1440,height:1050});await result.screenshot({path:screenshot});
    const code=await dl(page.getByRole('link',{name:'Download run Python + notebook',exact:true}));await fs.writeFile(archive,code);
    assert.ok(devices.length>0&&devices.every(k=>k==='cpu'));assert.deepEqual(errors,[]);
    const report={schema:'isophotonix-published-blazed-tm-studio-v1',procedure:'scripts/check_blazed_studio.cjs',job_id:job,
      execution_target:data.metadata.actual_device,native_config:cfg,protocol_sha256:hash(bytes),project_id:p.id,stored_diffraction_json_sha256:hash(raw),bundle_sha256:hash(code),screenshot_sha256:hash(await fs.readFile(screenshot)),
      native_field_component:f.component,field_grid_shape:[f.depth_um.length,f.x_um.length],native_order_table_rows_checked:rows,reference_order_comparison:points,
      max_abs_primary_T:maxerr,rms_primary_T:rms,scope:'Normal incidence. Absolute transmitted order powers from the pinned and web Tidy3D grating examples with their original signed labels. Complex Hy at the model faces is local. Vendor reference-phase alignment remains unqualified.',
      metadata:{solver_wall_s:data.metadata.timings.synchronized_solver_wall_s,R:row.R,T:row.T,balance:Math.abs(1-row.R-row.T),continuity_residual:row.continuity_residual},
      checks:['native preset geometry and study values','explicit target','signed complex magnetically normalized orders','actual reconstructed Hy and permittivity samples','390 and 1440 px viewports','completed replay bundle']};
    await fs.writeFile(receipt,JSON.stringify(report,null,2)+'\n');console.log(JSON.stringify({job,maxerr,rms,shape:report.field_grid_shape}));
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
