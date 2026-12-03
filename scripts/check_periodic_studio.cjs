/** Exercise an edited periodic cell at a physical cutoff and inspect the actual order and field samples. */
const assert=require('node:assert/strict');
const crypto=require('node:crypto');
const fs=require('node:fs/promises');
const {chromium}=require('playwright');

async function main() {
  const [origin,screenshot,receiptPath,archive]=process.argv.slice(2);
  assert.ok(['127.0.0.1','localhost','[::1]'].includes(new URL(origin).hostname));
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
  const hash=x=>crypto.createHash('sha256').update(x).digest('hex');
  const fmt=x=>String(Number(x.toPrecision(7)));
  const audit={schema:'isophotonix-periodic-studio-verification-v1',procedure:'scripts/check_periodic_studio.cjs'};
  try {
    const page=await browser.newPage({viewport:{width:1440,height:1050},acceptDownloads:true});
    const errors=[],probes=[];
    page.on('pageerror',e=>errors.push(e.message));
    page.on('request',r=>{const u=new URL(r.url());if(u.pathname==='/api/periodic/target')probes.push(u.searchParams.get('device'));});
    const selections=['Starting geometry','Execution target','Reconstructed field wavelength','Diffraction wavelength','Diffraction order','Map quantity'];
    const by=s=>selections.includes(s)?page.getByRole('combobox',{name:s,exact:true}):page.getByLabel(s,{exact:true}),button=s=>page.getByRole('button',{name:s,exact:true});
    async function dl(control){
      const [file]=await Promise.all([page.waitForEvent('download'),control.click()]);
      return fs.readFile(await file.path());
    }
    const verifyZip=bytes=>{assert.equal(bytes.subarray(0,2).toString(),'PK');for(const name of ['.py','.ipynb','project.json','bundle-manifest.json'])assert.ok(bytes.toString('latin1').includes(name),name);};
    const openStudies=()=>button('Studies & results').click(),admission=()=>page.getByLabel('Periodic geometry check').waitFor();
    async function geom(label,n){const el=by(label);await el.fill(String(n));await el.press('Enter');assert.equal(Number(await el.inputValue()),n);}
    await page.goto(origin);await by('Project name').fill('Periodic cell browser verification');await by('Starting geometry').selectOption('periodic');
    await button('Create project').click();await page.locator('.geometry-3d-host canvas').waitFor();
    await page.locator('.geo-object-select').filter({hasText:'Periodic bar 1'}).click();await geom('Size X',.434);await openStudies();
    assert.equal(await by('Execution target').inputValue(),'');assert.ok(await button('Add study').isDisabled());assert.deepEqual(probes,[]);
    await by('Execution target').selectOption('cpu');await by('Study name').fill('Fourier orders across grazing cutoff');
    await by('Fourier orders on each side').fill('9');
    await by('Vacuum wavelengths (µm)').fill('.91, .88');
    await page.getByRole('alert').filter({hasText:'increasing wavelengths'}).waitFor();assert.ok(await button('Add study').isDisabled());
    await by('Vacuum wavelengths (µm)').fill('.88, .8928, .91, 1.55');await by('Reconstructed field wavelength').selectOption('3');
    await admission();assert.ok((await page.getByLabel('Periodic geometry check').innerText()).includes('0.7'));
    await button('Add study').click();await admission();
    const projectBytes=await dl(button('Save project file')),project=JSON.parse(projectBytes);
    assert.equal(project.schema_version,2);assert.equal(project.studies[0].settings.study_type,'periodic-te');
    assert.equal(project.geometry.objects.find(o=>o.id==='layer-1').size.x,.434);
    verifyZip(await dl(button('Export Python + notebook')));
    await button('‹ Projects').click();await page.locator('.studio-recent button').filter({hasText:project.name}).click();
    await openStudies();await admission();assert.deepEqual(JSON.parse(await dl(button('Save project file'))),project);
    // Break the invariant transverse span in Design. Saved study must be blocked, and undo must restore it.
    await button('Design').click();await page.locator('.geo-object-select').filter({hasText:'Periodic bar 1'}).click();
    await geom('Size Y',.9);await openStudies();
    await page.getByRole('alert').filter({hasText:'invariant y extent'}).waitFor();
    assert.ok(await button('Run diffraction study').isDisabled());assert.ok(await button('Export Python + notebook').isDisabled());
    await button('Design').click();await button('Undo').click();await openStudies();await admission();
    const response=page.waitForResponse(r=>r.request().method()==='POST'&&new URL(r.url()).pathname.endsWith('/jobs'));
    await button('Run diffraction study').click();const reply=await response;assert.ok(reply.ok(),await reply.text());
    const job=(await reply.json()).id;audit.job_id=job;
    await page.getByText('Run status · completed',{exact:true}).waitFor({timeout:120000});
    const result=page.getByLabel('Measured diffraction orders and fields');await result.waitFor();
    const api=await page.request.get(origin+'/api/jobs/'+job+'/periodic');assert.ok(api.ok(),await api.text());const data=await api.json();
    const rawBytes=await dl(button('Export diffraction data JSON'));assert.deepEqual(JSON.parse(rawBytes),data);
    const zip=await dl(page.getByRole('link',{name:'Download run Python + notebook',exact:true}));verifyZip(zip);if(archive)await fs.writeFile(archive,zip);
    assert.deepEqual(data.samples.map(s=>s.valid),[true,false,true,true]);assert.match(data.samples[1].reason,/grazing/);
    assert.equal(data.metadata.config.layers[0].fill,.7);
    let rows=0,weak=0,evanescent=0;const observables=[];
    for(const [index,s] of data.samples.entries()){
      await by('Diffraction wavelength').selectOption(String(index));
      if(!s.valid){await result.getByText('Wavelength masked · '+s.reason).waitFor();assert.equal(await result.locator('[data-diffraction-order]').count(),0);continue;}
      assert.equal(Number(await result.locator('[data-diffraction-total="Total reflected power"]').getAttribute('data-value')),s.R);
      assert.equal(Number(await result.locator('[data-diffraction-total="Total transmitted power"]').getAttribute('data-value')),s.T);
      observables.push({wavelength_um:s.wavelength_um,R:s.R,T:s.T,balance_error:Math.abs(1-s.R-s.T),continuity_residual:s.continuity_residual});
      for(const [h,m] of data.orders.entries()){
        await by('Diffraction order').selectOption(String(m));
        for(const [key,n] of [['r',data.metadata.config.top_index],['t',data.metadata.config.bottom_index]]){
          const pow=s['order_'+key.toUpperCase()][h],re=s[key+'_real'][h],im=s[key+'_imag'][h];
          const propagating=Math.abs(m*s.wavelength_um/.62)<n;
          const cells=await result.locator('[data-diffraction-order="'+key+'"] td').allTextContents();
          assert.deepEqual(cells,[propagating?'Propagating':'Evanescent',fmt(pow),fmt(re),fmt(im),pow>.01?fmt(Math.atan2(im,re)):'Unresolved']);
          rows++;if(pow<=.01)weak++;if(!propagating)evanescent++;
        }
      }
    }
    const f=data.field;assert.ok(f);assert.equal(f.wavelength_um,1.55);
    const checks=[];
    for(const q of ['real','imag','magnitude','epsilon']){
      await by('Map quantity').selectOption(q);
      for(const [i,j] of [[0,0],[Math.floor(f.x_um.length/2),Math.floor(f.depth_um.length/2)],[f.x_um.length-1,f.depth_um.length-1]]){
        for(const [label,idx] of [['Lateral field sample',i],['Depth field sample',j]])await by(label).fill(String(idx));
        const actual=Number(await result.locator('[data-field-value]').getAttribute('data-field-value'));
        const expected=q==='epsilon'?f.epsilon[j][i]:q==='magnitude'?Math.hypot(f.electric_real[j][i],f.electric_imag[j][i]):q==='real'?f.electric_real[j][i]:f.electric_imag[j][i];
        assert.equal(actual,expected);checks.push({quantity:q,x_um:f.x_um[i],depth_um:f.depth_um[j],value:actual});
      }
    }
    await by('Diffraction order').selectOption('0');await by('Map quantity').selectOption('real');
    await by('Lateral field sample').fill(String(Math.floor(f.x_um.length/2)));await by('Depth field sample').fill(String(Math.floor(f.depth_um.length/2)));
    await page.setViewportSize({width:390,height:850});const bounds=await result.boundingBox();assert.ok(bounds.x>=-1&&bounds.x+bounds.width<=391,JSON.stringify(bounds));
    await result.locator('canvas').click({position:{x:30,y:34}});assert.notEqual(await by('Lateral field sample').inputValue(),String(Math.floor(f.x_um.length/2)));
    await page.setViewportSize({width:1440,height:1050});if(screenshot)await result.screenshot({path:screenshot});
    assert.deepEqual(errors,[]);assert.ok(probes.length>0);assert.ok(probes.every(p=>p==='cpu'));
    Object.assign(audit,{project_sha256:hash(projectBytes),result_json_sha256:hash(rawBytes),completed_code_zip_sha256:hash(zip),screenshot_sha256:screenshot?hash(await fs.readFile(screenshot)):undefined,
      requested_targets:[...new Set(probes)],actual_device:data.metadata.actual_device,solver_wall_s:data.metadata.timings.synchronized_solver_wall_s,
      native_config:data.metadata.config,samples:observables,cutoff_um:data.samples[1].wavelength_um,cutoff_reason:data.samples[1].reason,order_rows_checked:rows,
      weak_phase_rows_masked:weak,evanescent_rows:evanescent,field_shape:[f.depth_um.length,f.x_um.length],field_wavelength_um:f.wavelength_um,native_spatial_probes:checks,
      checks:['explicit target','edit geometry and compile fill fraction','invalid wavelengths','geometry admission after edit and undo','save and reopen','project export','completed export','all complex coefficients, signed phases, power and masks','physical field and permittivity probes','390 and 1440 px viewports']});
    if(receiptPath)await fs.writeFile(receiptPath,JSON.stringify(audit,null,2)+'\n');console.log(JSON.stringify({job,rows,weak,evanescent,field:audit.field_shape,timings:data.metadata.timings}));
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
