/** Exercise editable guided propagation, rejected native projections and replay exports in the installed Studio. */
const assert=require('node:assert/strict'),fs=require('node:fs/promises'),crypto=require('node:crypto');
const {chromium}=require('playwright');
const digest=data=>crypto.createHash('sha256').update(data).digest('hex');
async function main(){
  const [origin,folder,screenshot,receipt]=process.argv.slice(2);
  assert(['127.0.0.1','localhost','[::1]'].includes(new URL(origin).hostname));
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
  const audit={schema:'isophotonix-planar-pulse-installed-studio-v1',procedure:'scripts/check_beamz_planar_studio.cjs',cases:[]};
  try{
    const page=await browser.newPage({viewport:{width:1440,height:1000},acceptDownloads:true});const errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    const button=name=>page.getByRole('button',{name,exact:true}),combo=name=>page.getByRole('combobox',{name,exact:true}),label=name=>page.getByLabel(name,{exact:true});
    const download=async el=>{const [d]=await Promise.all([page.waitForEvent('download'),el.click()]);return fs.readFile(await d.path());};
    await page.goto(origin);await label('Project name').fill('Guided pulse and scattering');await combo('Starting geometry').selectOption('beamz');
    await button('Create project').click();await page.locator('.geometry-3d-host canvas').waitFor();await button('Studies & results').click();
    assert.equal(await combo('Execution target').inputValue(),'');assert(await button('Add study').isDisabled());
    await combo('Execution target').selectOption('cpu');await label('Launch x (µm)').fill('-1');
    await page.getByRole('alert').filter({hasText:'three cells between'}).waitFor();assert(await button('Add study').isDisabled());
    await label('Launch x (µm)').fill('-2.5');await label('Planar propagation geometry check').waitFor();
    await button('Add study').click();await button('Run planar pulse study').waitFor();
    const design=JSON.parse(await download(button('Save project file')));assert.equal(design.studies[0].settings.device,'cpu');
    assert.equal(design.studies[0].settings.input_core_object_id,'launch');assert.equal(design.studies[0].settings.output_core_object_id,'receive');
    const starterCode=await download(button('Export Python + notebook'));assert(starterCode.toString('latin1').includes('study.ipynb'));
    await button('‹ Projects').click();await page.locator('.studio-recent button').filter({hasText:design.name}).first().click();await button('Studies & results').click();
    assert.deepEqual(JSON.parse(await download(button('Save project file'))),design);
    await button('Design').click();await page.locator('.geo-object-select').filter({hasText:'Input strip'}).click();await label('Size X').fill('3.5');
    await label('Size X').press('Enter');await button('Studies & results').click();
    await page.getByRole('alert').filter({hasText:'outer x domain face'}).waitFor();assert(await button('Run planar pulse study').isDisabled());
    await button('Design').click();await button('Undo').click();await button('Studies & results').click();await label('Planar propagation geometry check').waitFor();
    for(const gap of [.125,.375]){
      if(gap===.375){
        await button('Design').click();
        const reach=4-gap/2;
        for(const [name,sign] of [['Input strip',-1],['Output strip',1]]){
          await page.locator('.geo-object-select').filter({hasText:name}).click();await label('Size X').fill(String(reach));await label('Size X').press('Enter');
          await label('Position X').fill(String(sign*(4-reach/2)));await label('Position X').press('Enter');
        }
        await button('Studies & results').click();await label('Planar propagation geometry check').waitFor();
      }
      const bytes=await download(button('Save project file')),p=JSON.parse(bytes),[left,right]=p.geometry.objects;
      assert.equal(right.position.x-right.size.x/2-(left.position.x+left.size.x/2),gap);
      const pending=page.waitForResponse(r=>r.request().method()==='POST'&&r.url().endsWith('/jobs'));
      await button('Run planar pulse study').click();const submitted=await pending;assert(submitted.ok(),await submitted.text());const job=(await submitted.json()).id;
      const read=()=>page.request.get(origin+'/api/jobs/'+job+'/beamz-planar?frame=1');
      await page.getByText('Run status · completed',{exact:true}).waitFor({timeout:170000});
      const result=label('Planar pulse results');await result.waitFor();
      const api=await read();assert(api.ok(),await api.text());const d=await api.json();assert.equal(d.rows.length,3);
      const valid=gap===.125;assert(d.rows.every(x=>x.valid===valid));
      const summary=result.getByRole('table',{name:'Fundamental guided power and signed phase'});
      const rows=summary.locator('tbody tr');assert.equal(await rows.count(),3);
      for(let k=0;k<3;k++){
        const td=rows.nth(k).locator('td'),r=d.rows[k];assert.equal(await td.nth(1).innerText(),valid?'Qualified':r.reasons.join(' · '));
        assert.equal(Number(await td.nth(2).innerText()),Number(r.T.toPrecision(6)));
        assert.equal(await td.nth(5).innerText(),r.r_phase_rad===null?'Masked':String(Number(r.r_phase_rad.toPrecision(6))));
      }
      await result.locator('summary').click();const complex=result.locator('details tbody tr');assert.equal(await complex.count(),3);
      for(let k=0;k<3;k++)for(const [col,key] of [[1,'t_real'],[2,'t_imag'],[3,'r_real'],[4,'r_imag']])
        assert.equal(Number(await complex.nth(k).locator('td').nth(col).innerText()),Number(d.rows[k][key].toPrecision(6)));
      await result.locator('summary').click();
      const probes=[];
      for(const frame of [2,6])for(const quantity of ['ez','epsilon']){
        await combo('Stored pulse snapshot').selectOption(String(frame));
        await combo('Map quantity').selectOption(quantity);
        const native=await (await page.request.get(origin+'/api/jobs/'+job+'/beamz-planar?frame='+frame)).json();
        const a=quantity==='ez'?native.field_ez:native.cell_epsilon;const x=Math.floor(a[0].length*.65),y=Math.floor(a.length*.5);
        await label('Lateral x sample').fill(String(x));await label('Transverse y sample').fill(String(y));
        await page.waitForFunction(value=>Number(document.querySelector('output[aria-label="Native planar sample"]')?.dataset.value)===value,a[y][x]);
        probes.push({frame,time_fs:native.frame_times_fs[frame],quantity,indices:[x,y],value:a[y][x]});
      }
      await combo('Stored pulse snapshot').selectOption('6');await combo('Map quantity').selectOption('ez');
      await result.getByRole('img').waitFor();await page.setViewportSize({width:390,height:844});const b=await result.boundingBox();assert(b.x>=-1&&b.x+b.width<=391);
      await page.setViewportSize({width:1440,height:1000});if(screenshot&&valid)await result.screenshot({path:screenshot});
      const bundle=await download(page.getByRole('link',{name:'Download run Python + notebook',exact:true}));
      assert(bundle.toString('latin1').includes('reference/arrays.npz'));if(folder)await fs.writeFile(folder+'/'+(valid?'cpu':'cpu-failed-gap')+'.zip',bundle);
      audit.cases.push({job_id:job,target:d.metadata.device,width_um:gap,study_sha256:digest(bytes),completed_export_sha256:digest(bundle),rows:d.rows,probes,stage_timings:d.metadata.timings});
    }
    assert.deepEqual(errors,[]);audit.checks=['explicit CPU target','invalid source spacing','physical boundary edit and undo','save and reopen','gap length edited at both terminals','true electric field and dielectric samples','retained unqualified spectrum and masked phases','signed raw complex coefficients','390 and 1440 px','design and measured-code downloads'];
    if(screenshot)audit.screenshot_sha256=digest(await fs.readFile(screenshot));if(receipt)await fs.writeFile(receipt,JSON.stringify(audit,null,2)+String.fromCharCode(10));
    console.log(JSON.stringify(audit.cases.map(s=>[s.job_id,s.width_um,s.rows.map(r=>r.valid)])));
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
