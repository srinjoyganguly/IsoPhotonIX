/** Check both true PEC-wall port excitations, editable geometry, unavailable phase and native fields in installed Studio. */
const assert=require('node:assert/strict'),fs=require('node:fs/promises'),crypto=require('node:crypto');
const {chromium}=require('playwright');
const sha=data=>crypto.createHash('sha256').update(data).digest('hex');
async function main(){
  const [origin,folder,screenshot,receipt]=process.argv.slice(2);
  assert(['127.0.0.1','localhost','[::1]'].includes(new URL(origin).hostname));
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
  const audit={schema:'isophotonix-planar-eme-installed-studio-v1',procedure:'scripts/check_planar_eme_studio.cjs',cases:[]};
  try{
    const page=await browser.newPage({viewport:{width:1440,height:1000},acceptDownloads:true}),errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    const button=name=>page.getByRole('button',{name,exact:true}),combo=name=>page.getByRole('combobox',{name,exact:true}),label=name=>page.getByLabel(name,{exact:true});
    const download=async el=>{const [file]=await Promise.all([page.waitForEvent('download'),el.click()]);return fs.readFile(await file.path());};
    for(const [kind,modes] of [['eme',24],['emeTaper',24],['eme',4]]){
      const test=kind==='emeTaper'?'taper':modes===4?'incomplete-basis':'step';
      const name='Modal validation · '+test;await page.goto(origin);await label('Project name').fill(name);
      await combo('Starting geometry').selectOption(kind);await button('Create project').click();
      await page.locator('.geometry-3d-host canvas').waitFor();await button('Studies & results').click();
      assert.equal(await combo('Execution target').inputValue(),'');assert(await button('Add study').isDisabled());
      await combo('Execution target').selectOption('cpu');await label('Right reference plane x (µm)').fill('-2');
      await page.getByRole('alert').filter({hasText:'Order the two reference planes'}).waitFor();assert(await button('Add study').isDisabled());
      await label('Right reference plane x (µm)').fill('1');await label('Retained modes per section').fill(String(modes));
      await label('Physical mode-matching geometry').waitFor();await button('Add study').click();await button('Run mode-matching study').waitFor();
      const bytes=await download(button('Save project file')),project=JSON.parse(bytes),settings=project.studies[0].settings;
      assert.equal(settings.mode_count,modes);assert.equal(settings.device,'cpu');assert.equal(settings.section_object_ids.length,kind==='emeTaper'?10:2);
      if(test==='step'){
        const source=await download(button('Export Python + notebook'));assert(source.toString('latin1').includes('study.ipynb'));
        await button('‹ Projects').click();await page.locator('.studio-recent button').filter({hasText:name}).first().click();await button('Studies & results').click();
        assert.deepEqual(JSON.parse(await download(button('Save project file'))),project);
        await button('Design').click();await page.locator('.geo-object-select').filter({hasText:'Section 1'}).first().click();
        await label('Size X').fill('3.9');await label('Size X').press('Enter');await button('Studies & results').click();
        await page.getByRole('alert').filter({hasText:'faces must touch'}).waitFor();assert(await button('Run mode-matching study').isDisabled());
        await button('Design').click();await button('Undo').click();await button('Studies & results').click();await label('Physical mode-matching geometry').waitFor();
      }
      const submitted=page.waitForResponse(r=>r.request().method()==='POST'&&r.url().endsWith('/jobs'));
      await button('Run mode-matching study').click();const reply=await submitted;assert(reply.ok(),await reply.text());const job=(await reply.json()).id;
      await page.getByText('Run status · completed',{exact:true}).waitFor({timeout:90000});
      const panel=label('Bilateral mode-matching results');await panel.waitFor();
      const baseline=await (await page.request.get(origin+'/api/jobs/'+job+'/eme')).json();
      assert.equal(baseline.rows.length,3);assert(baseline.rows.every(r=>r.valid===(modes===24)));
      const rows=panel.getByRole('table',{name:'Outgoing row, incident column · unit input power'}).locator('tbody tr');
      for(const prop of ['power','phase','real','imag']){
        await combo('Scattering quantity').selectOption(prop);
        for(let k=0;k<3;k++)for(const [column,out,inc] of [[2,0,0],[3,1,0],[4,0,1],[5,1,1]]){
          const d=baseline.rows[k],raw=prop==='phase'?(d.phase_valid[out][inc]?Math.atan2(d.s_imag[out][inc],d.s_real[out][inc]):null):d[prop==='real'?'s_real':prop==='imag'?'s_imag':'power'][out][inc];
          assert.equal(await rows.nth(k).locator('td').nth(column).innerText(),raw===null?'Masked':String(Number(raw.toPrecision(6))));
        }
      }
      const probes=[];
      if(modes===4){
        await panel.getByRole('status').filter({hasText:'Field masked'}).waitFor();
        assert.equal(await panel.getByRole('img').count(),0);
        assert(baseline.rows.every(r=>r.reasons.some(t=>t.includes('omits propagating'))));
      }else{
        await panel.locator('summary').click();await combo('Diagnostic wavelength').selectOption('1');
        assert((await panel.getByText('Open channels in successive sections:',{exact:false}).innerText()).includes(baseline.rows[1].open_counts.join(', ')));
        await panel.locator('summary').click();
        for(const port of [0,1])for(const component of ['Ez','Hx','Hy']){
          await combo('Incident port').selectOption(String(port));await combo('Field component').selectOption(component);
          const d=await (await page.request.get(origin+'/api/jobs/'+job+'/eme?port='+port+'&component='+component)).json();
          for(const part of ['real','imag','epsilon']){
            await combo('Map quantity').selectOption(part);
            const a=part==='epsilon'?d.field.epsilon_interior:d.field[part];const x=Math.floor(a[0].length*.63),y=Math.floor(a.length*.55);
            await label('Modal x sample').fill(String(x));await label('Modal y sample').fill(String(y));
            await page.waitForFunction(v=>Number(document.querySelector('output[aria-label="Modal field sample"]')?.dataset.value)===v,a[y][x]);
            probes.push({port,component,part,indices:[x,y],value:a[y][x]});
          }
        }
        await combo('Scattering quantity').selectOption('power');await combo('Incident port').selectOption('0');await combo('Field component').selectOption('Ez');
        await combo('Map quantity').selectOption('real');await panel.getByRole('img').waitFor();
        await page.setViewportSize({width:390,height:844});const rect=await panel.boundingBox();assert(rect.x>=-1&&rect.x+rect.width<=391);
        await page.setViewportSize({width:1440,height:1000});if(screenshot&&test==='taper')await panel.screenshot({path:screenshot});
      }
      const code=await download(page.getByRole('link',{name:'Download run Python + notebook',exact:true}));
      assert(code.toString('latin1').includes('reference/arrays.npz'));if(folder)await fs.writeFile(folder+'/'+test+'.zip',code);
      audit.cases.push({case:test,job,project_sha256:sha(bytes),registered_native_export_sha256:sha(code),probes,
        valid:baseline.rows.map(r=>r.valid),reasons:baseline.rows.map(r=>r.reasons),field_wavelength_index:baseline.field_wavelength_index});
      await button('‹ Projects').click();
    }
    assert.deepEqual(errors,[]);audit.checks=['explicit CPU','reference plane order and section adjacency','GUI geometry edit then undo','save and reopen','design and completed code exports','both physical launches','all four complex S entries and phase masks','missing open modes','real and imaginary Ez, Hx, Hy and sampled permittivity','390 and 1440 px'];
    if(screenshot)audit.screenshot_sha256=sha(await fs.readFile(screenshot));if(receipt)await fs.writeFile(receipt,JSON.stringify(audit,null,2)+String.fromCharCode(10));
    console.log(JSON.stringify(audit.cases.map(c=>[c.case,c.job,c.valid])));
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
