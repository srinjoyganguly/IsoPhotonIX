/** Exercise saved physical sources, two modal planes, explicit target and native field readout. */
const fs=require('node:fs/promises'), crypto=require('node:crypto'), assert=require('node:assert/strict');
const {chromium}=require('playwright');
async function main(){
  const [origin,fixture,receipt,sourceSign="1",probeMode="none"]=process.argv.slice(2);
  assert(["1","-1"].includes(sourceSign));
  assert(["none","point-fields"].includes(probeMode));
  assert(['localhost','127.0.0.1'].includes(new URL(origin).hostname));
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
  try{
    const page=await browser.newPage({viewport:{width:1440,height:1000},acceptDownloads:true});
    const errors=[],remote=[];
    page.on('pageerror',e=>errors.push(e.message));
    page.on('request',r=>{if(/^https?:/.test(r.url())&&new URL(r.url()).origin!==origin)remote.push(new URL(r.url()).hostname);});
    const btn=name=>page.getByRole('button',{name,exact:true});
    await page.goto(origin);
    await page.getByLabel('Open project file',{exact:true}).setInputFiles({name:'finite-guide.json',mimeType:'application/json',buffer:await fs.readFile(fixture)});
    await btn('Studies & results').click();await btn('Edit study').click();
    await page.getByRole('combobox',{name:/^Excitation and readout/}).selectOption('custom');
    assert.equal(await page.getByRole('combobox',{name:/^Execution target/}).inputValue(),'meep/cpu');
    await btn('Add source').click();
    assert.equal(await page.getByRole('combobox',{name:/^Electric component/}).inputValue(),'Ey');
    await btn('Remove source 2').click();
    await page.getByLabel('Signed amplitude',{exact:true}).fill(sourceSign);
    await page.getByLabel('Measured bands (1–4, comma-separated)',{exact:true}).fill('1');
    await page.getByLabel('Measured bands (1–4, comma-separated)',{exact:true}).fill('1, 2');
    await page.getByLabel('Monitor X positions (µm, comma-separated)',{exact:true}).fill('-0.5, 0.5');
    const points=[[-.5,.09,.05],[.52,-.13,.11]];
    if(probeMode==='point-fields'){
      await btn('Add field probe').click();await btn('Remove field probe 1').click();
      for(let i=0;i<points.length;i++){
        await btn('Add field probe').click();
        for(const [j,a] of ['X','Y','Z'].entries()){
          await page.getByLabel('Probe '+(i+1)+' '+a+' (µm)',{exact:true}).fill(String(points[i][j]));
        }
      }
    }
    await btn('Apply settings').click();
    const download=page.waitForEvent('download');await btn('Save project file').click();
    const proj=JSON.parse(await fs.readFile(await (await download).path()));
    const e=proj.studies[0].settings.experiment;
    assert.deepEqual(e.bands,[1,2]);assert.deepEqual(e.monitor_x_um,[-.5,.5]);assert.equal(e.sources.length,1);assert.equal(e.sources[0].amplitude,Number(sourceSign));
    if(probeMode==='point-fields')assert.deepEqual(e.field_probes_um.map(p=>[p.x_um,p.y_um,p.z_um]),points);
    const worker=page.waitForResponse(r=>r.request().method()==='POST'&&r.url().endsWith('/jobs')&&r.ok(),{timeout:60000});
    await btn('Run native waveguide study').click();const response=await worker;const payload=await response.json();
    await page.getByRole('heading',{name:'Directional modal powers',exact:true}).waitFor({timeout:420000});
    const table=page.locator('section').filter({has:page.getByRole('heading',{name:'Directional modal powers',exact:true})}).last();
    assert.equal(await table.locator('tbody tr').count(),8);
    const vals=await table.locator('tbody tr').allTextContents();
    const pointChecks=[];
    if(probeMode==='point-fields'){
      const probes=page.locator('section').filter({has:page.getByRole('heading',{name:'Measured point fields',exact:true})}).last();
      await probes.waitFor();assert.equal(await probes.locator(':scope > details > table > tbody > tr').count(),12);
      for(let i=0;i<2;i++){
        const card=probes.locator(':scope > details').nth(i);
        assert((await card.locator(':scope > summary').textContent()).includes(points[i].join(', ')));
        await card.getByRole('combobox',{name:'Trace component'}).selectOption('5');
        assert.equal(await card.getByRole('img',{name:'Measured Hz signed time envelope'}).count(),1);
        assert((await card.textContent()).includes('comparison passed'));
        pointChecks.push(await card.locator(':scope > table > tbody').innerText());
      }
    }
    assert.equal(errors.length,0);assert.equal(remote.length,0);
    await fs.writeFile(receipt,JSON.stringify({procedure:'scripts/check_configurable_guide_studio.cjs',project_settings_round_trip:true,
      native_job:payload.id||payload.job_id,planes:e.monitor_x_um,source_count:e.sources.length,signed_amplitude:e.sources[0].amplitude,bands:e.bands,
      ...(pointChecks.length?{point_coordinates:points,point_rows_sha256:pointChecks.map(v=>crypto.createHash('sha256').update(v).digest('hex')),point_field_rows:12}:{}),
      actual_rendered_rows:vals,row_sha256:crypto.createHash('sha256').update(vals.join('\n')).digest('hex'),page_errors:errors,external_requests:remote},null,2)+'\n');
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
