/** Check all four input/output selections against measured independent GPU evidence. */
const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const {chromium}=require('playwright');
const complex=v=>v[0].toPrecision(5)+(v[1]<0?' − ':' + ')+Math.abs(v[1]).toPrecision(5)+'i';

async function checkMesh(page,panel,q,resolution){
  await panel.getByRole('region',{name:'Matched GPU and Meep measurements'}).waitFor();
  for (const src of q.ports)for(const out of q.ports){
    await panel.getByLabel('GPU benchmark input').selectOption(src.name);
    await panel.getByLabel('GPU benchmark output').selectOption(out.name);
    const rows=q.samples.filter(r=>r.incoming===src.name&&r.outgoing===out.name);
    assert.equal(rows.length,3);
    assert.deepEqual(await panel.locator('[data-gpu-s]').allTextContents(),rows.map(r=>complex(r.fdtdx)));
    assert.deepEqual(await panel.locator('[data-gpu-phase]').allTextContents(),rows.map(r=>r.reported_phase_difference_rad===null?'Withheld':r.reported_phase_difference_rad.toFixed(5)));
  }
  const balance=panel.getByRole('region',{name:'Measured port power balance'});
  const shown=await balance.locator('tbody tr td:nth-child(2)').allTextContents();
  assert.deepEqual(shown,q.net_flux.rows.filter(r=>r.input===q.ports.at(-1).name).map(r=>r.sum_guided.toFixed(5)));
  if(resolution===20){
    const mesh=panel.getByRole('region',{name:'Within-solver mesh sensitivity'});
    const subset=q.samples.filter(r=>r.incoming===q.ports.at(-1).name&&r.outgoing===q.ports.at(-1).name);
    assert.deepEqual(await mesh.locator('tbody tr td:nth-child(2)').allTextContents(),subset.map(r=>r.gpu_mesh.complex_difference.toPrecision(5)));
    const relative=panel.getByRole('region',{name:'Relative phase between guided outputs'});
    const compared=q.relative_outputs.rows.filter(r=>r.incoming===q.ports.at(-1).name);
    assert.deepEqual(await relative.locator('tbody tr td:nth-child(4)').allTextContents(),compared.map(r=>r.wrapped_changes_rad.cross_r20===null?'Withheld':r.wrapped_changes_rad.cross_r20.toFixed(5)));
  }
  const fieldPanel=panel.getByRole('region',{name:'Measured transverse port field'});
  const cut=q.field_cuts.rows.find(r=>r.incoming===q.ports.at(-1).name&&r.outgoing===q.ports.at(-1).name);
  for(const band of [0,1,2]){
    await fieldPanel.getByLabel('Field wavelength').selectOption(String(band));
    for(const [key,index] of [['Home',0],['End',cut.y_um.length-1]]){
      const inspect=fieldPanel.getByLabel('Inspect field sample');
      await inspect.focus();await page.keyboard.press(key);
      const value=cut.Ey_relative[band][index];
      assert.equal(await fieldPanel.locator('[data-port-field-sample]').textContent(),'y '+cut.y_um[index].toFixed(5)+' µm · Re '+value[0].toPrecision(6)+' · Im '+value[1].toPrecision(6));
    }
    for(const part of ['real','imaginary']){
      const points=await fieldPanel.locator('polyline[data-field-curve="'+part+'"]').getAttribute('points');
      assert.equal(points.split(' ').length,cut.y_um.length);
    }
  }
  const [download]=await Promise.all([page.waitForEvent('download'),panel.getByRole('link').click()]);
  const b=await fs.readFile(await download.path());
  const members=['design.gds','hierarchy-fdtdx-gpu.json','replay.py','replay.ipynb','environment-fdtdx-cuda12-linux-64.lock','hierarchy-port-flux-r'+resolution+'.json'];
  if(resolution===20)members.push('hierarchy-fdtdx-refinement.json','refine_fdtdx_hierarchy.py');
  for(const name of members)assert.ok(b.includes(Buffer.from(name)));
  return {resolution,matched_native_samples:48,field_wavelengths:3,selected_complex_field_samples:6,withheld_phases:q.samples.filter(r=>r.reported_phase_difference_rad===null).length,
    download:download.suggestedFilename(),archive_bytes:b.length,mask_sha256:q.mask.mask_sha256};
}

async function main(){
  const [origin,output]=process.argv.slice(2);assert.equal(new URL(origin).hostname,'127.0.0.1');
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||'chrome'});
  const tested=[];
  try{
    for (const viewport of [{width:1440,height:900},{width:390,height:844}]){
      const page=await browser.newPage({viewport,acceptDownloads:true});
      const errors=[],jobs=[],external=[];page.on('pageerror',e=>errors.push(e.message));
      page.on('request',r=>{if(r.method()==='POST'&&/\/jobs(?:$|\?)/.test(r.url()))jobs.push(r.url());
        if(/^https?:/.test(r.url())&&new URL(r.url()).origin!==origin)external.push(r.url());});
      await page.goto(origin);await page.getByLabel('Project name',{exact:true}).fill('Independent mask evidence');
      for(const name of ['Create project','Studies & results','Measured optical circuit','Hierarchical circuit'])
        await page.getByRole('button',{name,exact:true}).click();
      const panel=page.locator('details[aria-label="Independent GPU hierarchy evidence"]');
      await panel.locator(':scope > summary').focus();await page.keyboard.press('Enter');
      const response=await page.request.get(origin+'/api/hierarchy/example/fdtdx');assert.ok(response.ok());
      const coarse=await response.json();const meshes=[];
      for(const resolution of coarse.available_meshes){
        let q=coarse;
        if(resolution!==16){
          await panel.getByLabel('GPU benchmark mesh').selectOption(String(resolution));
          await panel.getByRole('region',{name:'Within-solver mesh sensitivity'}).waitFor();
          const finer=await page.request.get(origin+'/api/hierarchy/example/fdtdx?resolution='+resolution);assert.ok(finer.ok());
          q=await finer.json();
        }
        assert.equal(q.samples.length,48);meshes.push(await checkMesh(page,panel,q,resolution));
      }
      assert.deepEqual(errors,[]);assert.deepEqual(jobs,[]);assert.deepEqual(external,[]);
      const fits=await panel.evaluate(el=>{const box=el.getBoundingClientRect();return [...el.querySelectorAll('select')].every(x=>x.getBoundingClientRect().right<=box.right+1);});
      assert.ok(fits);tested.push({viewport,meshes,controls_fit:fits,errors,external,native_jobs_launched:jobs.length});
      await page.close();
    }
  }finally{await browser.close();}
  await fs.writeFile(output,JSON.stringify({views:tested},null,2)+'\n');
}
main().catch(e=>{console.error(e);process.exitCode=1;});
