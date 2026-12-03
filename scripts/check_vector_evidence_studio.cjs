/** Verify visible signed-port and modal comparisons and their offline evidence in real Chromium. */
const assert=require('node:assert/strict');
const {createHash}=require('node:crypto');
const fs=require('node:fs/promises');
const {inflateRawSync}=require('node:zlib');
const {chromium}=require('playwright');

function archiveEntries(bytes){
  const entries=new Map();
  let offset=0;
  while (bytes.readUInt32LE(offset)===0x04034b50) {
    const flags=bytes.readUInt16LE(offset+6),method=bytes.readUInt16LE(offset+8);
    assert.equal(flags&0x8,0,'The in-memory Python archive specifies entry sizes in its local headers');
    const size=bytes.readUInt32LE(offset+18),nameLength=bytes.readUInt16LE(offset+26),extraLength=bytes.readUInt16LE(offset+28);
    const name=bytes.subarray(offset+30,offset+30+nameLength).toString();
    const start=offset+30+nameLength+extraLength,data=bytes.subarray(start,start+size);
    assert.ok(!entries.has(name));assert.ok(method===0||method===8);
    entries.set(name,method===8?inflateRawSync(data):data);
    offset=start+size;
  }
  assert.equal(bytes.readUInt32LE(offset),0x02014b50);
  return entries;
}

async function main(){
  const [origin,output]=process.argv.slice(2);
  assert.equal(new URL(origin).hostname,'127.0.0.1');
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||'chrome'});
  const views=[];
  let hashes;
  try {
    for (const viewport of [{width:1440,height:900},{width:390,height:844}]){
      const page=await browser.newPage({viewport,acceptDownloads:true});
      const errors=[],launches=[],external=[];
      page.on('pageerror',error=>errors.push(error.message));
      page.on('request',request=>{
        if(request.method()==='POST'&&/\/jobs(?:\?|$)/.test(request.url()))launches.push(request.url());
        if(/^https?:/.test(request.url())&&new URL(request.url()).origin!==origin)external.push(request.url());
      });
      await page.goto(origin);
      await page.getByLabel('Project name',{exact:true}).fill('Measured open guide');
      await page.getByRole('combobox',{name:'Starting geometry',exact:true}).selectOption('vectorEme');
      await page.getByRole('button',{name:'Create project',exact:true}).click();
      await page.getByRole('button',{name:'Studies & results',exact:true}).click();
      const panel=page.locator('details[aria-label="Independent waveguide evidence"]').first();
      await panel.locator(':scope > summary').focus();await page.keyboard.press('Enter');
      const response=await page.request.get(origin+'/api/modes/vector-eme/benchmarks');assert.ok(response.ok());
      const report=await response.json(),tested=[];
      await panel.getByRole('region',{name:'Periodic step measurements'}).waitFor();
      for(const pol of ['TE','TM']){
        await panel.getByLabel('Step polarization').selectOption(pol);
        for(const geometry of ['Prism and block','Matched material']){
          await panel.getByLabel('Meep geometry').selectOption(geometry);
          const expected=report.periodic.filter(r=>r.pol===pol&&r.geometry===geometry);
          assert.deepEqual(await panel.locator('[data-step-mpb]').allTextContents(),expected.map(r=>r.mpb_R.toExponential(3)));
          tested.push({pol,geometry,rows:expected.length});
        }
        const apertures=report.open.filter(r=>r.pol===pol).flatMap(r=>r.apertures.map(a=>a.mpb_R.toExponential(3)));
        assert.deepEqual(await panel.locator('[data-open-r]').allTextContents(),apertures);
      }
      const guideChecks=[];
      for(const method of [...new Set(report.tidy.map(r=>r.method))]){
        await panel.getByLabel('Mode selection').selectOption(method);
        const expected=report.tidy.filter(r=>r.method===method).map(r=>r.identity===null?'—':r.identity.toFixed(4));
        assert.deepEqual(await panel.locator('[data-field-overlap]').allTextContents(),expected);
        const identities=report.tidy.filter(r=>r.method===method).map(r=>r.field_status);
        assert.deepEqual(await panel.locator('[data-field-status]').allTextContents(),identities);
        const attenuation=report.tidy.filter(r=>r.method===method).map(r=>r.mode_assigned_alpha_per_um===null?r.field_status:r.mode_assigned_alpha_per_um.toFixed(7));
        assert.deepEqual(await panel.locator('[data-mode-attenuation]').allTextContents(),attenuation);
        guideChecks.push({method,field_overlaps:expected,field_status:identities,mode_assigned_attenuation:attenuation});
      }
      if(report.cluster_modes?.length){
        await panel.getByLabel('Mode selection').selectOption('Field tracking');
        const detail=panel.locator('details').filter({has:page.getByText('Could a different combination of the four fields recover the guide mode?',{exact:true})});
        await detail.locator(':scope > summary').click();
        assert.deepEqual(await detail.locator('[data-field-bound]').allTextContents(),report.cluster_modes.map(r=>r.upper_bound.toFixed(6)));
      }
      let weakPortChecks=[];
      if(report.weak_modes?.length){
        const disclosure=panel.locator('summary').filter({hasText:'Independent near-cutoff port identification'});
        await disclosure.focus();await page.keyboard.press('Enter');
        const weak=panel.getByRole('region',{name:'Measured near-cutoff port fields'});
        assert.deepEqual(await weak.locator('[data-weak-overlap]').allTextContents(),report.weak_modes.map(r=>r.EH_overlap.toFixed(6)));
        assert.equal(await weak.getByRole('cell',{name:'Withheld',exact:true}).count(),report.weak_modes.filter(r=>r.scattering_phase_status==='Withheld').length);
        weakPortChecks=report.weak_modes.map(r=>({width_um:r.width_um,window_um:r.window_um,EH_overlap:r.EH_overlap,phase:r.scattering_phase_status}));
      }
      const radiationChecks=[];
      if(report.radiation?.length){
        await panel.locator('summary').filter({hasText:'Radiation basis and third-mode continuity'}).click();
        const radiation=panel.getByRole('region',{name:'Measured radiation basis convergence'});
        const expected=report.radiation.map(r=>r.third_left===null?'—':(100*r.third_left).toFixed(2)+'%');
        assert.deepEqual(await radiation.locator('[data-radiation-left]').allTextContents(),expected);
        radiationChecks.push(...report.radiation.map(r=>({window_um:r.window_um,auxiliary:r.auxiliary,status:r.status})));
      }
      if(report.third_launch?.length){
        await panel.locator('summary').filter({hasText:'Independent Meep source and propagation checks'}).click();
        const native=panel.getByRole('region',{name:'Independent guided source admission'});
        assert.deepEqual(await native.locator('[data-native-launch]').allTextContents(),report.third_launch.map(r=>r.admitted?'Admitted':'Withheld'));
      }
      if(report.source_mesh?.length){
        await panel.locator('summary').filter({hasText:'Native source mesh and aperture'}).click();
        const rows=panel.getByRole('region',{name:'Measured native source cutoff'}).locator('[data-light-line-difference]');
        assert.deepEqual(await rows.allTextContents(),report.source_mesh.map(r=>r.light_line_surplus.toFixed(6)));
      }
      if(report.refined_weak?.straights.length){
        await panel.locator('summary').filter({hasText:'Matched 3D third-mode step at 32 cells/µm'}).click();
        const refined=report.refined_weak;
        assert.deepEqual(await panel.locator('[data-fine-through]').allTextContents(),refined.straights.map(r=>(100*r.through_power).toFixed(2)+'%'));
        assert.deepEqual(await panel.locator('[data-fine-continuity]').allTextContents(),refined.junction.map(r=>(100*r.continuity).toFixed(2)+'%'));
        assert.deepEqual(await panel.locator('[data-fine-scattering]').allTextContents(),refined.scattering.map(r=>r.qualified?'Passed':'Withheld'));
        if(refined.sector_radiation?.length){
          await panel.locator('summary').filter({hasText:'Additional measured modes with the weak port symmetry'}).click();
          assert.deepEqual(await panel.locator('[data-targeted-residual]').allTextContents(),refined.sector_radiation.map(r=>r.residual.map(x=>(100*x).toFixed(2)+'%').join(' / ')));
        }
        if(refined.reciprocity?.length){
          await panel.locator('summary').filter({hasText:'Forward and reverse transmission in reciprocal port units'}).click();
          assert.deepEqual(await panel.locator('[data-reciprocal-residual]').allTextContents(),refined.reciprocity.map(r=>r.weighted_relative_difference.toExponential(3)));
        }
        if(refined.lower_bounds?.length){
          await panel.locator('summary').filter({hasText:'Smallest possible field mismatch in each basis'}).click();
          assert.deepEqual(await panel.locator('[data-basis-lower-left]').allTextContents(),refined.lower_bounds.map(r=>(100*r.bounds[0]).toFixed(2)+'%'));
        }
      }
      const link=panel.getByRole('link',{name:'Download measured records and offline Python / notebook review'});
      const [download]=await Promise.all([page.waitForEvent('download'),link.click()]);
      const stream=await download.createReadStream(),chunks=[];
      for await(const chunk of stream)chunks.push(chunk);
      const entries=archiveEntries(Buffer.concat(chunks));
      assert.deepEqual(JSON.parse(entries.get('summary.json')),report);
      assert.ok(entries.has('inspect_evidence.py')&&entries.has('inspect.ipynb'));
      for(const [filename,digest] of Object.entries(report.source_sha256)){
        assert.equal(createHash('sha256').update(entries.get('measurements/'+filename)).digest('hex'),digest);
      }
      const importedProjects=[];
      if(entries.has('weak-guided-port/manifest.json')){
        const manifest=JSON.parse(entries.get('weak-guided-port/manifest.json'));
        assert.deepEqual(Object.keys(manifest).sort(),['numerical-sources.json.gz','open-r24.json','recovered-r20.json','replay.ipynb','replay.py']);
        for (const [name,hash] of Object.entries(manifest)){
          assert.equal(createHash('sha256').update(entries.get('weak-guided-port/'+name)).digest('hex'),hash);
        }
        for(const name of ['open-r24.json','recovered-r20.json']){
          const content=entries.get('weak-guided-port/'+name);
          const original=JSON.parse(content);
          const imported=await browser.newPage({viewport});
          try{
            imported.on('pageerror',error=>errors.push(error.message));
            imported.on('request',request=>{
              if(request.method()==='POST'&&/\/jobs(?:\?|$)/.test(request.url()))launches.push(request.url());
              if(/^https?:/.test(request.url())&&new URL(request.url()).origin!==origin)external.push(request.url());
            });
            await imported.goto(origin);
            const [validation]=await Promise.all([
              imported.waitForResponse(r=>new URL(r.url()).pathname==='/api/projects/validate'&&r.request().method()==='POST'),
              imported.getByLabel('Open project file',{exact:true}).setInputFiles({name,mimeType:'application/json',buffer:content})
            ]);
            assert.ok(validation.ok());
            const accepted=await validation.json();
            assert.deepEqual(accepted.geometry,original.geometry);
            for(const [key,value] of Object.entries(original.studies[0].settings)){
              assert.deepEqual(accepted.studies[0].settings[key],value);
            }
            await imported.locator('.geometry-3d-host canvas').waitFor();
            await imported.getByRole('button',{name:'Studies & results',exact:true}).click();
            await imported.getByRole('button',{name:'Edit study',exact:true}).click();
            const saved=original.studies[0].settings;
            assert.equal(Number(await imported.getByLabel('Transverse cells per µm',{exact:true}).inputValue()),saved.resolution);
            assert.equal(Number(await imported.getByLabel('Excitable modes per end',{exact:true}).inputValue()),saved.mode_count);
            assert.equal(Number(await imported.getByLabel('Absorbing layer thickness (µm, zero for periodic edges)',{exact:true}).inputValue()),saved.pml_um);
            importedProjects.push({name,mesh:saved.resolution,modes:saved.mode_count,absorber_um:saved.pml_um,solids:accepted.geometry.objects.length});
          }finally{await imported.close();}
        }
      }
      hashes=report.source_sha256;
      const layout=await panel.evaluate(el=>{
        const b=el.getBoundingClientRect();
        return {panel_width_px:Math.round(b.width),viewport_width_px:document.documentElement.clientWidth,
          controls_fit:[...el.querySelectorAll('select')].every(c=>c.getBoundingClientRect().right<=b.right+1),
          horizontal_tables:[...el.querySelectorAll('.vector-evidence-table')].filter(t=>t.scrollWidth>t.clientWidth+1).length};
      });
      assert.ok(layout.controls_fit);assert.deepEqual(errors,[]);assert.deepEqual(launches,[]);assert.deepEqual(external,[]);
      views.push({viewport,layout,tested,guideChecks,clusterBounds:report.cluster_modes,weakPortChecks,radiationChecks,nativeSourceChecks:report.third_launch??[],sourceMeshRows:report.source_mesh?.length??0,refinedWeak:report.refined_weak,portableGeometries:importedProjects,open_mesh_rows:report.open.length,archive_members:entries.size,
                 downloaded:download.suggestedFilename(),native_jobs_submitted:launches.length,page_errors:errors});
      await page.close();
    }
  } finally {await browser.close();}
  await fs.writeFile(output,JSON.stringify({source_sha256:hashes,views},null,2)+'\n');
}
main().catch(error=>{console.error(error);process.exitCode=1;});
