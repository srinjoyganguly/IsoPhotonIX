/** Test observable-driven study selection against real projects, original saved fields and explicit native targets. */
const fs=require('node:fs/promises'),assert=require('node:assert/strict'),{chromium}=require('playwright');
async function main(){
  const [origin,olderGuide,olderModal,storedGuideJob,receipt]=process.argv.slice(2);
  assert(['localhost','127.0.0.1','[::1]'].includes(new URL(origin).hostname));
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
  const result={procedure:'scripts/check_study_recommendation.cjs',cases:[],probes:[],errors:[]};
  try{
    const page=await browser.newPage({viewport:{width:1440,height:990}});
    page.on('pageerror',e=>result.errors.push(e.message));
    const bad=[];
    await page.route('**/api/**',r=>{
      const u=new URL(r.request().url()),probe=u.pathname.endsWith('/target')||u.pathname.endsWith('/capabilities');
      if(probe){const path=u.pathname+u.search;result.probes.push(path);
        if(u.pathname.endsWith('/capabilities')||u.searchParams.get('device')==='gpu'){bad.push(path);return r.abort();}}
      return r.continue();
    });
    const button=n=>page.getByRole('button',{name:n,exact:true}),combo=n=>page.getByRole('combobox',{name:n,exact:true});
    const get=async r=>{assert.ok(r.ok(),await r.text());return r.json();};
    const api=async(path,value)=>get(value?await page.request.post(origin+path,{data:value}):await page.request.get(origin+path));
    const doc=async(name,project)=>{await page.goto(origin);await page.getByLabel('Open project file',{exact:true}).setInputFiles({name,mimeType:'application/json',buffer:Buffer.from(JSON.stringify(project))});await page.locator('.studio-project-name').waitFor();};
    const find=async quantity=>{
      await button('Find a study').click();const start=result.probes.length;
      const req=page.waitForResponse(r=>new URL(r.url()).pathname==='/api/projects/recommend'&&r.request().method()==='POST');
      await combo('What do you want to measure?').selectOption(quantity);
      const body=await get(await req);await page.locator('.measurement-route').first().waitFor();
      assert.equal(result.probes.length,start,'measurement selection started a device probe');return body;
    };
    const save=async()=>{const [f]=await Promise.all([page.waitForEvent('download'),button('Save project file').click()]);return JSON.parse(await fs.readFile(await f.path()));};
    const panels=()=>page.locator('.measurement-route');
    let rows;
    if(!process.env.ISOPHOTONIX_SKIP_EMPTY_CASE){
    await page.goto(origin);await page.getByLabel('Project name',{exact:true}).fill('Empty measurement bench');await button('Create project').click();await button('Find a study').waitFor();
    rows=await find('guided-transfer');assert(rows.routes.every(r=>r.status==='preview-rejected'));
    await button('Return to design').click();assert.equal(await button('Design').getAttribute('aria-pressed'),'true');
    rows=await find('free-space');const angular=rows.routes[0];assert.equal(angular.status,'configure');assert.equal(angular.target,null);
    await page.setViewportSize({width:320,height:720});assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
    await panels().first().getByRole('button',{name:'Configure study'}).click();
    assert.equal(await combo('Execution target').inputValue(),'');await combo('Execution target').selectOption('cpu');
    await page.waitForFunction(()=>[...document.querySelectorAll('button')].some(b=>b.textContent==='Add study'&&!b.disabled),{}, {timeout:6000}).catch(async()=>{throw Error(JSON.stringify({alerts:await page.getByRole('alert').allTextContents(),inputs:await page.locator('.study-content input').evaluateAll(es=>es.map(e=>[e.name,e.value])),probes:result.probes}));});
    await button('Add study').click();const empty=await save();assert.deepEqual(empty.studies[0].settings.distances_um,angular.bindings.distances_um);
    const launch=page.waitForResponse(r=>r.request().method()==='POST'&&r.url().endsWith('/jobs'));
    await button('Run scalar wave study').click();const job=(await get(await launch)).id;
    await page.getByText('Run status · completed',{exact:true}).waitFor({timeout:90000});
    result.cases.push({case:'Empty scene',guided_transfer:'rejected',free_space:'ran',job,physical_distances_um:angular.bindings.distances_um});
    }else result.excluded_cases=['Empty scene'];
    await page.setViewportSize({width:1440,height:990});
    const old=JSON.parse(await fs.readFile(olderGuide));await doc('older-guide.json',old);
    rows=await find('fields');assert.equal(rows.routes[0].study_id,'guide-1');await panels().first().getByRole('button',{name:'Open saved study'}).click();
    await combo('Saved runs').selectOption(storedGuideJob);await page.getByText('Current study inputs match this saved run.',{exact:true}).waitFor();
    assert.equal((await api('/api/jobs/'+storedGuideJob+'/volume')).metadata.field_max_abs>0,true);
    result.cases.push({case:'Imported native sheet-source field',study:rows.routes[0].study_id,job:storedGuideJob,native_projection:rows.routes[0].facts});
    const legacy=await api('/api/projects/validate',JSON.parse(await fs.readFile(olderModal)));const g=legacy.geometry;
    for(const s of g.objects){if(s.id==='core')s.id='west';if(s.id==='core-right')s.id='east';}
    await doc('custom-rails.json',await api('/api/projects/new',{name:'Custom terminal bindings',geometry:g}));
    rows=await find('guided-transfer');assert.deepEqual(rows.routes[0].bindings.core_object_ids,['west','east']);
    await panels().first().getByRole('button',{name:'Configure study'}).click();
    assert.equal(await combo('Execution target').inputValue(),'');await combo('Execution target').selectOption('meep/cpu');
    await page.getByLabel('Two-port geometry check').waitFor();await button('Add study').click();const modal=await save();assert.deepEqual(modal.studies[0].settings.core_object_ids,['west','east']);
    const native=await api('/api/projects/'+modal.studies[0].id+'/config',modal);assert(native.gap_um>0);
    await button('Design').click();await page.locator('.geo-object-select').filter({hasText:'right'}).last().click();
    const width=page.getByLabel('Size Y',{exact:true});await width.fill(String(Number(await width.inputValue())*1.15));await width.press('Enter');
    const rejected=(await find('guided-transfer')).routes.find(x=>x.study_id===modal.studies[0].id);
    assert.equal(rejected.status,'saved-needs-edit');assert.match(rejected.reason,/equal width/);
    await button('Return to design').click();await button('Undo').click();const restored=(await find('guided-transfer')).routes[0];assert.equal(restored.status,'saved-admitted');
    await button('Return to design').click();const wrong=(await find('free-space')).routes[0];assert.equal(wrong.status,'preview-rejected');
    result.cases.push({case:'Edited and restored arbitrary named port rails',bindings:modal.studies[0].settings.core_object_ids,gap_um:native.gap_um,rejected_reason:rejected.reason,wrong_model:wrong.reason});
    const periodic=await api('/api/periodic/example');await doc('editable-period.json',await api('/api/projects/new',{name:'Periodic measurement',geometry:periodic.geometry}));
    rows=await find('diffraction');assert(rows.routes.every(r=>r.status==='configure'));await panels().filter({hasText:'Periodic TM diffraction'}).getByRole('button',{name:'Configure study'}).click();
    assert.equal(await combo('Plane-wave polarization').inputValue(),'periodic-tm');assert.equal(await combo('Execution target').inputValue(),'');result.cases.push({case:'Periodic cell',TM_form_selected:true,new_device_selected:false});
    for(const [url,quantity,kind] of [['/api/modes/slab/example','guided-modes','slab-modes'],['/api/electrostatics/example','capacitance','electrostatic-capacitance']]){
      const p=await api(url);await doc(kind+'.json',p);rows=await find(quantity);assert.equal(rows.routes[0].study_type,kind);assert.equal(rows.routes[0].status,'saved-admitted');
      await panels().first().getByRole('button',{name:'Open saved study'}).click();assert.equal(await button('Studies & results').getAttribute('aria-pressed'),'true');
      result.cases.push({case:kind,saved_target:rows.routes[0].target,facts:rows.routes[0].facts});
    }
    result.native_forms=[];
    for(const [path,studyType] of [['/api/materials/causal-layout/example','layout-3d'],['/api/materials/causal-film/example','causal-film-1d'],['/api/cavities/dbr/example','dbr-cavity-1d']]){
      const base=await api(path);
      const fresh=await api('/api/projects/new',{name:'Selected target '+studyType,geometry:base.geometry});
      await doc(studyType+'.json',fresh);const before=result.probes.length;
      await button('Studies & results').click();const picker=combo('Execution target');await picker.waitFor();
      assert.equal(await picker.inputValue(),'');await page.evaluate(()=>new Promise(r=>setTimeout(r,300)));
      assert.equal(result.probes.length,before,'unselected form probed a worker');
      await picker.selectOption('meep/cpu');await button('Add study').click();const saved=await save();assert.equal(saved.studies[0].settings.study_type,studyType);
      const config=await api('/api/projects/'+saved.studies[0].id+'/config',saved);assert.equal(config.solver,'meep');assert.equal(config.device,'cpu');
      const these=result.probes.slice(before);assert(these.length>0&&these.every(x=>x==='/api/guide/target?solver=meep&device=cpu'));
      result.native_forms.push({study:studyType,admitted_device:'meep/cpu',requests:these});
    }
    assert.deepEqual(bad,[]);assert.deepEqual(result.errors,[]);
    assert(result.probes.some(p=>p.includes('ports3d/target')&&p.includes('solver=meep')));
    assert(result.probes.some(p=>p.includes('guide/target')&&p.includes('device=cpu')));
    await fs.writeFile(receipt,JSON.stringify(result,null,2)+String.fromCharCode(10));console.log(JSON.stringify(result));
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
