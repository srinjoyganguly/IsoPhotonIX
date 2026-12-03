/** Compare the saved native result with edited project inputs; check narrow viewports and real color contrast. */
const assert=require('node:assert/strict'),fs=require('node:fs/promises'),{chromium}=require('playwright');
const widths=[320,360,390,768,1440];
const rgb=s=>s.match(/[0-9.]+/g).slice(0,3).map(n=>{const c=Number(n)/255;return c<=.04045?c/12.92:((c+.055)/1.055)**2.4;});
function contrast(a,b){const l=c=>rgb(c).reduce((sum,n,i)=>sum+n*[.2126,.7152,.0722][i],0);
  return (Math.max(l(a),l(b))+.05)/(Math.min(l(a),l(b))+.05);}
async function main(){
  const [origin,projectPath,job,legacyPath,phase,receipt]=process.argv.slice(2);
  assert(['127.0.0.1','localhost','[::1]'].includes(new URL(origin).hostname));
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
  const audit={script:'scripts/check_project_history_studio.cjs',phase,job,layouts:{},errors:[]};
  try{
    const context=await browser.newContext({viewport:{width:1440,height:940}}),page=await context.newPage();
    for(const p of [page])p.on('pageerror',e=>audit.errors.push(e.message));
    const button=(p,n)=>p.getByRole('button',{name:n,exact:true}),label=(p,n)=>p.getByLabel(n,{exact:true});
    const upload=(p,name,b)=>label(p,'Open project file').setInputFiles({name,mimeType:'application/json',buffer:b});
    const get=async r=>{assert(r.ok(),await r.text());return r.json();};
    const dl=async(p,target)=>{const [file]=await Promise.all([p.waitForEvent('download'),target.click()]);return JSON.parse(await fs.readFile(await file.path()));};
    const size=async(name)=>{audit.layouts[name]=[];for(const width of widths){
      await page.setViewportSize({width,height:860});await page.evaluate(()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve))));
      audit.layouts[name].push(await page.evaluate(()=>({view:innerWidth,document:document.documentElement.scrollWidth,offscreen:[...document.querySelectorAll('main,aside,article,section,header,nav,fieldset,select,button,input,label,canvas')].filter(e=>{const r=e.getBoundingClientRect();return r.width>0&&r.right>innerWidth+2&&!e.closest('.eme-table,.run-passport,.geo-objects');}).slice(0,6).map(e=>[e.tagName,e.className?.toString().slice(0,50),Math.round(e.getBoundingClientRect().right)])})));
    }};
    await page.goto(origin);await button(page,'Dark appearance').click();await size('home');
    const original=JSON.parse(await fs.readFile(projectPath));
    await upload(page,'native.isophotonix.json',Buffer.from(JSON.stringify(original)));await page.locator('.geo-object-select').first().waitFor();await size('design');
    await button(page,'Studies & results').click();await page.getByRole('combobox',{name:'Saved runs',exact:true}).selectOption(job);await label(page,'Bilateral mode-matching results').waitFor();
    const runConfig=(await get(await page.request.get(origin+'/api/jobs/'+job))).config;
    const config=async doc=>get(await page.request.post(origin+'/api/projects/'+original.studies[0].id+'/config',{data:doc}));
    assert.deepEqual(await config(original),runConfig);
    const measure=async()=>{const colors=await label(page,'Bilateral mode-matching results').locator('thead th').first().evaluate(e=>{const s=getComputedStyle(e);return [s.color,s.backgroundColor];});return {foreground:colors[0],background:colors[1],ratio:contrast(...colors)};};
    audit.darkHeader=await measure();await size('saved-study');
    const binding=label(page,'Saved run inputs');
    if(phase!=='baseline')await binding.getByText('Current study inputs match this saved run.',{exact:true}).waitFor();
    await button(page,'Design').click();await page.locator('.geo-object-select').filter({hasText:'Section 2'}).first().click();
    await label(page,'Size Y').fill('0.625');await label(page,'Size Y').press('Enter');
    await button(page,'Studies & results').click();await label(page,'Physical mode-matching geometry').waitFor();
    const changed=await dl(page,button(page,'Save project file'));assert.equal(changed.geometry.objects[1].size.y,.625);
    const changedConfig=await config(changed);assert.notDeepEqual(changedConfig,runConfig);
    assert.equal(await page.getByRole('combobox',{name:'Saved runs',exact:true}).inputValue(),job);
    audit.afterEdit={saved_width_um:original.geometry.objects[1].size.y,current_width_um:changed.geometry.objects[1].size.y,notice_count:await binding.count(),job_selection_persisted:true};
    if(phase!=='baseline'){
      await binding.getByText('Current study inputs differ from this saved run.',{exact:true}).waitFor();
      await button(page,'Design').click();await page.locator('.geo-object-select').filter({hasText:'Section 1'}).first().click();await label(page,'Size X').fill('3.9');await label(page,'Size X').press('Enter');
      await button(page,'Studies & results').click();await binding.getByText('Current study inputs could not be verified.',{exact:true}).waitFor();
      await button(page,'Design').click();await button(page,'Undo').click();await button(page,'Studies & results').click();await binding.getByText('Current study inputs differ from this saved run.',{exact:true}).waitFor();
    }
    await button(page,'Design').click();await button(page,'Undo').click();await button(page,'Studies & results').click();
    if(phase!=='baseline')await binding.getByText('Current study inputs match this saved run.',{exact:true}).waitFor();
    await button(page,'Storage').click();await page.getByText('Cleanup preview',{exact:true}).waitFor();
    audit.storage={group_rows:await page.locator('.storage-groups dt').allTextContents(),text:(await page.locator('.storage-groups').innerText()).replace(/\s+/g,' ')};
    await page.keyboard.press('Escape');await button(page,'‹ Projects').click();await button(page,'Light appearance').click();
    await page.locator('.studio-recent button').filter({hasText:original.name}).first().click();await button(page,'Studies & results').click();await page.getByRole('combobox',{name:'Saved runs',exact:true}).selectOption(job);await label(page,'Bilateral mode-matching results').waitFor();
    audit.lightHeader=await measure();await button(page,'‹ Projects').click();
    const historical=await fs.readFile(require('node:path').join(require('node:path').dirname(legacyPath),'finite-waveguide-3d.json'));
    await upload(page,'finite-waveguide-3d.json',historical);
    const nativeInput=JSON.parse(historical);
    if(phase==='baseline'){
      await page.getByRole('alert').filter({hasText:'Could not open project'}).waitFor();
      audit.historical_standalone={source:nativeInput.study_type,original_error:await page.getByRole('alert').last().innerText()};
    }else{
      await page.locator('.geo-object-select').first().waitFor();
      const migratedGuide=await dl(page,button(page,'Save project file'));
      assert.equal(migratedGuide.studies[0].settings.study_type,'waveguide-3d');
      const compiled=await get(await page.request.post(origin+'/api/projects/guide-1/config',{data:migratedGuide}));
      assert.deepEqual(compiled,nativeInput);
      await button(page,'Studies & results').click();
      await button(page,'Edit study').click();assert.equal(await page.getByRole('combobox',{name:'Execution target',exact:true}).inputValue(),'meep/cpu');
      await label(page,'Resolution (cells/µm)').fill('9');assert(await button(page,'Apply settings').isDisabled());
      await label(page,'Resolution (cells/µm)').fill(String(nativeInput.resolution));await button(page,'Apply settings').click();
      const response=page.waitForResponse(r=>r.request().method()==='POST'&&r.url().endsWith('/jobs'));
      await button(page,'Run native waveguide study').click();const admitted=await get(await response);
      await page.getByText('Run status · completed',{exact:true}).waitFor({timeout:90000});
      const vol=await get(await page.request.get(origin+'/api/jobs/'+admitted.id+'/volume'));
      assert(vol.metadata.field_max_abs>0);
      const [file]=await Promise.all([page.waitForEvent('download'),page.getByRole('link',{name:'Download run Python + notebook',exact:true}).click()]);
      const zip=await fs.readFile(await file.path());assert(zip.toString('latin1').includes('reference/arrays.npz'));
      
      if(process.env.ISOPHOTONIX_REVIEW_EXPORT)await fs.writeFile(process.env.ISOPHOTONIX_REVIEW_EXPORT,zip);
      audit.historical_standalone={source:nativeInput.study_type,study_id:'guide-1',native_job:admitted.id,geometry_only:false,
        exact_original_config:true,execution:'meep/cpu',field_shape:vol.metadata.field_shape,field_max_abs:vol.metadata.field_max_abs,export_bytes:zip.length};
      await button(page,'‹ Projects').click();
    }
    const legacy=await fs.readFile(legacyPath);await upload(page,'ports3d-gap.json',legacy);await page.locator('.geometry-3d-host canvas').waitFor();
    const migrated=await dl(page,button(page,'Save project file'));const native=await get(await page.request.post(origin+'/api/projects/'+migrated.studies[0].id+'/config',{data:migrated}));
    assert.equal(native.study_type,'waveguide-ports-3d');assert.equal(native.resolution,JSON.parse(legacy).resolution);
    await button(page,'‹ Projects').click();await upload(page,'ports3d-gap.json',legacy);await page.locator('.geometry-3d-host canvas').waitFor();
    assert.deepEqual(await dl(page,button(page,'Save project file')),migrated);
    const second=await context.newPage();second.on('pageerror',e=>audit.errors.push(e.message));await second.goto(origin);
    await second.locator('.studio-recent button').filter({hasText:migrated.name}).first().click();await second.locator('.geometry-3d-host canvas').waitFor();
    const rename=async(p,s)=>{const input=label(p,'Project name');await input.fill(s);await input.press('Enter');};
    await rename(page,'Saved tab edit');await page.getByText('Saved in this browser',{exact:true}).waitFor();await rename(second,'Independent tab edit');await second.getByRole('alert').filter({hasText:'Another tab saved'}).waitFor();
    assert(await button(second,'‹ Projects').isDisabled());const alternate=await dl(second,button(second,'Save project file'));assert.equal(alternate.name,'Independent tab edit');await button(second,'‹ Projects').click();
    const recent=secondary=>secondary.locator('.studio-recent button').filter({hasText:'Saved tab edit'}).first();await recent(second).click();
    assert.equal((await dl(second,button(second,'Save project file'))).name,'Saved tab edit');
    audit.migration={schema:migrated.schema,schema_version:migrated.schema_version,stable_id:migrated.id,study:migrated.studies[0].settings.study_type,geometry_objects:migrated.geometry.objects.length,independent_unsaved_edits_recovered:true};
    assert.deepEqual(audit.errors,[]);if(phase!=='baseline'){assert(audit.darkHeader.ratio>=4.5);assert(audit.lightHeader.ratio>=4.5);
      assert(audit.storage.text.includes('apparent'));assert(audit.storage.text.includes('Partial measurement'));for(const rows of Object.values(audit.layouts))for(const r of rows)assert(r.document<=r.view+1,JSON.stringify(r));}
    if(process.env.ISOPHOTONIX_PRE_REPAIR_RECEIPT){
      const before=JSON.parse(await fs.readFile(process.env.ISOPHOTONIX_PRE_REPAIR_RECEIPT));
      audit.before_repair={dark_header:before.darkHeader,edited_scene:before.afterEdit,historical_standalone:before.historical_standalone,storage:before.storage};
    }
    await fs.writeFile(receipt,JSON.stringify(audit,null,2)+String.fromCharCode(10));console.log(JSON.stringify({phase,dark:audit.darkHeader,light:audit.lightHeader,layouts:Object.fromEntries(Object.entries(audit.layouts).map(([k,v])=>[k,v.map(r=>[r.view,r.document])])),afterEdit:audit.afterEdit,migration:audit.migration}));
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
