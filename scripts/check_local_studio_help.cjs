/** Qualify offline first-run guidance, modal shortcuts and actual BeamZ table contrast in installed Studio. */
const fs=require('node:fs/promises'),assert=require('node:assert/strict'),{chromium}=require('playwright');
const rgb=s=>s.match(/[0-9.]+/g).slice(0,3).map(x=>{const v=Number(x)/255;return v<=.04045?v/12.92:((v+.055)/1.055)**2.4;});
function ratio(fg,bg){const lum=s=>rgb(s).reduce((n,x,i)=>n+x*[.2126,.7152,.0722][i],0),a=lum(fg),b=lum(bg);return (Math.max(a,b)+.05)/(Math.min(a,b)+.05);}
async function main(){
  const [phase,studio,beamOrigin,guideFile,beamFile,beamId,receipt]=process.argv.slice(2);
  for(const u of [studio,beamOrigin])assert(['localhost','127.0.0.1','[::1]'].includes(new URL(u).hostname));
  const audit={procedure:'scripts/check_local_studio_help.cjs',phase,beam_job:beamId,external_requests:[],errors:[]};
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
  const button=(p,n)=>p.getByRole('button',{name:n,exact:true});
  try{
    const context=await browser.newContext({viewport:{width:390,height:844}}),page=await context.newPage();
    const safe=async(p,allowed)=>{
      p.on('pageerror',e=>audit.errors.push(e.message));
      await p.route('**/*',r=>{
        const url=new URL(r.request().url());
        if(['http:','https:'].includes(url.protocol)&&url.origin!==allowed){audit.external_requests.push(url.origin);return r.abort();}
        return r.continue();
      });
    };
    const open=async(p,path)=>{const data=await fs.readFile(path);await p.getByLabel('Open project file',{exact:true}).setInputFiles({name:'project.json',mimeType:'application/json',buffer:data});await p.locator('.geo-object-select').first().waitFor();};
    await safe(page,studio);await page.goto(studio);
    if(phase!=='baseline'){
      await page.getByLabel('Project name',{exact:true}).fill('Local guide example');await button(page,'Help').click();
      const help=page.getByRole('dialog',{name:'Studio help'});await help.waitFor();await page.setViewportSize({width:320,height:680});const b=await help.boundingBox();assert(b.x>=0&&b.x+b.width<=320);
      assert((await help.innerText()).includes('eigenmode expansion'));await help.getByText('Save a design, recover results and replay code',{exact:true}).click();
      assert(await help.getByText('project.json',{exact:true}).isVisible());await button(page,'Choose the dielectric step').click();
      assert.equal(await page.getByLabel('Project name',{exact:true}).inputValue(),'Local guide example');
      assert.equal(await page.getByRole('combobox',{name:'Starting geometry',exact:true}).inputValue(),'eme');await button(page,'Create project').click();
      await page.locator('.geo-object-select').first().waitFor();await button(page,'Studies & results').click();
      const target=page.getByRole('combobox',{name:'Execution target',exact:true});assert.equal(await target.inputValue(),'');
      await target.selectOption('cpu');await button(page,'Add study').click();
      const r=page.waitForResponse(r=>r.request().method()==='POST'&&r.url().endsWith('/jobs'));await button(page,'Run mode-matching study').click();
      const answer=await r;assert(answer.ok(),await answer.text());const job=(await answer.json()).id;
      await page.getByText('Run status · completed',{exact:true}).waitFor({timeout:90000});await page.getByLabel('Bilateral mode-matching results',{exact:true}).waitFor();const by=await (await page.request.get(studio+'/api/jobs/'+job+'/eme')).json();
      assert.equal(by.rows.filter(x=>x.valid).length,3);audit.offline_first_run={job,valid_wavelengths:by.rows.map(r=>r.wavelength_um),startup_name_preserved:true,dialog_width_320:b.width};
      await button(page,'Help').click();await help.waitFor();await page.keyboard.press('Escape');audit.focus_returned=await page.waitForFunction(()=>[...document.querySelectorAll('header button')].find(b=>b.textContent==='Help')===document.activeElement,{}, {timeout:1600}).then(()=>true,()=>false);
    }else await open(page,guideFile);
    await button(page,'Storage').click();await page.getByRole('heading',{name:'Cleanup preview'}).waitFor();
    let downloads=0,choosers=0;page.on('download',()=>{downloads++;});page.on('filechooser',async f=>{choosers++;await f.setFiles([]);});
    await page.keyboard.press('Control+s');await page.keyboard.press('Control+o');await page.keyboard.press('Control+k');
    await page.waitForFunction(()=>document.querySelectorAll('dialog[open]').length>0);
    await page.evaluate(()=>new Promise(r=>setTimeout(r,400)));
    audit.storage_shortcuts={open_dialogs:await page.locator('dialog[open]').count(),downloads,file_choosers:choosers};
    if(phase!=='baseline'){assert.deepEqual(audit.storage_shortcuts,{open_dialogs:1,downloads:0,file_choosers:0});await page.keyboard.press('Escape');
      await page.keyboard.press('Control+k');const command=page.getByRole('dialog',{name:'Project commands'});
      await command.getByRole('searchbox').fill('help');await command.getByRole('searchbox').press('Enter');
      await page.getByRole('dialog',{name:'Studio help'}).waitFor();await page.keyboard.press('Escape');
    }
    const other=await browser.newPage({viewport:{width:390,height:844}});await safe(other,beamOrigin);await other.goto(beamOrigin);
    await button(other,'Dark appearance').click();await open(other,beamFile);await button(other,'Studies & results').click();
    await other.getByRole('combobox',{name:'Saved runs',exact:true}).selectOption(beamId);
    const panel=other.getByLabel('Planar pulse results',{exact:true});await panel.waitFor();const colors=await panel.locator('thead th').first().evaluate(e=>[getComputedStyle(e).color,getComputedStyle(e).backgroundColor]);
    audit.beamz_dark_header={foreground:colors[0],background:colors[1],ratio:ratio(...colors)};
    if(phase!=='baseline')assert(audit.beamz_dark_header.ratio>=4.5);
    assert.deepEqual(audit.errors,[]);assert.deepEqual(audit.external_requests,[]);
    if(process.env.ISOPHOTONIX_HELP_BASELINE){
      const before=JSON.parse(await fs.readFile(process.env.ISOPHOTONIX_HELP_BASELINE));
      audit.before_repair={storage_shortcuts:before.storage_shortcuts,beamz_dark_header:before.beamz_dark_header};
    }
    await fs.writeFile(receipt,JSON.stringify(audit,null,2)+String.fromCharCode(10));console.log(JSON.stringify(audit));if(phase==='repaired')assert(audit.focus_returned);
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
