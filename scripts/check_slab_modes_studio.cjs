/** Validate real MPB project creation, wavelength masks and six-component field inspection. */
const assert=require('node:assert/strict'),fs=require('node:fs/promises'),crypto=require('node:crypto');
const {chromium}=require('playwright');
const digest=data=>crypto.createHash('sha256').update(data).digest('hex');
async function main(){
  const [origin,screenshot,receipt,folder]=process.argv.slice(2);
  assert(['127.0.0.1','localhost','[::1]'].includes(new URL(origin).hostname));
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
  const audit={schema:'isophotonix-slab-mode-studio-check-v1',procedure:'scripts/check_slab_modes_studio.cjs',cases:[]};
  try{
    const page=await browser.newPage({viewport:{width:1440,height:1000},acceptDownloads:true});
    const errors=[];page.on('pageerror',e=>errors.push(e.message));
    const button=name=>page.getByRole('button',{name,exact:true}),combo=name=>page.getByRole('combobox',{name,exact:true}),label=name=>page.getByLabel(name,{exact:true});
    const download=async el=>{const [d]=await Promise.all([page.waitForEvent('download'),el.click()]);return fs.readFile(await d.path());};
    for(const pol of ['TE','TM']){
      await page.goto(origin);await label('Project name').fill('Guided '+pol+' modal validation');await combo('Starting geometry').selectOption('modes');
      await button('Create project').click();await page.locator('.geometry-3d-host canvas').waitFor();await button('Studies & results').click();
      assert.equal(await combo('Execution target').inputValue(),'');assert(await button('Add study').isDisabled());
      await combo('Modal polarization').selectOption(pol);await combo('Execution target').selectOption('cpu');
      await label('Vacuum wavelengths (µm)').fill('1.55,1.20');await page.getByRole('alert').filter({hasText:'increasing vacuum wavelengths'}).waitFor();
      assert(await button('Add study').isDisabled());await label('Vacuum wavelengths (µm)').fill('1.05,1.2,1.35,1.4,1.55');
      await label('Slab geometry check').waitFor();await button('Add study').click();await button('Run guided-mode study').waitFor();
      const bytes=await download(button('Save project file')),project=JSON.parse(bytes);
      assert.equal(project.studies[0].settings.polarization,pol);assert.equal(project.studies[0].settings.solver,'mpb');
      const designCode=await download(button('Export Python + notebook'));assert(designCode.toString('latin1').includes('study.ipynb'));
      await button('‹ Projects').click();await page.locator('.studio-recent button').filter({hasText:project.name}).first().click();
      await button('Studies & results').click();await label('Slab geometry check').waitFor();
      assert.deepEqual(JSON.parse(await download(button('Save project file'))),project);
      await button('Design').click();await page.locator('.geo-object-select').filter({hasText:'Slab core'}).click();
      await label('Size X').fill('3.8');await label('Size X').press('Enter');await button('Studies & results').click();
      await page.getByRole('alert').filter({hasText:'must span the complete x and z extents'}).waitFor();
      assert(await button('Run guided-mode study').isDisabled());await button('Design').click();await button('Undo').click();
      await button('Studies & results').click();await label('Slab geometry check').waitFor();
      const event=page.waitForResponse(r=>r.request().method()==='POST'&&r.url().endsWith('/jobs'));
      await button('Run guided-mode study').click();const reply=await event;assert(reply.ok(),await reply.text());const job=(await reply.json()).id;
      await page.getByText('Run status · completed',{exact:true}).waitFor({timeout:120000});
      const result=label('Guided-mode results');await result.waitFor();
      const scopes=await result.locator('tbody tr').allTextContents();assert.equal(scopes.length,15);
      assert.equal(scopes.filter(x=>x.includes('Qualified')).length,12);assert.equal(scopes.filter(x=>x.includes('Cladding too short')).length,1);
      assert.equal(scopes.filter(x=>x.includes('At or beyond cutoff')).length,2);
      const code=await download(page.getByRole('link',{name:'Download run Python + notebook',exact:true}));
      assert(code.toString('latin1').includes('reference/arrays.npz'));if(folder)await fs.writeFile(folder+'/'+pol+'.zip',code);
      const checks=[];
      for(const [j,o] of [[0,2],[2,2],[3,2],[4,1]]){
        await combo('Inspect wavelength').selectOption(String(j));await combo('Inspect modal order').selectOption(String(o));
        const response=await page.request.get(origin+'/api/jobs/'+job+'/slab-modes?sample='+j+'&order='+o);assert(response.ok());
        const d=await response.json(),r=d.rows[j][o],f=d.field;
        if(!f){
          const text=r.status==='cutoff'?'no bound mode at this wavelength':'evanescent tail exceeds';
          await result.getByRole('status').filter({hasText:text}).waitFor();assert.equal(await result.getByRole('img').count(),0);
          checks.push({sample:j,order:o,status:r.status});continue;
        }
        await result.getByRole('img').waitFor();
        for(let component=0;component<6;component++)for(const q of ['real','imag']){
          await combo('Field component').selectOption(String(component));await combo('Phasor part').selectOption(q);
          const k=Math.floor(f.y_um.length/2)+3;await label('Transverse field sample').fill(String(k));
          const value=label('Field sample value');
          const stored=f[(component<3?'electric_':'magnetic_')+q][k][component%3];
          const fieldText='y = '+Number(f.y_um[k].toPrecision(6))+' µm · '+(q==='imag'?'Im':'Re')+'('+['Ex','Ey','Ez','Hx','Hy','Hz'][component]+') = '+Number(stored.toPrecision(8))+' in solver units';
          await page.getByText(fieldText,{exact:true}).waitFor();
          if(await value.getAttribute('data-value')!==null){assert.equal(Number(await value.getAttribute('data-y')),f.y_um[k]);assert.equal(Number(await value.getAttribute('data-value')),stored);}
        }
        checks.push({sample:j,order:o,status:r.status,neff:r.neff,group_index:r.group_index,squared_overlap:r.profile_overlap,ny:f.y_um.length,e_and_h_phasors_checked:12});
      }
      await combo('Field component').selectOption(pol==='TE'?'2':'5');await combo('Phasor part').selectOption('real');
      await page.setViewportSize({width:390,height:844});const rect=await result.boundingBox();assert(rect.x>=-1&&rect.x+rect.width<=391);
      await page.setViewportSize({width:1440,height:1000});if(screenshot&&pol==='TM')await result.screenshot({path:screenshot});
      audit.cases.push({polarization:pol,job,project_sha256:digest(bytes),code_bundle_sha256:digest(code),native_status_counts:{qualified:12,insufficient_cladding:1,cutoff:2},checks});
      await button('‹ Projects').click();
    }
    assert.deepEqual(errors,[]);audit.checks=['explicit MPB CPU','invalid spectrum','invalid geometry and undo','save and reopen','Python and Jupyter exports','masked fields','all complex Cartesian components','native field probes','390 and 1440 px'];
    if(screenshot)audit.screenshot_sha256=digest(await fs.readFile(screenshot));
    if(receipt)await fs.writeFile(receipt,JSON.stringify(audit,null,2)+String.fromCharCode(10));console.log(JSON.stringify(audit.cases.map(c=>[c.job,c.polarization])));
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
