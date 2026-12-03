/** Compare the installed finite-grating table and selected setup to its measured API receipts. */
const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const {chromium}=require('playwright');

async function main(){
  const [origin,output]=process.argv.slice(2);
  const url=new URL(origin);
  assert(['localhost','127.0.0.1','[::1]'].includes(url.hostname));
  url.searchParams.set('workspace','legacy');
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
  const page=await browser.newPage({viewport:{width:1440,height:960}});
  const errors=[],cases=[];
  page.on('pageerror',error=>errors.push(error.message));
  try {
    const catalog=await (await page.request.get(new URL('/api/calibrations',url).href)).json();
    const preset=catalog.find(p=>p.case==='grating-3d');
    assert(preset.research_routes.length>=4);
    await page.goto(url.href);
    await page.getByRole('button',{name:'Calibrated components',exact:true}).click();
    const lab=page.getByRole('region',{name:'Calibrated components',exact:true});
    await lab.getByRole('button',{name:preset.name,exact:true}).click();
    const panel=lab.getByRole('region',{name:'Measured finite grating comparison'});
    const select=panel.getByLabel('Recorded grating');
    for(const route of preset.research_routes){
      const d=route.measured;
      await select.selectOption(route.arrays_sha256);
      const table=panel.getByRole('table',{name:'Incident power coupled into the guide'});
      const rows=table.locator('tbody tr');
      assert.equal(await rows.count(),d.wavelength_um.length);
      for(let i=0;i<d.wavelength_um.length;i++){
        const values=await rows.nth(i).locator('th,td').allTextContents();
        assert.deepEqual(values,[String(Math.round(d.wavelength_um[i]*1000)),(100*d.local_power[i]).toFixed(2)+'%',
          (100*d.vendor_power[i]).toFixed(2)+'%',(d.delta_pp[i]>0?'+':'')+d.delta_pp[i].toFixed(2)]);
      }
      assert.equal(await panel.getByText('Inspect complex port measurements',{exact:true}).count(),1);
      assert.equal(await panel.getByText('Inspect measured Ey field',{exact:true}).count(),d.field_crop?1:0);
      await panel.getByText('Inspect complex port measurements',{exact:true}).click();
      const signed=value=>(value>0?'+':'')+value.toFixed(5);
      const gate=value=>value===null?'Unresolved':value?'Within limit':'Outside limit';
      for(let i=0;i<d.wavelength_um.length;i++){
        await panel.getByLabel('Port wavelength').selectOption(String(i));
        for(const [j,key] of ['S11','S21'].entries()){
          const real=d.ports.real[i][j],imag=d.ports.imag[i][j],phase=d.ports.phase_rad[i][j];
          const complex=d.valid_bins[i]?real.toFixed(6)+' '+(imag<0?'−':'+')+' '+Math.abs(imag).toFixed(6)+'i':'Unresolved';
          assert.equal(await panel.getByLabel(key+' complex amplitude').innerText(),complex);
          assert.equal(await panel.getByLabel(key+' local phase').innerText(),phase===null?'Unresolved':signed(phase)+' rad');
          if(d.mesh_pair){
            const pair=d.mesh_pair,delta=pair.phase_delta_rad[i][j];
            assert.equal(await panel.getByLabel(key+' mesh phase change').innerText(),
              delta===null?'Unresolved':signed(delta)+' rad · '+gate(pair.phase_pass[i][j]));
          }
        }
        if(d.mesh_pair){
          const pass=d.mesh_pair.reflection_pass[i];
          assert.equal(await panel.getByLabel('Weak return mesh difference').innerText(),
            pass===null?'Unresolved':d.mesh_pair.reflection_difference[i].toFixed(6)+' · '+gate(pass));
        }
      }
      await panel.getByText('Inspect complex port measurements',{exact:true}).click();
      if(d.field_crop){
        await panel.getByText('Inspect measured Ey field',{exact:true}).click();
        const field=panel.getByRole('region',{name:'Measured field plane'});
        const value=field.getByLabel('Field sample');
        const waveform=field.getByRole('img');
        await waveform.focus();
        const before=await value.innerText();await waveform.press('ArrowRight');
        assert.notEqual(await value.innerText(),before);
        const crop=d.field_crop;
        const samples=Buffer.from(crop.payload,'base64');
        assert.equal(require('node:crypto').createHash('sha256').update(samples).digest('hex'),crop.sample_sha256);
        const text=await value.innerText();
        const numbers=text.match(/[-+]?[0-9]*[.]?[0-9]+(?:e[-+]?[0-9]+)?/gi).filter(q=>/[0-9]/.test(q)).map(Number);
        const x=crop.horizontal_um.findIndex(x=>Math.abs(numbers[0]-x)<.000051);
        const z=crop.vertical_um.findIndex(z=>Math.abs(numbers[1]-z)<.000051);
        assert(x>=0&&z>=0);
        const expected=samples.readFloatLE(4*(z*crop.horizontal_um.length+x));
        assert(Math.abs(numbers[2]-expected)<=.000001*Math.max(1,Math.abs(expected)));
        assert(await panel.getByText(route.arrays_sha256,{exact:true}).isVisible());
        await panel.getByText('Inspect measured Ey field',{exact:true}).click();
      }
      await panel.getByRole('button',{name:'Use these grating settings'}).click();
      assert.equal(await lab.getByLabel('3D geometry').inputValue(),route.geometry);
      assert.equal(await lab.getByLabel('Mesh resolution').inputValue(),String(route.resolution));
      assert.equal(await lab.locator('input[value="fdtdx:gpu"]').isChecked(),false);
      cases.push({geometry:route.geometry,material:route.material,mesh:route.resolution,rows:d.wavelength_um.length,native_arrays_sha256:route.arrays_sha256});
    }
    await page.setViewportSize({width:390,height:844});
    const table=panel.getByRole('table');
    const bounds=await table.evaluate(el=>{const box=el.getBoundingClientRect();return [box.left,box.right,innerWidth];});
    assert.ok(bounds[0]>=-1 && bounds[1]<=bounds[2]+1,JSON.stringify(bounds));
    await panel.getByText('Inspect complex port measurements',{exact:true}).click();
    await panel.getByLabel('Port wavelength').selectOption('2');
    const card=panel.getByRole('region',{name:'S21 port measurement'});
    assert(await card.isVisible());
    const portBounds=await card.evaluate(el=>{const box=el.getBoundingClientRect();return [box.left,box.right,innerWidth]});
    assert.ok(portBounds[0]>=-1 && portBounds[1]<=portBounds[2]+1,JSON.stringify(portBounds));
    assert.deepEqual(errors,[]);
    await fs.writeFile(output,JSON.stringify({cases,desktop_px:1440,mobile_px:390,all_values_matched:true,
      complex_ports_all_bins:true,signed_mesh_deltas:true,selected_mesh_and_geometry:true,explicit_target_still_required:true,page_errors:errors},null,2)+'\n',{flag:'wx'});
  }finally{await browser.close();}
}
main().catch(error=>{console.error(error);process.exitCode=1;});
