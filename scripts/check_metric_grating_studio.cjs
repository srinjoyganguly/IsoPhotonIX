/** Verify real compact data in the local Studio and download its measured Python/notebook source. */
const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const crypto=require('node:crypto');
const {chromium}=require('playwright');

async function main(){
  const [origin,output,archive]=process.argv.slice(2);
  const url=new URL(origin);
  assert(['localhost','127.0.0.1','[::1]'].includes(url.hostname));
  url.searchParams.set('workspace','legacy');
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
  const data=[],errors=[];
  try{
    for(const width of [1440,390]){
      const page=await browser.newPage({viewport:{width,height:920}});
      page.on('pageerror',error=>errors.push(error.message));
      await page.goto(url.href);
      await page.getByRole('button',{name:'Calibrated components',exact:true}).click();
      const lab=page.getByRole('region',{name:'Calibrated components',exact:true});
      await lab.getByRole('button',{name:'3D finite-width grating',exact:true}).click();
      const panel=lab.getByRole('region',{name:'Measured finite grating comparison'});
      await panel.getByText('Inspect nonuniform mesh controls',{exact:true}).click();
      const table=panel.getByRole('table',{name:'Compact rectilinear grating measurements'});
      await table.waitFor();
      const proof=(await (await page.request.get(new URL('/api/benchmarks/metric-gratings',url).href)).json()).compact;
      const rows=table.locator('tbody tr');
      assert.equal(await rows.count(),5);
      const signed=(real,imag)=>`${real.toFixed(4)} ${imag<0?'−':'+'} ${Math.abs(imag).toFixed(4)}i`;
      for(let i=0;i<proof.wavelength_um.length;i++){
        assert.deepEqual(await rows.nth(i).locator('th,td').allTextContents(),[
          String(Math.round(proof.wavelength_um[i]*1000)),(100*proof.guide_power[i]).toFixed(3)+'%',
          signed(proof.s11.real[i],proof.s11.imag[i]),signed(proof.s21.real[i],proof.s21.imag[i])]);
      }
      await panel.getByText('Inspect the signed output-strip field',{exact:true}).click();
      const plane=await (await page.request.get(new URL('/api/benchmarks/metric-gratings/compact-40/field',url).href)).json();
      assert.equal(plane.source_sha256,proof.role.device.raw_sha256);
      const field=panel.getByRole('img',{name:/Signed output-strip Ey/});await field.waitFor();
      const raw=Buffer.from(plane.payload,'base64'),ny=plane.shape[2],nz=plane.shape[3];
      const closest=(axis,target)=>axis.reduce((v,x,i)=>Math.abs(x-target)<Math.abs(axis[v]-target)?i:v,0);
      let yi=closest(plane.sample_y_um,0),zi=closest(plane.sample_z_um,.13);
      await field.press('ArrowRight');yi=Math.min(ny-1,yi+1);
      await field.press('ArrowUp');zi=Math.min(nz-1,zi+1);
      for(let wave=0;wave<5;wave++){
        await panel.getByLabel('Field wavelength').selectOption(String(wave));
        for(let part=0;part<2;part++){
          await panel.getByLabel('Ey quadrature').selectOption(String(part));
          const val=raw.readFloatLE(4*((2*wave+part)*ny*nz+yi*nz+zi));
          assert((await panel.getByLabel('Measured strip field sample').innerText()).includes(val.toExponential(6)));
        }
      }
      assert(await field.evaluate(canvas=>canvas.getContext('2d').getImageData(0,0,canvas.width,canvas.height).data.some((v,i)=>i%4===0&&v<190)));
      assert(await panel.getByRole('heading',{name:'Curved Ansys geometry'}).isVisible());
      const click=page.waitForEvent('download');
      await panel.getByRole('link',{name:'Download compact Python and notebook'}).click();
      const download=await click;
      assert.equal(download.suggestedFilename(),'compact-metric-grating-python-notebook.zip');
      await download.saveAs(archive+'.'+width);
      const bytes=await fs.readFile(archive+'.'+width);
      data.push({width,scientific_rows:5,signed_coefficients:10,native_signed_field_samples:10,archive_bytes:bytes.length,archive_sha256:crypto.createHash('sha256').update(bytes).digest('hex')});
      await panel.getByText('Full-device GPU designs and measurements',{exact:true}).click();
      const vendors=await (await page.request.get(new URL('/api/benchmarks/metric-gratings/vendor',url).href)).json();
      const checks=[];
      for(const c of vendors.cases){
        await panel.getByLabel('Full grating design and mesh').selectOption(c.id);
        const link=panel.getByRole('link',{name:'Download full grating Python and notebook'});
        assert((await link.getAttribute('href')).includes(c.id));
        const handler=page.waitForEvent('download');
        await link.click();
        const dl=await handler;
        const digest=crypto.createHash('sha256').update(await fs.readFile(await dl.path())).digest('hex');
        assert.equal(digest,c.export_sha256);
        if(c.measured){
          const scientific=panel.getByRole('table',{name:'Measured full grating spectrum'});
          const display=scientific.locator('tbody tr');
          assert.equal(await display.count(),5);
          const fieldEntry=panel.locator('details').filter({has:page.getByText('Inspect the measured 1550 nm full-device field',{exact:true})}).last();
          await panel.getByText('Inspect the measured 1550 nm full-device field',{exact:true}).click();
          const localField=await (await page.request.get(new URL(`/api/benchmarks/metric-gratings/vendor/${c.id}/field`,url).href)).json();
          assert.equal(localField.source_sha256,c.measured.stages.device.raw_sha256);
          assert.deepEqual(localField.wavelength_um,[1.55]);
          const rawPlane=Buffer.from(localField.payload,'base64');
          const sy=closest(localField.sample_y_um,0),sz=closest(localField.sample_z_um,.13);
          await fieldEntry.getByRole('img',{name:/Signed output-strip Ey/}).waitFor();
          for(let i=0;i<2;i++){
            await fieldEntry.getByLabel('Ey quadrature').selectOption(String(i));
            const sample=rawPlane.readFloatLE(4*((i*localField.shape[2]+sy)*localField.shape[3]+sz));
            assert((await fieldEntry.getByLabel('Measured strip field sample').innerText()).includes(sample.toExponential(6)));
          }
          if(c.measured.mesh_comparison){
            const title='Compare the two physical meshes';
            await panel.getByText(title,{exact:true}).click();
            const rows=panel.getByRole('table',{name:'Fine minus coarse grating measurements'}).locator('tbody tr');
            for(let i=0;i<5;i++){
              const m=c.measured.mesh_comparison, row=await rows.nth(i).locator('th,td').allTextContents();
              assert.equal(row[1],m.power_delta_pp[i].toFixed(3));
              assert.equal(row[2],Math.hypot(m.return_complex_delta.real[i],m.return_complex_delta.imag[i]).toFixed(5));
              assert.equal(row[3],m.return_phase_available[i]?m.return_phase_delta_rad[i].toFixed(3):'—');
              assert.equal(row[4],m.guide_phase_available[i]?m.guide_phase_delta_rad[i].toFixed(3):'—');
            }
            await panel.getByText(title,{exact:true}).click();
          }
          if(c.measured.commercial_complex){
            const title='Compare with the Ansys optical S-parameter file';
            await panel.getByText(title,{exact:true}).click();
            const rows=panel.getByRole('table',{name:'Filed Ansys reflection and relative phase'}).locator('tbody tr');
            for(let i=0;i<5;i++){
              const f=c.measured.commercial_complex, row=await rows.nth(i).locator('th,td').allTextContents();
              assert.equal(row[1],(100*f.weak_return_power[i]).toFixed(4)+'%');
              assert.equal(row[2],(100*f.vendor_power[i][0]).toFixed(4)+'%');
              assert.equal(row[3],i===0?'—':f.adjacent_phase_delta_rad[i-1][0]?.toFixed(3)??'—');
              assert.equal(row[4],i===0?'—':f.adjacent_phase_delta_rad[i-1][1]?.toFixed(3)??'—');
            }
            if(c.measured.filed_receiver){
              const info=await panel.getByLabel('Filed guide receiver check').innerText();
              assert(info.includes(c.measured.filed_receiver.change_pp.toFixed(4)+' pp'));
              assert(info.includes(c.measured.filed_receiver.guide_phase_difference_rad.toFixed(6)+' rad'));
            }
            await panel.getByText(title,{exact:true}).click();
          }
          for(let i=0;i<5;i++){
            const cells=await display.nth(i).locator('th,td').allTextContents();
            assert.equal(cells[1],(100*c.measured.native_power[i]).toFixed(3)+'%');
            assert.equal(cells[4],signed(c.measured.s11.real[i],c.measured.s11.imag[i]));
            assert.equal(cells[5],signed(c.measured.s21.real[i],c.measured.s21.imag[i]));
          }
        }else{
          assert.equal(await panel.getByRole('table',{name:'Measured full grating spectrum'}).count(),0);
        }
        let interior=0;
        if(c.has_transient){
          const title='Follow the signed field along the grating and taper';
          const entry=panel.locator('details').filter({has:page.getByText(title,{exact:true})}).last();
          await panel.getByText(title,{exact:true}).click();
          const cut=await (await page.request.get(new URL(`/api/benchmarks/metric-gratings/vendor/${c.id}/transient`,url).href)).json();
          const canvas=entry.getByRole('img',{name:/Signed instantaneous Ey/});await canvas.waitFor();
          let xi=closest(cut.sample_x_um,0),zi=closest(cut.sample_z_um,.13);
          const bytes=Buffer.from(cut.payload,'base64'),nz=cut.shape[3];
          for(const key of ['ArrowRight','ArrowUp']){
            await canvas.press(key);
            if(key==='ArrowRight')xi=Math.min(xi+1,cut.shape[2]-1);
            else zi=Math.min(zi+1,nz-1);
            const sample=bytes.readFloatLE(4*(xi*nz+zi));
            assert((await entry.getByLabel('Measured longitudinal field sample').innerText()).includes(sample.toExponential(6)));
            interior++;
          }
          assert((await entry.innerText()).includes(cut.source_sha256));
        }
        checks.push({case:c.id,download_sha256:digest,measured_spectral_bins:c.measured?5:0,transient_field_samples:interior});
      }
      const timingDownload=page.waitForEvent('download');
      await panel.getByRole('link',{name:'Download measured grating GPU timings (CSV)'}).click();
      const timingFile=await timingDownload;
      assert.equal(timingFile.suggestedFilename(),'grating-gpu-timings.csv');
      const clock=await fs.readFile(await timingFile.path(),'utf8');
      const cols=['cells','steps','dt_seconds','observed_fs','elapsed_cuda_seconds','synchronized_seconds','compile_seconds','global_framebuffer_peak_mib','gpu','jax','raw_sha256','telemetry_sha256'];
      const csvRows=clock.trimEnd().split(/\r?\n/).map(line=>line.split(','));
      assert.deepEqual(csvRows.shift(),['case','mesh_nm','stage','nx','ny','nz',...cols]);
      const verifyTiming=[];
      for(const c of vendors.cases.filter(caseRow=>caseRow.measured)){
        for(const name of ['reference','device']){
          const ck=c.measured.stages[name],row=csvRows.shift();
          assert(row);assert.equal(ck.cells,ck.shape.reduce((a,b)=>a*b,1));
          assert(ck.elapsed_cuda_seconds>0&&ck.synchronized_seconds>0&&ck.steps>0);
          assert.match(ck.raw_sha256,/^[a-f0-9]{64}$/);assert.match(ck.telemetry_sha256,/^[a-f0-9]{64}$/);
          assert.deepEqual(row.slice(0,6),[c.id,String(c.mesh_nm),name,...ck.shape.map(String)]);
          for(const [i,k] of cols.entries()){
            if(typeof ck[k]==='number')assert.equal(Number(row[i+6]),ck[k]);
            else assert.equal(row[i+6],ck[k]);
          }
          verifyTiming.push({case:c.id,stage:name,cells:ck.cells,steps:ck.steps,cuda_seconds:ck.elapsed_cuda_seconds});
        }
      }
      assert.equal(csvRows.length,0);
      data.at(-1).verified_gpu_timing_rows=verifyTiming;
      data.at(-1).downloaded_timing_csv_sha256=crypto.createHash('sha256').update(clock).digest('hex');
      data.at(-1).full_grating_designs=checks;
      await page.close();
    }
  }finally{await browser.close();}
  assert.deepEqual(errors,[]);
  assert.equal(data[0].archive_sha256,data[1].archive_sha256);
  await fs.writeFile(output,JSON.stringify({views:data,browser_errors:errors},null,2)+'\n');
}
main().catch(error=>{console.error(error);process.exitCode=1;});
