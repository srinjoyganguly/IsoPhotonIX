/** Check native four-port assembly, actual mask connectivity, downloads and an editable port displacement. */
const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const {chromium}=require('playwright');

async function inspect(browser,origin,width,output){
  const page=await browser.newPage({viewport:{width,height:950},acceptDownloads:true});
  const errors=[],external=[];
  page.on('pageerror',e=>errors.push(e.message));
  page.on('request',r=>{if(/^https?:/.test(r.url())&&new URL(r.url()).origin!==origin)external.push(r.url());});
  try{
    await page.goto(origin);
    await page.getByLabel('Project name',{exact:true}).fill('Hierarchical mask replay');
    await page.getByRole('button',{name:'Create project',exact:true}).click();
    await page.getByRole('button',{name:'Studies & results',exact:true}).click();
    await page.getByRole('button',{name:'Measured optical circuit',exact:true}).click();
    const d=page.getByRole('dialog',{name:'Measured optical circuit'});
    const button=n=>d.getByRole('button',{name:n,exact:true});
    await button('Hierarchical circuit').click();
    await d.getByLabel('Hierarchical optical assembly').waitFor();
    await button('Check physical pins').click();
    await d.getByText('Physical pins match',{exact:true}).waitFor();
    await d.getByText('Physical silicon paths (2)',{exact:true}).click();
    await d.getByText('first.left_lower · first.right_lower · second.left_lower · second.right_lower',{exact:true}).waitFor();
    await d.getByRole('combobox',{name:'Expected connections',exact:true}).selectOption('swapped');
    await button('Check physical pins').click();
    await d.getByText('Connectivity mismatch',{exact:true}).waitFor();
    await button('Load two-coupler example').click();
    await button('Solve hierarchical circuit').click();
    const panel=d.getByRole('region',{name:'Calculated circuit response'});
    await panel.getByRole('combobox',{name:'Excited port',exact:true}).selectOption('2');
    await panel.getByRole('combobox',{name:'Outgoing port',exact:true}).selectOption('1');
    const download=async(name)=>{
      const [file]=await Promise.all([page.waitForEvent('download'),button(name).click()]);
      return fs.readFile(await file.path());
    };
    const model=JSON.parse(await download('Save compact model'));
    assert.equal(model.ports.length,4);assert.equal(model.wavelength_um.length,3);
    assert(model.valid_bin.every(Boolean));
    const published=await (await page.request.get(origin+'/api/hierarchy/example')).json();
    const native=published.benchmark.meshes['16'].correct;
    let verified=0;
    for(const [wave,channel,composed,direct,status] of native.samples){
      const f=model.wavelength_um.indexOf(wave),out=Number(channel[1])-1,input=Number(channel[2])-1;
      assert(f>=0&&status==='pass');
      const re=model.s_real[f][out][input],im=model.s_imag[f][out][input];
      assert(Math.hypot(re-composed[0],im-composed[1])<1e-12);
      assert(Math.hypot(re-direct[0],im-direct[1])<=native.limits.complex_tolerance);
      verified++;
    }
    assert.equal(verified,48);
    const m=await download('Download mask');assert.equal(m.subarray(0,4).toString('hex'),'00060002');
    const archive=await download('Export Touchstone + optical basis');
    const python=await download('Export circuit Python + notebook');
    assert(archive.includes(Buffer.from('circuit.s4p'))&&archive.includes(Buffer.from('optical-basis.json')));
    if(width===1440)await fs.writeFile(output+'.zip',python);
    await d.getByText('Inspect Meep port sampling',{exact:true}).click();
    const port=d.getByRole('region',{name:'Transverse port sampling'});
    await port.getByText(/2.489387 to 2.550557/).waitFor();
    const mesh=port.getByLabel('Resolution (cells/µm)',{exact:true});
    const table=port.getByRole('table',{name:'Native transverse grid'});
    await table.getByRole('cell',{name:'135',exact:true}).waitFor();
    const originalGrid=JSON.parse(await download('Download port grid'));
    assert.deepEqual(originalGrid.axes.map(a=>a.meep_fourier_cells),[105,135]);
    await mesh.fill('20');
    await table.getByRole('cell',{name:'135',exact:true}).waitFor({state:'detached'});
    await table.waitFor();
    const editedGrid=JSON.parse(await download('Download port grid'));
    assert.deepEqual(editedGrid.axes.map(a=>a.meep_fourier_cells),[40,50]);
    assert(editedGrid.axes.every(a=>a.centered_even_grid));
    const modes=JSON.parse(await download('Download measured guide modes'));
    assert.equal(modes.gates.both_fft_windows_agree_with_fem,true);
    assert.equal(modes.gates.straight_phase_r20_r28,false);
    await d.getByText('Inspect Meep port sampling',{exact:true}).click();
    for(const name of ['network.ipynb','run.py','placements.json','schematic.json','design.gds'])assert(python.includes(Buffer.from(name)));
    await d.getByText('Inspect the direct 3D electromagnetic field',{exact:true}).click();
    const measured=d.getByRole('region',{name:'Direct mask field'});
    await measured.getByRole('combobox',{name:'Ey display'}).selectOption('imaginary');
    await measured.getByRole('img').focus();
    await page.keyboard.press('ArrowRight');
    const field=JSON.parse(await download('Download complex field samples'));
    assert.deepEqual(field.acquisition.native_shape_xy,[306,74]);
    assert.equal(field.real.length,37);assert.equal(field.imaginary[0].length,153);
    assert(field.acquisition.maximum_complex_remeasurement_error<1e-9);
    const [nativeExport]=await Promise.all([page.waitForEvent('download'),d.getByRole('link',{name:'Export direct Meep CPU simulation'}).click()]);
    const raw=await fs.readFile(await nativeExport.path());assert(raw.includes(Buffer.from('fullwave.ipynb'))&&raw.includes(Buffer.from('design.gds')));
    const saved=await download('Save assembly');
    assert.equal(JSON.parse(saved).network.instances.length,2);
    await d.getByRole('spinbutton',{name:'second origin x (µm)',exact:true}).fill('7');
    await button('Solve hierarchical circuit').click();
    await d.getByRole('alert').waitFor();
    assert.equal(await d.getByRole('region',{name:'Calculated circuit response'}).count(),0);
    await d.getByLabel('Open assembly JSON').setInputFiles({name:'saved.json',mimeType:'application/json',buffer:saved});
    await button('Solve hierarchical circuit').click();
    await panel.waitFor();
    assert.deepEqual(JSON.parse(await download('Save compact model')),model);
    assert.deepEqual(errors,[]);assert.deepEqual(external,[]);
    return {viewport_css_px:width,ports:model.ports.map(p=>p.name),wavelength_um:model.wavelength_um,
      verified_native_coefficients:verified,gds_bytes:m.length,positive_lvs:true,connected_silicon_paths:2,native_field_shape:field.acquisition.native_shape_xy,swapped_lvs_rejected:true,
      sampled_native_indices:modes.native_indices['native-52-52'],original_fourier_dimensions:originalGrid.axes.map(a=>a.meep_fourier_cells),edited_fourier_dimensions:editedGrid.axes.map(a=>a.meep_fourier_cells),hierarchy_python_and_notebook_exported:true,displaced_reference_rejected:true,reopened_model_identical:true,errors,external};
  }finally{await page.close();}
}
async function main(){
 const [origin,output]=process.argv.slice(2);assert.equal(new URL(origin).hostname,'127.0.0.1');
 const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL||undefined});
 try{const reports=[];for(const width of [1440,390])reports.push(await inspect(browser,origin,width,output));
 await fs.writeFile(output,JSON.stringify(reports,null,2)+'\n');}finally{await browser.close();}
}
main().catch(error=>{console.error(error);process.exitCode=1;});
