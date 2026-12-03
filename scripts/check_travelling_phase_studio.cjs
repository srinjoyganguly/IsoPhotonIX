/** Compare each displayed travelling-wave index to the acquired guide field evidence. */
const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const {chromium}=require('playwright');

async function main() {
  const [origin,prefix]=process.argv.slice(2);
  assert.ok(['127.0.0.1','localhost'].includes(new URL(origin).hostname));
  const browser=await chromium.launch({headless:true,channel:process.env.ISOPHOTONIX_BROWSER_CHANNEL || undefined});
  try {
    const page=await browser.newPage({viewport:{width:1440,height:950},acceptDownloads:true});
    page.setDefaultTimeout(90000);
    const errors=[];page.on('pageerror',e=>errors.push(e.message));
    await page.goto(origin);await page.getByLabel('Project name',{exact:true}).fill('Guide phase inspection');
    for(const name of ['Create project','Studies & results','Measured optical circuit','Hierarchical circuit'])
      await page.getByRole('button',{name,exact:true}).click();
    await page.getByText('Inspect Meep port sampling',{exact:true}).click();
    const panel=page.getByRole('region',{name:'Measured travelling phase',exact:true});
    await panel.waitFor();
    async function download(control) {
      const [item]=await Promise.all([page.waitForEvent('download'),control.click()]);return fs.readFile(await item.path());
    }
    const raw=await download(panel.getByRole('button',{name:'Download travelling phase data'}));
    const result=JSON.parse(raw);let rows=0,terminals=0,dispersionRows=0,blochRows=0,verticalRows=0;
    await panel.getByText('How much phase error does the longitudinal grid explain?',{exact:true}).click();
    const dispersion=panel.getByRole('table',{name:'Longitudinal grid prediction'});
    await panel.getByText('What happens when the straight rail moves half a grid cell?',{exact:true}).click();
    const bloch=panel.getByRole('table',{name:'Measured transverse grid translation'});
    assert.equal(result.bloch_comparison.native_stage_count,33);
    assert.equal(result.bloch_comparison.original_homogeneous_failures,6);
    const vertical=panel.getByRole('table',{name:'Measured vertical grid translation'});
    assert.equal(result.vertical_comparison.native_stages,18);
    for(const row of result.vertical_comparison.rows) {
      const cells=await vertical.locator('tbody tr').filter({has:page.getByRole('rowheader',{name:String(row.mesh),exact:true})}).locator('td').allTextContents();
      assert.deepEqual(cells,[row.baseline.index.toFixed(7),row.shifted.index.toFixed(7),row.half_z_cell_change.toFixed(7)]);
      verticalRows++;
    }
    const terminal=panel.getByRole('region',{name:'Measured terminal phase',exact:true});
    const terminalRaw=JSON.parse(await download(terminal.getByRole('button',{name:'Download measured terminal phases'})));
    const report=await page.request.get(origin+'/api/hierarchy/example/travelling-phase');
    assert.deepEqual(result,await report.json());
    const table=panel.getByRole('table',{name:'Independent guide phase indices'});
    for(const launch of ['left_upper','right_upper']) {
      await panel.getByLabel('Lead launch').selectOption(launch);
      const selected=result.stages.filter(s=>s.launch===launch);
      const direction=launch==='left_upper'?0:1;
      for(const row of result.bloch_comparison.rows) {
        const cells=await bloch.locator('tbody tr').filter({has:page.getByRole('rowheader',{name:String(row.mesh),exact:true})}).locator('td').allTextContents();
        assert.deepEqual(cells,[row.nominal.phase_index.toFixed(7),
          row.travelling_Ey_phase_indices[direction].toFixed(7),(1e6*row.phase_error_over_19um_rad[direction]).toFixed(2),
          row.translated.phase_index.toFixed(7),row.half_y_cell_index_change.toFixed(7)]);
        blochRows++;
      }
      for(const column of selected[0].channels) {
        await panel.getByLabel('Lead wavelength').selectOption(String(column.wavelength_um));
        for(const key of Object.keys(terminalRaw.summary)) {
          await terminal.getByLabel('Terminal comparison').selectOption(key);
          for(const p of terminalRaw.ports.filter(p=>p.incoming===launch && Math.abs(p.wavelength_um-column.wavelength_um)<1e-9)){
            const received=await terminal.locator('tbody tr').filter({has:page.getByText(p.outgoing.replace('_',' '),{exact:true})}).locator('td').allTextContents();
            const v=p.comparisons[key];
            assert.deepEqual(received,[v.raw_delta_rad.toFixed(5),v.straight_referenced_delta_rad.toFixed(5),v.eligible?(v.passes?'Passed':'Open'):'Withheld']);terminals++;
          }
        }
        for(const d of result.longitudinal_dispersion.guide.filter(d=>d.fem_cells===14 && d.wavelength_um===column.wavelength_um)) {
          const observations=await dispersion.locator('tbody tr').filter({has:page.getByRole('rowheader',{name:String(d.mesh),exact:true})}).locator('td').allTextContents();
          assert.deepEqual(observations,[d.predicted_index.toFixed(6),d.residual_19um_phase_rad.toFixed(4),d.within_012_rad?'Passed':'Open']);
          dispersionRows++;
        }
        for(const stage of selected) {
          const c=stage.channels.find(v=>v.wavelength_um===column.wavelength_um);
          const ok=result.qualification[stage.mesh].find(w=>w.wavelength_um===c.wavelength_um).qualified;
          const values=await table.locator('tbody tr').filter({has:page.getByText(String(stage.mesh),{exact:true})}).locator('td').allTextContents();
          assert.deepEqual(values,[c.late_Ey_index.toFixed(6),c.Hz[0].index.toFixed(6),c.embedded_port_indices[1].toFixed(6),c.independent_FEM_index.toFixed(6),(1000*c.Ey[0].rms_rad).toFixed(3),ok?'Passed':'Open']);rows++;
        }
      }
    }
    const zip=await download(panel.getByRole('link',{name:'Export guide phase Python + notebook'}));
    assert.equal(zip.subarray(0,2).toString(),'PK');await fs.writeFile(prefix+'-export.zip',zip);
    for(const width of [390,1440]) {
      await page.setViewportSize({width,height:850});
      const bounds=await panel.evaluate(e=>{const r=e.getBoundingClientRect();return [r.left,r.right,innerWidth];});
      assert.ok(bounds[0]>=-1 && bounds[1]<=bounds[2]+1,JSON.stringify(bounds));
      for(const [table,expected] of [[bloch,result.bloch_comparison.rows[2].half_y_cell_index_change],
                                     [vertical,result.vertical_comparison.rows[2].half_z_cell_change]]) {
        const right=table.locator('tbody tr').last().locator('td').last();
        await right.scrollIntoViewIfNeeded();
        assert.equal(await right.innerText(), expected.toFixed(7));
        assert.ok(await right.evaluate(cell=>{
          const bounds=cell.getBoundingClientRect();
          const viewport=cell.closest('.circuit-table').getBoundingClientRect();
          return bounds.left>=viewport.left-1 && bounds.right<=viewport.right+1;
        }));
      }

    }
    assert.deepEqual(errors,[]);await fs.writeFile(prefix+'.json',JSON.stringify({rows,terminals,dispersionRows,blochRows,verticalRows,measured_meshes:[...new Set(result.stages.map(s=>s.mesh))],raw_stages:result.stages.map(s=>s.raw_sha256),protocol:result.protocol_sha256,desktop_width:1440,phone_width:390,translated_index_rightmost_visible_at_both_widths:true,python_notebook_export:true},null,2)+'\n');
    console.log(rows,'directional wavelength rows matched');
  } finally {await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
