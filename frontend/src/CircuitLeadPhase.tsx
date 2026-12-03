import {useEffect, useState} from 'react';
import {request} from './api';
import {CircuitTerminalPhase} from './CircuitTerminalPhase';
import {saveCircuitJson} from './circuitModel';

type Channel = {wavelength_um:number; late_Ey_index:number; embedded_port_indices:number[];
  independent_FEM_index:number; Ey:{rms_rad:number}[]; Hz:{index:number}[]; port_pairs:{phase_error_rad:number}[]};
type Dispersion = {homogeneous_passes:number; homogeneous:unknown[];
  guide:{mesh:number;fem_cells:number;wavelength_um:number;predicted_index:number;
    residual_19um_phase_rad:number;within_012_rad:boolean}[]};
type Lead = {stages:{mesh:number;launch:string;settled:boolean;channels:Channel[]}[];
  longitudinal_dispersion:Dispersion;
  bloch_comparison:{wavelength_um:number;native_stage_count:number;original_homogeneous_failures:number;
    index_budget:number;rows:{mesh:number;nominal:{phase_index:number};translated:{phase_index:number};
    travelling_Ey_phase_indices:number[];phase_error_over_19um_rad:number[];half_y_cell_index_change:number;
    guide_repeat_pass:boolean;homogeneous_holdout_pass:boolean}[]};
  vertical_comparison:{native_stages:number;all_source_and_baseline_gates_pass:boolean;
    sensitivity_pass:boolean;vertical_dominance_pass:boolean;largest_mesh_step_ratio:number;
    rows:{mesh:number;baseline:{index:number};shifted:{index:number};half_z_cell_change:number}[]};
  qualification:Record<string,{wavelength_um:number;qualified:boolean}[]>;
  mesh_change:{meshes:number[];wavelength_um:number;signed_19um_phase_change_rad:number;within_012_rad:boolean}[]};

export function CircuitLeadPhase() {
  const [data,setData] = useState<Lead>();
  const [error,setError] = useState('');
  const [launch,setLaunch] = useState('left_upper');
  const [wave,setWave] = useState('1.55');
  useEffect(() => {
    let active = true;
    request<Lead>('/api/hierarchy/example/travelling-phase').then(v => {if (active) setData(v);})
      .catch(e => {if (active) setError(e.message);});
    return () => {active = false;};
  },[]);
  if (error) return <p role="alert">{error}</p>;
  if (!data) return <p role="status">Loading measured lead phases…</p>;
  const stages = data.stages.filter(row => row.launch === launch);
  const changes = data.mesh_change.filter(row => String(row.wavelength_um) === wave);
  return <section aria-label="Measured travelling phase">
    <h4>Travelling phase in the circuit lead</h4>
    <p>Inspect the phase accumulated by measured electric and magnetic fields along 12 µm of straight guide. The embedded port mode and independent finite-element solution provide separate index estimates.</p>
    <div className="circuit-fields">
      <label>Lead launch<select value={launch} onChange={e => setLaunch(e.target.value)}>
        <option value="left_upper">Left upper</option><option value="right_upper">Right upper</option></select></label>
      <label>Lead wavelength<select value={wave} onChange={e => setWave(e.target.value)}>
        {stages[0].channels.map(c => <option key={c.wavelength_um} value={String(c.wavelength_um)}>{(1000*c.wavelength_um).toFixed(2)} nm</option>)}</select></label>
    </div>
    <div className="circuit-table" tabIndex={0}><table aria-label="Independent guide phase indices"><thead><tr>
      <th>Cells/µm</th><th>Travelling E<sub>y</sub></th><th>Travelling H<sub>z</sub></th><th>Port mode</th><th>Finite elements</th><th>Fit RMS (mrad)</th><th>Local checks</th></tr></thead>
      <tbody>{stages.map(stage => {
        const c = stage.channels.find(row => String(row.wavelength_um) === wave)!;
        const pass = data.qualification[String(stage.mesh)].find(row => String(row.wavelength_um) === wave)?.qualified;
        return <tr key={stage.mesh}><th>{stage.mesh}</th><td>{c.late_Ey_index.toFixed(6)}</td>
          <td>{c.Hz[0].index.toFixed(6)}</td><td>{c.embedded_port_indices[1].toFixed(6)}</td>
          <td>{c.independent_FEM_index.toFixed(6)}</td><td>{(1000*c.Ey[0].rms_rad).toFixed(3)}</td><td>{pass?'Passed':'Open'}</td></tr>;
      })}</tbody></table></div>
    {changes.map(row => <p key={row.meshes.join('-')}>{row.meshes.join(' → ')} cells/µm changes the phase across the 19 µm terminal separation by {row.signed_19um_phase_change_rad.toFixed(4)} rad. Mesh tolerance 0.12 rad · {row.within_012_rad?'passed':'open'}.</p>)}
    <details><summary>How much phase error does the longitudinal grid explain?</summary>
      <p>The grid prediction passed {data.longitudinal_dispersion.homogeneous_passes} of {data.longitudinal_dispersion.homogeneous.length} uniform-medium controls. For the physical strip, it uses a separate finite-element solution of the cross-section at each mesh frequency. The residual compares that prediction with the mean of both measured launch directions over 19 µm.</p>
      <div className="circuit-table" tabIndex={0}><table aria-label="Longitudinal grid prediction"><thead><tr>
        <th>Cells/µm</th><th>Predicted index</th><th>Residual (rad)</th><th>Within 0.12 rad</th></tr></thead><tbody>
        {data.longitudinal_dispersion.guide.filter(row => row.fem_cells === 14 && String(row.wavelength_um) === wave).map(row =>
          <tr key={row.mesh}><th>{row.mesh}</th><td>{row.predicted_index.toFixed(6)}</td>
          <td>{row.residual_19um_phase_rad.toFixed(4)}</td><td>{row.within_012_rad?'Passed':'Open'}</td></tr>)}
      </tbody></table></div>
    </details>
    <details><summary>What happens when the straight rail moves half a grid cell?</summary>
      <p>Fixed-wavevector Meep cells recover the travelling guide phase at {Math.round(1000*data.bloch_comparison.wavelength_um)} nm. In a second calculation the same 500 × 250 nm rail and receivers move together by half a transverse cell. Each measured index change exceeds the 19 µm phase budget of {data.bloch_comparison.index_budget.toFixed(6)} in index.</p>
      <div className="circuit-table" tabIndex={0}><table aria-label="Measured transverse grid translation"><thead><tr>
        <th>Cells/µm</th><th>Bloch index</th><th>Travelling index</th><th>Difference over 19 µm (µrad)</th><th>Translated index</th><th>Index shift</th></tr></thead><tbody>
        {data.bloch_comparison.rows.map(row => {
          const direction = launch === 'left_upper' ? 0 : 1;
          return <tr key={row.mesh}><th>{row.mesh}</th><td>{row.nominal.phase_index.toFixed(7)}</td>
            <td>{row.travelling_Ey_phase_indices[direction].toFixed(7)}</td>
            <td>{(row.phase_error_over_19um_rad[direction]*1e6).toFixed(2)}</td>
            <td>{row.translated.phase_index.toFixed(7)}</td><td>{row.half_y_cell_index_change.toFixed(7)}</td></tr>;
        })}
      </tbody></table></div>
      <h5>Moving the rail vertically</h5>
      <p>Both vertical runs use the full height of the simulation cell. The first keeps the rail centered and checks the original mirror-symmetric calculation. The second moves the rail and its receivers by half a vertical cell.</p>
      <div className="circuit-table" tabIndex={0}><table aria-label="Measured vertical grid translation"><thead><tr>
        <th>Cells/µm</th><th>Centered index</th><th>Translated index</th><th>Index shift</th></tr></thead><tbody>
        {data.vertical_comparison.rows.map(row => <tr key={row.mesh}><th>{row.mesh}</th>
          <td>{row.baseline.index.toFixed(7)}</td><td>{row.shifted.index.toFixed(7)}</td><td>{row.half_z_cell_change.toFixed(7)}</td></tr>)}
      </tbody></table></div>
      <p>The larger of the two successive mesh changes is {(100*data.vertical_comparison.largest_mesh_step_ratio).toFixed(1)}% of its centered value. The registered test for eliminating most of the alternating mesh change {data.vertical_comparison.vertical_dominance_pass?'passed':'remains open'}.</p>
      <p>The same physical guide gives different phase on a translated grid. The outer absorbers stayed fixed, so the translation also changes their distance from the rail. Continuum convergence remains open. The {data.bloch_comparison.native_stage_count} native controls include {data.bloch_comparison.original_homogeneous_failures} uniform-medium runs that failed the first pulse test. A pulse centered on the independent uniform-medium prediction passed at all three meshes.</p>
    </details>
    <CircuitTerminalPhase launch={launch} wave={Number(wave)}/>
    <div className="mask-tools"><button className="studio-action" type="button" onClick={() => saveCircuitJson(data,'travelling-phase.json')}>Download travelling phase data</button>
      <a className="studio-action" href="/api/hierarchy/example/travelling-phase.zip" download="guide-phase.zip">Export guide phase Python + notebook</a></div>
  </section>;
}
