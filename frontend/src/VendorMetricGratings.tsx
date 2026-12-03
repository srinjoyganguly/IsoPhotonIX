import { useState } from 'react';
import { request } from './api';
import { NonuniformStripField } from './NonuniformStripField';

type Complex = { real:number[]; imag:number[] };
type NativeStage = { cells:number; steps:number; elapsed_cuda_seconds:number; global_framebuffer_peak_mib:number };
type Spectrum = {
  wavelength_um:number[]; vendor_guide_power:number[]; native_power:number[]; signed_power_error_pp:number[];
  matched_vendor_power_qualified:boolean[]; guide_time_phase_qualified:boolean[];
  return_gate:{phase_qualified:boolean[]}; s11:Complex; s21:Complex;
  stages:{reference:NativeStage;device:NativeStage};
  mesh_comparison?:{power_qualified:boolean[]; return_phase_qualified:boolean[]; guide_phase_qualified:boolean[];
    power_delta_pp:number[]; return_complex_delta:Complex; guide_phase_delta_rad:number[]; return_phase_delta_rad:number[];
    guide_phase_available:boolean[];return_phase_available:boolean[]}|null;
  filed_receiver?:{nearest_wavelength_um:number;filed_wavelength_um:number;squared_area_weighted_Ey_overlap:number;change_pp:number;guide_phase_difference_rad:number};
  commercial_complex?:{weak_return_power:number[]; vendor_power:number[][]; adjacent_phase_delta_rad:(number|null)[][]}|null;
};
type VendorCase = {id:string;has_transient?:boolean;geometry:string;mesh_nm:number;export_sha256:string;
  admission:{cells:number;cuda_profile_passed:boolean;required_mib:number;role:string}[];measured:Spectrum|null};
type Data = {cases:VendorCase[];initial_reference:{reached_step:number;observed_fs:number;elapsed_cuda_seconds:number;global_peak_mib:number};
  initial_source_check:{matching_source:{matched_vector_overlap:{electric:number[]}};finite_aperture:{analytic_native_monitor_to_nominal_flux:number[]}}};

function signed(v:Complex,i:number){
  const r=v.real[i],q=v.imag[i];
  return `${r.toFixed(4)} ${q<0?'−':'+'} ${Math.abs(q).toFixed(4)}i`;
}

function GratingComparisons({s}:{s:Spectrum}){
  const mesh=s.mesh_comparison;
  const filed=s.commercial_complex;
  return <>
    {mesh&&<details className="fiber-field">
      <summary>Compare the two physical meshes</summary>
      <p>Fine minus coarse at the same physical ports. Phase differences are principal angles. A dash marks a phase that failed its amplitude, time or reference checks on either mesh. An available angle can still exceed the mesh tolerance.</p>
      <div className="table-scroll"><table aria-label="Fine minus coarse grating measurements"><thead><tr>
        <th>λ (nm)</th><th>Guide power Δ (pp)</th><th>|ΔS11|</th><th>Return phase Δ (rad)</th><th>Guide phase Δ (rad)</th><th>Guide phase gate</th>
      </tr></thead><tbody>{s.wavelength_um.map((v,i)=><tr key={v}>
        <th>{Math.round(1000*v)}</th><td>{mesh.power_delta_pp[i].toFixed(3)}</td>
        <td>{Math.hypot(mesh.return_complex_delta.real[i],mesh.return_complex_delta.imag[i]).toFixed(5)}</td>
        <td>{mesh.return_phase_available[i]?mesh.return_phase_delta_rad[i].toFixed(3):'—'}</td>
        <td>{mesh.guide_phase_available[i]?mesh.guide_phase_delta_rad[i].toFixed(3):'—'}</td>
        <td>{mesh.guide_phase_qualified[i]?'Passed':'Open'}</td>
      </tr>)}</tbody></table></div>
    </details>}
    {filed?<details className="fiber-field">
      <summary>Compare with the Ansys optical S-parameter file</summary>
      <p>Return power uses the recorded input fiber. Phase compares the change from the preceding wavelength in the filed optical data. The archived absolute fiber phase is unavailable.</p>
      <div className="table-scroll"><table aria-label="Filed Ansys reflection and relative phase"><thead><tr>
        <th>λ (nm)</th><th>Fiber return</th><th>Filed return</th><th>S11 phase-increment error (rad)</th><th>S21 phase-increment error (rad)</th>
      </tr></thead><tbody>{s.wavelength_um.map((v,i)=>{
        const increment=i>0?filed.adjacent_phase_delta_rad[i-1]:[null,null];
        return <tr key={v}><th>{Math.round(1000*v)}</th><td>{(100*filed.weak_return_power[i]).toFixed(4)}%</td>
          <td>{(100*filed.vendor_power[i][0]).toFixed(4)}%</td><td>{increment[0]?.toFixed(3)??'—'}</td>
          <td>{increment[1]?.toFixed(3)??'—'}</td></tr>;
      })}</tbody></table></div>
      {s.filed_receiver&&<p aria-label="Filed guide receiver check">At {(1000*s.filed_receiver.nearest_wavelength_um).toFixed(0)} nm, projecting the same fields onto the filed {(1000*s.filed_receiver.filed_wavelength_um).toFixed(2)} nm guide mode changed power by {s.filed_receiver.change_pp.toFixed(4)} pp and phase by {s.filed_receiver.guide_phase_difference_rad.toFixed(6)} rad. The squared Ey mode overlap was {(100*s.filed_receiver.squared_area_weighted_Ey_overlap).toFixed(3)}%.</p>}
    </details>:<p>The published Tidy3D comparison supplies guide power. External fiber return and optical phase are unavailable for this design.</p>}
  </>;
}

function physicalResult(s:Spectrum){
  const counts=(flags:boolean[])=>`${flags.filter(Boolean).length}/${flags.length}`;
  return <>
    <p>Measured NVIDIA time was {s.stages.reference.elapsed_cuda_seconds.toFixed(1)} s for the incident field and {s.stages.device.elapsed_cuda_seconds.toFixed(1)} s for the device. The device advanced {s.stages.device.steps.toLocaleString()} steps on {s.stages.device.cells.toLocaleString()} cells.</p>
    <div className="table-scroll"><table aria-label="Measured full grating spectrum">
      <thead><tr><th>λ (nm)</th><th>Guide power</th><th>Published</th><th>Difference (pp)</th><th>S11</th><th>S21</th><th>Power gate</th></tr></thead>
      <tbody>{s.wavelength_um.map((v,i)=><tr key={v}><th>{Math.round(v*1000)}</th>
        <td>{(100*s.native_power[i]).toFixed(3)}%</td><td>{(100*s.vendor_guide_power[i]).toFixed(3)}%</td>
        <td>{s.signed_power_error_pp[i].toFixed(3)}</td><td>{signed(s.s11,i)}</td><td>{signed(s.s21,i)}</td>
        <td>{s.matched_vendor_power_qualified[i]?'Passed':'Open'}</td></tr>)}</tbody>
    </table></div>
    <p>Time-window phase tests passed for {counts(s.guide_time_phase_qualified)} guide channels and {counts(s.return_gate.phase_qualified)} return channels.</p>
    {s.mesh_comparison&&<p>Across the two local meshes, {counts(s.mesh_comparison.power_qualified)} power bins, {counts(s.mesh_comparison.guide_phase_qualified)} guide phases and {counts(s.mesh_comparison.return_phase_qualified)} return phases passed.</p>}
    <GratingComparisons s={s}/>
  </>;
}

export function VendorMetricGratings(){
  const [data,setData]=useState<Data|null>(null),[choice,choose]=useState('tidy3d-40');
  const [error,setError]=useState(''),[loading,setLoading]=useState(false);
  async function load(){
    if(data||loading)return;
    setLoading(true);setError('');
    try{setData(await request<Data>('/api/benchmarks/metric-gratings/vendor'));}
    catch(e){setError(e instanceof Error?e.message:String(e));}
    finally{setLoading(false);}
  }
  const active=data?.cases.find(r=>r.id===choice);
  return <details className="fiber-field" onToggle={e=>{if(e.currentTarget.open)void load();}}>
    <summary>Full-device GPU designs and measurements</summary>
    {loading&&<p role="status">Loading registered designs…</p>}
    {error&&<p role="alert">{error} <button type="button" onClick={()=>void load()}>Retry</button></p>}
    {data&&active&&<>
      <label>Full grating design and mesh <select value={choice} onChange={e=>choose(e.target.value)}>{data.cases.map(c=>
        <option key={c.id} value={c.id}>{c.geometry==='tidy3d'?'Tidy3D straight':'Ansys focusing'} · {c.mesh_nm} nm</option>)}</select></label>
      {active.geometry==='tidy3d'?<p>20 straight teeth, a 50 µm taper and a 14.5° air-side Gaussian. The published three-dimensional comparison provides guide power at five wavelengths. Figure digitization uncertainty is ±0.08 dB.</p>:
        <p>38 nominal curved periods, a 25 µm focal radius and a 10° tilted step-index fiber. The filed commercial reference includes complex scattering coefficients. The local model freezes material indices at the center wavelength.</p>}
      {active.measured?physicalResult(active.measured):
        active.id==='tidy3d-40'?<p>The registered incident field reached {data.initial_reference.observed_fs.toFixed(1)} fs in {data.initial_reference.reached_step.toLocaleString()} steps and {data.initial_reference.elapsed_cuda_seconds.toFixed(2)} s CUDA. Its measured electric-field overlap with the independently sampled tilted Gaussian is at least {(100*Math.min(...data.initial_source_check.matching_source.matched_vector_overlap.electric)).toFixed(2)}%. Guided power and return await the device pair.</p>:
        <p>{active.admission.length===2&&active.admission.every(r=>r.cuda_profile_passed)?'Both registered GPU memory checks passed.':'The physical geometry and source are defined.'} A completed optical spectrum for this local mesh is pending.</p>}
      {active.has_transient&&<NonuniformStripField key={active.id+'-transient'} endpoint={`/api/benchmarks/metric-gratings/vendor/${active.id}/transient`} title="Follow the signed field along the grating and taper"/>}
      {active.measured&&<NonuniformStripField key={active.id} endpoint={`/api/benchmarks/metric-gratings/vendor/${active.id}/field`} title="Inspect the measured 1550 nm full-device field"/>}
      <a className="button secondary compact" href={`/api/benchmarks/metric-gratings/vendor/${active.id}/replay.zip`} download>Download full grating Python and notebook</a>
      <small>SHA-256 <code className="wrap">{active.export_sha256}</code></small>
      <a href="/api/benchmarks/metric-gratings/vendor/timings.csv" download>Download measured grating GPU timings (CSV)</a>
    </>}
  </details>;
}
