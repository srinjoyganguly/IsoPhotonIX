import {useEffect, useState} from 'react';
import {request} from './api';
import './vectorEmeEvidence.css';
import {HierarchyPortField, type PortCuts} from './HierarchyPortField';

type MeshChange={complex_difference:number;signed_power_difference:number;phase_difference_rad:number|null;status:string};
type Sample={gpu_mesh?:MeshChange;meep_mesh?:MeshChange;wavelength_um:number;incoming:string;outgoing:string;fdtdx:number[];meep_serial:number[];
  power_fdtdx:number;power_meep:number;reported_phase_difference_rad:number|null;phase_withheld_reason:string|null;status:string};
type RelativeOutput={wavelength_um:number;incoming:string;bar:string;cross:string;status:string;
  wrapped_changes_rad:{cuda_mesh:number|null;meep_mesh:number|null;cross_r20:number|null}};
type FluxRow={input:string;wavelength_um:number;sum_guided:number;sum_net_aperture_over_modal:number;passed_entrance:boolean;passed_through:boolean};
type Evidence={net_flux:{rows:FluxRow[]};relative_outputs?:{rows:RelativeOutput[]};available_meshes:number[];field_cuts:PortCuts;ports:{name:string}[];samples:Sample[];counts:Record<string,number>;gpu_mesh_count:number;
  synchronized_gpu_seconds:number;gpu_compile_seconds:number;solver:{device_name:string};stages:{performance:{cells:number;steps:number}}[]};
const url='/api/hierarchy/example/fdtdx';
const label=(name:string)=>name.replaceAll('_',' ');
const pair=(v:number[])=>v[0].toPrecision(5)+(v[1]<0?' − ':' + ')+Math.abs(v[1]).toPrecision(5)+'i';

export function HierarchyGpuEvidence(){
  const [open,setOpen]=useState(false),[records,setRecords]=useState<Record<number,Evidence>>({}),[error,setError]=useState('');
  const [resolution,setResolution]=useState(16),data=records[resolution];
  const [input,setInput]=useState('left_lower'),[output,setOutput]=useState('right_lower');
  useEffect(()=>{if(!open||data)return;let live=true;
    request<Evidence>(url+'?resolution='+resolution).then(value=>{if(live){setRecords(old=>({...old,[resolution]:value}));setError('');}}).catch(e=>{if(live)setError(e.message);});
    return ()=>{live=false;};},[open,data,resolution]);
  const stages=data?.stages.map(s=>s.performance.steps)??[];
  return <details className="vector-evidence" aria-label="Independent GPU hierarchy evidence" onToggle={e=>setOpen(e.currentTarget.open)}>
    <summary>Independent four-port NVIDIA simulation</summary>
    {open&&records[16]?.available_meshes.includes(20)&&<label>GPU benchmark mesh<select value={resolution} onChange={e=>{setError('');setResolution(Number(e.target.value));}}>{records[16].available_meshes.map(n=><option key={n} value={n}>{n} cells/µm</option>)}</select></label>}
    {open&&!data&&<p role={error?'alert':'status'}>{error||'Reading measured local GPU evidence…'}</p>}
    {open&&data&&<><p>FDTDX and Meep simulated the same two-coupler mask at {resolution} cells/µm. Each input had its own straight reference. The guided modes are measured at x = ±9.5 µm in both solvers.</p>
      <div className="vector-evidence-controls"><label>GPU benchmark input<select value={input} onChange={e=>setInput(e.target.value)}>{data.ports.map(p=><option key={p.name} value={p.name}>{label(p.name)}</option>)}</select></label>
        <label>GPU benchmark output<select value={output} onChange={e=>setOutput(e.target.value)}>{data.ports.map(p=><option key={p.name} value={p.name}>{label(p.name)}</option>)}</select></label></div>
      <div className="vector-evidence-table" role="region" aria-label="Matched GPU and Meep measurements" tabIndex={0}><table>
        <thead><tr><th>λ (µm)</th><th>FDTDX S</th><th>Meep S</th><th>FDTDX / Meep power</th><th>Phase Δ (rad)</th><th>Checks</th></tr></thead>
        <tbody>{data.samples.filter(r=>r.incoming===input&&r.outgoing===output).map(r=><tr key={r.wavelength_um}>
          <th scope="row">{r.wavelength_um.toFixed(6)}</th><td data-gpu-s>{pair(r.fdtdx)}</td><td>{pair(r.meep_serial)}</td>
          <td>{r.power_fdtdx.toPrecision(5)} / {r.power_meep.toPrecision(5)}</td><td data-gpu-phase>{r.reported_phase_difference_rad===null?'Withheld':r.reported_phase_difference_rad.toFixed(5)}</td>
          <td>{r.status}{r.phase_withheld_reason&&<small> · {r.phase_withheld_reason}</small>}</td></tr>)}</tbody></table></div>
      {resolution===20&&<div className="vector-evidence-table" role="region" aria-label="Within-solver mesh sensitivity" tabIndex={0}><table>
        <caption>Change in complex amplitude between 16 and 20 cells/µm</caption>
        <thead><tr><th>λ (µm)</th><th>FDTDX |ΔS|</th><th>Meep |ΔS|</th><th>Mesh checks</th></tr></thead>
        <tbody>{data.samples.filter(r=>r.incoming===input&&r.outgoing===output).map(r=><tr key={r.wavelength_um}><th scope="row">{r.wavelength_um.toFixed(6)}</th>
          <td>{r.gpu_mesh?.complex_difference.toPrecision(5)}</td><td>{r.meep_mesh?.complex_difference.toPrecision(5)}</td><td>{r.gpu_mesh?.status} / {r.meep_mesh?.status}</td></tr>)}</tbody></table></div>}
      {data.relative_outputs&&<div className="vector-evidence-table" role="region" aria-label="Relative phase between guided outputs" tabIndex={0}><table>
        <caption>Phase between the two opposite-face outputs for the selected input</caption>
        <thead><tr><th>λ (µm)</th><th>GPU mesh Δ (rad)</th><th>Meep mesh Δ (rad)</th><th>GPU − Meep at 20 cells/µm (rad)</th><th>Check</th></tr></thead>
        <tbody>{data.relative_outputs.rows.filter(r=>r.incoming===input).map(r=><tr key={r.wavelength_um}><th scope="row">{r.wavelength_um.toFixed(6)}</th>
          {[r.wrapped_changes_rad.cuda_mesh,r.wrapped_changes_rad.meep_mesh,r.wrapped_changes_rad.cross_r20].map((value,i)=><td key={i}>{value===null?'Withheld':value.toFixed(5)}</td>)}
          <td>{r.status}</td></tr>)}</tbody></table></div>}
      <HierarchyPortField cuts={data.field_cuts} input={input} output={output}/>
      <div className="vector-evidence-table" role="region" aria-label="Measured port power balance" tabIndex={0}><table>
        <caption>Outgoing power for this input, as a fraction of incident modal power</caption>
        <thead><tr><th>λ (µm)</th><th>Four guided modes</th><th>Net flux through all port apertures</th><th>Straight controls</th></tr></thead>
        <tbody>{data.net_flux.rows.filter(r=>r.input===input).map(r=><tr key={r.wavelength_um}><th scope="row">{r.wavelength_um.toFixed(6)}</th>
          <td>{r.sum_guided.toFixed(5)}</td><td>{r.sum_net_aperture_over_modal.toFixed(5)}</td><td>{r.passed_through&&r.passed_entrance?'Pass':'Open'}</td></tr>)}</tbody></table></div>
      <p>The flux includes all fields crossing the four finite apertures. Power can also leave elsewhere in the domain.</p>
      <p>{data.solver.device_name} · {data.stages[0].performance.cells.toLocaleString()} cells · {Math.min(...stages).toLocaleString()}–{Math.max(...stages).toLocaleString()} steps per run.
        {' '}{data.synchronized_gpu_seconds.toFixed(1)} s synchronized stepping and {data.gpu_compile_seconds.toFixed(1)} s compilation across eight native stages.</p>
      <p>{data.available_meshes.length===1?'This independent GPU comparison uses one mesh. A further GPU refinement is required to establish phase convergence.':'Phase qualification requires a strong field and agreement between both meshes in each solver.'}</p>
      <a href={url+'?archive=true&resolution='+resolution} download={resolution===16?'four-port-fdtdx.zip':'four-port-fdtdx-r20.zip'}>Download measured GPU hierarchy, Python and notebook</a>
    </>}
  </details>;
}
