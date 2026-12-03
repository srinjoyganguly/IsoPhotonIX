import {useEffect,useState} from 'react';
import {request} from './api';
import './filmResults.css';

type Ports={left:number;right:number;absorption:number};
type Window={window_um_c:number[];frequency_per_um:number;q:number;kappa_energy_per_um_c:number;partial_kappa_per_um_c:Ports;
  energy_loss_fractions:Ports;boundary_balance_relative:number;poynting_vs_pole_rate_relative:number};
type Active={qualified:boolean;reasons?:string[];threshold_current_density_a_m2:number;photon_lifetime_s:number;scope:string;
  current_a_m2:number[];right_steady_w_m2:number[];left_steady_w_m2:number[];time_s:number[];photons_m2:number[];carriers_m2:number[]};
type Result={qualified:boolean;reasons:string[];windows:Window[];reference:{q:number;frequency_per_um:number};
  left_pairs:number;right_pairs:number;planes_z_um:number[];time_after_source_um_c:number[];probe_ex:number[];
  escape_front:number[];escape_rear:number[];absorption_core:number[];electromagnetic_energy:number[];
  field_profile:{z_um:number[];ex:number[];time_fs:number};active_model?:Active};
const fmt=(v:number)=>Number(v.toPrecision(7)).toString();
function Plot({axis,values,title,xlabel,unit}:{axis:number[];values:number[];title:string;xlabel:string;unit:string}){
  const lo=Math.min(...values),hi=Math.max(...values);
  const x=(v:number)=>85+480*(v-axis[0])/(axis[axis.length-1]-axis[0]||1);
  const y=(v:number)=>128-104*(v-lo)/(hi-lo||1);
  const d=axis.map((v,i)=>(i?'L':'M')+x(v)+' '+y(values[i])).join(' ');
  return <figure><figcaption>{title} ({unit})</figcaption><svg viewBox="0 0 620 172" className="film-measured-plot" role="img" aria-label={title}>
    <path className="axis" d="M83 24V130H569"/><path fill="none" stroke="currentColor" strokeWidth="2" d={d}/>
    <text x="80" y="27" textAnchor="end">{fmt(hi)}</text><text x="80" y="131" textAnchor="end">{fmt(lo)}</text>
    <text x="85" y="151">{fmt(axis[0])}</text><text x="325" y="162" textAnchor="middle">{xlabel}</text><text x="565" y="151" textAnchor="end">{fmt(axis[axis.length-1])}</text>
  </svg></figure>;
}
export function DbrResults({id}:{id:string}){
  const [data,setData]=useState<Result>(),[error,setError]=useState(''),[window,setWindow]=useState(1);
  const [view,setView]=useState<'probe_ex'|'electromagnetic_energy'|'escape_front'|'escape_rear'|'absorption_core'|'field'>('probe_ex');
  const [activeView,setActiveView]=useState<'left'|'right'|'photons'|'carriers'>('right');
  useEffect(()=>{let live=true;setData(undefined);setError('');
    request<Result>('/api/jobs/'+id+'/cavity-loss').then(v=>{if(live)setData(v);}).catch(e=>{if(live)setError(e.message);});return()=>{live=false;};},[id]);
  if(error)return <p className="studio-error" role="alert">{error}</p>;
  if(!data)return <p role="status">Reading the measured DBR decay…</p>;
  const w=data.windows[window]??data.windows[0],a=data.active_model;
  const nativeNames={probe_ex:'Free electric field',electromagnetic_energy:'Stored electromagnetic energy',escape_front:'Front leakage',
    escape_rear:'Rear leakage',absorption_core:'Core absorption',field:'Final longitudinal field'};
  return <section aria-label="DBR cavity measurement" className="film-results"><h3>DBR cavity loss</h3>
    <p>{data.left_pairs} front and {data.right_pairs} rear mirror pairs. Power surfaces at z = {data.planes_z_um.map(fmt).join(', ')} µm.</p>
    {!data.qualified&&<p className="studio-error" role="status">Loss separation is unqualified. {data.reasons.join('. ')}.</p>}
    {w&&<><label>Source-free fit window<select value={window} onChange={e=>setWindow(Number(e.target.value))}>
      {data.windows.map((r,i)=><option key={i} value={i}>{r.window_um_c.map(fmt).join('–')} µm/c</option>)}</select></label>
      <dl className="study-summary"><div><dt>Measured loaded Q</dt><dd>{fmt(w.q)}</dd></div><div><dt>Transfer-matrix Q</dt><dd>{fmt(data.reference.q)}</dd></div>
        <div><dt>Resonant wavelength</dt><dd>{fmt(1/w.frequency_per_um)} µm</dd></div><div><dt>Energy balance residual</dt><dd>{fmt(100*w.boundary_balance_relative)}%</dd></div></dl>
      <table><caption>Measured loss channels</caption><thead><tr><th>Channel</th><th>Energy loss share</th><th>Decay rate (c/µm)</th></tr></thead>
        <tbody>{(['left','right','absorption'] as const).map(k=><tr key={k}><th>{k==='left'?'Front leakage':k==='right'?'Rear leakage':'Core absorption'}</th><td>{fmt(100*w.energy_loss_fractions[k])}%</td><td>{fmt(w.partial_kappa_per_um_c[k])}</td></tr>)}</tbody></table></>}
    <label>Measured cavity observable<select value={view} onChange={e=>setView(e.target.value as typeof view)}>{Object.entries(nativeNames).map(([k,v])=><option key={k} value={k}>{v}</option>)}</select></label>
    <Plot title={nativeNames[view]} unit="a.u." xlabel={view==='field'?'z (µm)':'Time after source (µm/c)'}
      axis={view==='field'?data.field_profile.z_um:data.time_after_source_um_c} values={view==='field'?data.field_profile.ex:data[view]}/>
    {a&&!a.qualified&&<p role="status">Active prediction withheld. {a.reasons?.join('. ')}</p>}
    {a?.qualified&&<section aria-label="Effective carrier and photon model"><h3>Effective single-mode laser</h3>
      <dl className="study-summary"><div><dt>Gain-equals-loss threshold</dt><dd>{fmt(a.threshold_current_density_a_m2/1e7)} kA/cm²</dd></div>
      <div><dt>Measured photon lifetime</dt><dd>{fmt(a.photon_lifetime_s*1e15)} fs</dd></div></dl>
      <label>Modeled output<select value={activeView} onChange={e=>setActiveView(e.target.value as typeof activeView)}>
        <option value="right">Rear light–current curve</option><option value="left">Front light–current curve</option>
        <option value="photons">Photon step response</option><option value="carriers">Carrier step response</option></select></label>
      {activeView==='right'||activeView==='left'?<Plot title="Modeled facet irradiance" unit="W/m²" xlabel="Injection current density (kA/cm²)" axis={a.current_a_m2.map(v=>v/1e7)} values={activeView==='right'?a.right_steady_w_m2:a.left_steady_w_m2}/>
      :<Plot title={activeView==='photons'?'Modeled photon sheet density':'Modeled carrier sheet density'} unit="m⁻²" xlabel="Time after current step (ns)" axis={a.time_s.map(v=>v*1e9)} values={activeView==='photons'?a.photons_m2:a.carriers_m2}/>}
      <p className="studio-muted">{a.scope}</p></section>}
    <button className="studio-action" onClick={()=>{const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)+'\n'],{type:'application/json'}));
      const link=document.createElement('a');link.href=url;link.download='cavity-loss-'+id.slice(0,8)+'.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}}>Export cavity measurement JSON</button>
  </section>;
}
