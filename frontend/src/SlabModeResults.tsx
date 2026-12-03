import {useEffect,useState} from 'react';
import {request} from './api';

type Row={order:number;status:string;computed:boolean;qualified:boolean;neff:number|null;analytic_neff:number|null;group_index:number|null;
  analytic_group_index:number|null;profile_overlap:number|null;tail:number|null;power:number|null;cutoff_um:number|null;beta_rad_per_um:number|null};
type ModeField={y_um:number[];electric_real:number[][];electric_imag:number[][];magnetic_real:number[][];magnetic_imag:number[][];
  squared_overlaps:(number|null)[]};
type Data={wavelength_um:number[];rows:Row[][];selected:{sample:number;order:number};field:ModeField|null;
  metadata:{polarization:'TE'|'TM';geometry_summary:{thickness_um:number};normalization:string;phase_convention:string}};
const format=(v:number|null,d=6)=>v===null?'—':Number(v.toPrecision(d)).toString();
const stateText:Record<string,string>={'cutoff':'At or beyond cutoff','insufficient cladding':'Cladding too short','resolved':'Qualified'};
const names=['Ex','Ey','Ez','Hx','Hy','Hz'] as const;
function FieldProfile({field,polarization,thickness}:{field:ModeField;polarization:'TE'|'TM';thickness:number}){
  const [component,setComponent]=useState<number>(polarization==='TE'?2:5),[imag,setImag]=useState(false);
  const [index,setIndex]=useState(Math.floor(field.y_um.length/2));
  const data=component<3?(imag?field.electric_imag:field.electric_real):(imag?field.magnetic_imag:field.magnetic_real);
  const values=data.map(v=>v[component%3]),ys=field.y_um,peak=Math.max(...values.map(Math.abs)),scale=peak||1;
  const x=(v:number)=>50+(v-ys[0])/(ys[ys.length-1]-ys[0])*550, y=(v:number)=>87-v/scale*65;
  const points=ys.map((v,i)=>x(v).toFixed(2)+','+y(values[i]).toFixed(2)).join(' ');
  const current=Math.min(index,ys.length-1);
  return <section aria-label="Measured transverse field"><h4>Complex transverse field</h4>
    <div className="field-grid"><label>Field component<select value={component} onChange={e=>setComponent(Number(e.target.value))}>
      {names.map((name,i)=><option key={name} value={i}>{name}</option>)}</select></label>
      <label>Phasor part<select value={imag?'imag':'real'} onChange={e=>setImag(e.target.value==='imag')}><option value="real">Real</option><option value="imag">Imaginary</option></select></label></div>
    <svg viewBox="0 0 620 175" role="img" aria-label={names[component]+' across the slab, shaded core'} style={{width:'100%',height:'auto'}}>
      <rect x={x(-thickness/2)} y="15" width={x(thickness/2)-x(-thickness/2)} height="141" fill="currentColor" opacity=".09"/>
      <line x1="50" y1="87" x2="600" y2="87" stroke="currentColor" opacity=".35"/>
      <polyline points={points} fill="none" stroke="currentColor" strokeWidth="1.6"/>
      <circle cx={x(ys[current])} cy={y(values[current])} r="3" fill="#bb6817"/>
      <g fill="currentColor" fontSize="11"><text x="4" y="23">{format(peak,3)}</text><text x="4" y="150">{format(-peak,3)}</text>
      <text x="50" y="171">{format(ys[0],4)} µm</text><text x="570" y="171">{format(ys.at(-1)!,4)} µm</text></g>
    </svg>
    <label>Transverse field sample<input type="range" min={0} max={ys.length-1} value={current} onChange={e=>setIndex(Number(e.target.value))}/></label>
    <output aria-label="Field sample value" data-value={values[current]} data-y={ys[current]}>y = {format(ys[current])} µm · {imag?'Im':'Re'}({names[component]}) = {format(values[current],8)} in solver units</output>
    <p>Squared overlap with each computed order</p>
    <ul>{field.squared_overlaps.map((v,i)=><li key={i}>Order {i} · {v===null?'No computed field':format(v,7)}</li>)}</ul></section>;
}
export function SlabModeResults({id}:{id:string}){
  const [sample,setSample]=useState(0),[order,setOrder]=useState(0),[data,setData]=useState<Data>(),[error,setError]=useState(''),[retry,setRetry]=useState(0);
  useEffect(()=>{let live=true;setError('');
    request<Data>('/api/jobs/'+id+'/slab-modes?sample='+sample+'&order='+order).then(r=>{if(live)setData(r);}).catch(e=>{if(live)setError(e.message);});
    return()=>{live=false;};
  },[id,sample,order,retry]);
  if(error)return <p role="alert">{error} <button onClick={()=>setRetry(v=>v+1)}>Retry modal fields</button></p>;
  if(!data)return <p role="status">Opening the measured modal spectrum…</p>;
  const ready=data.selected.sample===sample&&data.selected.order===order;
  const selected=data.rows[sample][order];
  return <section aria-label="Guided-mode results"><h3>Guided-mode spectrum</h3>
    <p>{data.metadata.polarization} · native MPB eigenvalues and fields · open-slab analytic reference</p>
    <div className="mesh-scroll"><table><caption>Measured and analytic dispersion</caption><thead><tr>
      {['λ (µm)','Order','Status','n eff','Analytic n eff','Group index','Analytic group index','Squared overlap'].map(v=><th key={v}>{v}</th>)}</tr></thead>
      <tbody>{data.rows.flatMap((bands,j)=>bands.map(r=><tr key={j+'-'+r.order}><td>{data.wavelength_um[j]}</td><td>{r.order}</td>
        <td>{stateText[r.status]??r.status}</td><td>{format(r.neff)}</td><td>{format(r.analytic_neff)}</td><td>{format(r.group_index)}</td><td>{format(r.analytic_group_index)}</td><td>{format(r.profile_overlap,8)}</td></tr>))}</tbody></table></div>
    <div className="field-grid"><label>Inspect wavelength<select value={sample} onChange={e=>setSample(Number(e.target.value))}>{data.wavelength_um.map((w,j)=><option key={j} value={j}>{w} µm</option>)}</select></label>
      <label>Inspect modal order<select value={order} onChange={e=>setOrder(Number(e.target.value))}>{data.rows[sample].map(r=><option key={r.order} value={r.order}>{r.order}</option>)}</select></label></div>
    <p>{stateText[selected.status]??selected.status} · {selected.cutoff_um===null?'Fundamental branch has no finite cutoff':'Cutoff wavelength '+format(selected.cutoff_um)+' µm'}
      {selected.computed?' · β = '+format(selected.beta_rad_per_um)+' rad/µm':''}</p>
    {!ready?<p role="status">Reading selected modal field…</p>:data.field?<><FieldProfile key={sample+'-'+order} field={data.field} polarization={data.metadata.polarization} thickness={data.metadata.geometry_summary.thickness_um}/>
      <p className="studio-muted">{data.metadata.normalization} {data.metadata.phase_convention}</p></>:
      <p role="status">{selected.status==='cutoff'?'The open slab has no bound mode at this wavelength and order.':'The open-slab evanescent tail exceeds the finite-cladding limit. Increase the transverse domain and run again.'}</p>}
  </section>;
}
