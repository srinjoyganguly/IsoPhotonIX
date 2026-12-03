import {useEffect,useMemo,useRef,useState} from 'react';
import {request} from './api';
import type {NativeDiffraction} from './ProjectDiffraction';
import {DiffractionPair,type DiffractionJob} from './DiffractionPair';
import './diffraction.css';

type Sample={wavelength_um:number;valid:boolean;reason:string|null;R:number;T:number;r_real:number[];r_imag:number[];t_real:number[];t_imag:number[];
  order_R:number[];order_T:number[];continuity_residual:number};
type Field={x_um:number[];depth_um:number[];real:number[][];imag:number[][];component:'Ey'|'Hy';epsilon:number[][];wavelength_um:number};
type Data={orders:number[];samples:Sample[];field:Field|null;metadata:{actual_device:string;field_component:string;field_reason?:string;config:Pick<NativeDiffraction,'period_um'|'top_index'|'bottom_index'|'incidence_deg'>;reference_planes:string|{front_depth_um:number;rear_depth_um:number};
  solver?:string;relative_residual?:(number|null)[];flux_imbalance?:(number|null)[];grid_shape?:[number,number];cell_pitch_um?:[number,number];
  timings:{synchronized_solver_wall_s:number;cuda_event_elapsed_seconds?:number|null}}};
const fmt=(v:number)=>String(Number(v.toPrecision(7)));
type Quantity='real'|'imag'|'magnitude'|'epsilon';
const quantityLabels=(component:string):[Quantity,string][]=>[['real','Re('+component+')'],['imag','Im('+component+')'],['magnitude','|'+component+'|'],['epsilon','Relative permittivity']];
function value(f:Field,q:Quantity,j:number,i:number){
  if(q==='epsilon')return f.epsilon[j][i];if(q==='real')return f.real[j][i];
  if(q==='imag')return f.imag[j][i];return Math.hypot(f.real[j][i],f.imag[j][i]);
}
function nearest(axis:number[],v:number){
  let lo=0,hi=axis.length-1;while(hi-lo>1){const m=(lo+hi)>>1;if(axis[m]<v)lo=m;else hi=m;}
  return v-axis[lo]<=axis[hi]-v?lo:hi;
}
function fieldScale(f:Field,q:Quantity){
  let lo=Infinity,hi=-Infinity;
  for(let j=0;j<f.depth_um.length;j++)for(let i=0;i<f.x_um.length;i++){const v=value(f,q,j,i);lo=Math.min(lo,v);hi=Math.max(hi,v);}
  return q==='real'||q==='imag'?[-Math.max(Math.abs(lo),Math.abs(hi)),Math.max(Math.abs(lo),Math.abs(hi))]:[lo,hi];
}
function FieldMap({f,finiteDifference=false}:{f:Field;finiteDifference?:boolean}) {
  const [q,setQ]=useState<Quantity>('real'),[i,ix]=useState(Math.floor(f.x_um.length/2)),[j,iz]=useState(Math.floor(f.depth_um.length/2));
  const quantities=quantityLabels(f.component);
  const canvas=useRef<HTMLCanvasElement>(null);
  const [lo,hi]=useMemo(()=>fieldScale(f,q),[f,q]);
  const {x_um:x,depth_um:z}=f;
  useEffect(()=>{
    const c=canvas.current;if(!c)return;const ctx=c.getContext('2d');if(!ctx)return;
    const width=c.width,height=c.height,pixels=ctx.createImageData(width,height);
    const xi=Array.from({length:width},(_,k)=>nearest(x,x[0]+(x[x.length-1]-x[0])*k/(width-1)));
    const zj=Array.from({length:height},(_,k)=>nearest(z,z[0]+(z[z.length-1]-z[0])*k/(height-1)));
    const signed=q==='real'||q==='imag';
    for(let y=0;y<height;y++)for(let k=0;k<width;k++){
      const t=(value(f,q,zj[y],xi[k])-lo)/(hi-lo||1),pos=4*(y*width+k);
      const a=signed?(t<.5?[32,75,153]:[245,247,246]):[239,247,242],b=signed?(t<.5?[245,247,246]:[169,54,33]):[11,91,79];
      const v=signed?(t<.5?2*t:2*t-1):t;
      for(let n=0;n<3;n++)pixels.data[pos+n]=Math.round(a[n]+(b[n]-a[n])*v);pixels.data[pos+3]=255;
    }
    ctx.putImageData(pixels,0,0);
  },[f,q,x,z,lo,hi]);
  return <section className="diffraction-map" aria-label={finiteDifference?'Computed one-period complex field':'Reconstructed one-period complex field'}><h4>Field across one period</h4>
    <p>{fmt(f.wavelength_um)} µm · {x.length} lateral positions × {z.length} physical depths</p>
    <label>Map quantity<select value={q} onChange={e=>setQ(e.target.value as Quantity)}>{quantities.map(([key,l])=><option key={key} value={key}>{l}</option>)}</select></label>
    <div className="diffraction-image"><canvas ref={canvas} width={540} height={236} role="img" aria-label="Native spatial field sampled across x and physical depth"
      onClick={e=>{const r=e.currentTarget.getBoundingClientRect();ix(nearest(x,x[0]+(x.at(-1)!-x[0])*(e.clientX-r.left)/r.width));iz(nearest(z,z[0]+(z.at(-1)!-z[0])*(e.clientY-r.top)/r.height));}}/>
      <i aria-hidden="true" style={{left:100*(x[i]-x[0])/(x.at(-1)!-x[0])+'%',top:100*(z[j]-z[0])/(z.at(-1)!-z[0])+'%'}}/></div>
    <p>x = {fmt(x[0])} to {fmt(x.at(-1)!)} µm, left to right · sampled depth = {fmt(z[0])} to {fmt(z.at(-1)!)} µm, front to rear · colour range {fmt(lo)} to {fmt(hi)}</p>
    <div className="diffraction-controls"><label>Lateral field sample<input aria-label="Lateral field sample" type="range" min="0" max={x.length-1} value={i} onChange={e=>ix(Number(e.target.value))}/></label>
      <label>Depth field sample<input aria-label="Depth field sample" type="range" min="0" max={z.length-1} value={j} onChange={e=>iz(Number(e.target.value))}/></label></div>
    <p data-field-value={value(f,q,j,i)}>x = {fmt(x[i])} µm · depth = {fmt(z[j])} µm · {quantities.find(v=>v[0]===q)?.[1]} = {fmt(value(f,q,j,i))}</p>
  </section>;
}
export function DiffractionResults({id,finiteDifference=false,jobs=[]}:{id:string;finiteDifference?:boolean;jobs?:DiffractionJob[]}) {
  const [data,setData]=useState<Data>(),[error,setError]=useState(''),[retry,setRetry]=useState(0),[bin,setBin]=useState(0),[order,setOrder]=useState(0);
  useEffect(()=>{let live=true;setData(undefined);setError('');
    request<Data>('/api/jobs/'+id+(finiteDifference?'/fdfd':'/periodic')).then(d=>{if(live){setBin(Math.floor(d.samples.length/2));setOrder(0);setData(d);}})
      .catch(e=>{if(live)setError(e.message);});return()=>{live=false;};},[id,retry,finiteDifference]);
  if(error)return <p role="alert" className="studio-error">{error} <button onClick={()=>setRetry(n=>n+1)}>Retry diffraction result</button></p>;
  if(!data)return <p role="status">Reading diffraction amplitudes and spatial fields…</p>;
  const s=data.samples[bin],h=data.orders.indexOf(order),c=data.metadata.config;
  const kx=c.top_index*Math.sin(Math.PI*c.incidence_deg/180)+order*s.wavelength_um/c.period_um;
  const timings=data.metadata.timings;
  const planes=data.metadata.reference_planes;
  const planeLabel=typeof planes==='string'?planes:'Reflection is referenced to depth '+fmt(planes.front_depth_um)+' µm and transmission to '+fmt(planes.rear_depth_um)+' µm.';
  const diagnostic=(v:number|null|undefined)=>typeof v==='number'&&Number.isFinite(v)?fmt(v):'Unavailable';
  return <section className="diffraction-results" aria-label="Measured diffraction orders and fields"><h3>{finiteDifference?'Finite-difference TE diffraction':'Periodic diffraction'}</h3>
    <p>{data.metadata.actual_device} · {data.orders.length} {finiteDifference?'reported diffraction orders':'Fourier orders'} · {data.samples.filter(v=>v.valid).length}/{data.samples.length} numerically resolved wavelengths · {fmt(timings.synchronized_solver_wall_s)} s synchronized wall time
      {timings.cuda_event_elapsed_seconds!=null&&' · '+fmt(timings.cuda_event_elapsed_seconds)+' s CUDA event'}</p>
    {finiteDifference&&<div aria-label="Finite-difference diagnostics"><p>Native z × x grid {data.metadata.grid_shape?.join(' × ')??'unavailable'} · cell pitch (z, x) {data.metadata.cell_pitch_um?.map(v=>fmt(v)).join(', ')??'unavailable'} µm.</p>
      <dl className="study-summary"><div><dt>Relative algebraic residual</dt><dd data-fdfd-diagnostic="residual">{diagnostic(data.metadata.relative_residual?.[bin])}</dd></div>
      <div><dt>Discrete flux imbalance</dt><dd data-fdfd-diagnostic="balance">{diagnostic(data.metadata.flux_imbalance?.[bin])}</dd></div></dl>
      <p>Flux uses the discrete exterior dispersion. A grazing order or disagreement with the continuum propagation threshold masks the wavelength.</p></div>}
    <div className="diffraction-controls"><label>Diffraction wavelength<select value={bin} onChange={e=>setBin(Number(e.target.value))}>{data.samples.map((r,i)=><option key={i} value={i}>{fmt(r.wavelength_um)} µm · {r.valid?'resolved':'masked'}</option>)}</select></label>
      <label>Diffraction order<select value={order} onChange={e=>setOrder(Number(e.target.value))}>{data.orders.map(v=><option key={v} value={v}>{v}</option>)}</select></label></div>
    {s.valid?<><dl className="study-summary">{[['Total reflected power',s.R],['Total transmitted power',s.T],['Lossless balance residual',Math.abs(1-s.R-s.T)],...(finiteDifference?[]:[['Boundary residual',s.continuity_residual]])].map(([l,v])=><div key={l}><dt>{l}</dt><dd data-diffraction-total={l} data-value={v}>{fmt(Number(v))}</dd></div>)}</dl>
      <div className="diffraction-table"><table><caption>Order {order} at {fmt(s.wavelength_um)} µm</caption><thead><tr><th>Output</th><th>Character</th><th>Normal power</th><th>Real {data.metadata.field_component}</th><th>Imaginary {data.metadata.field_component}</th><th>Phase (rad)</th></tr></thead>
      <tbody>{(['r','t'] as const).map(k=>{const p=(k==='r'?s.order_R:s.order_T)[h],re=(k==='r'?s.r_real:s.t_real)[h],im=(k==='r'?s.r_imag:s.t_imag)[h];
        return <tr key={k} data-diffraction-order={k}><th>{k==='r'?'Reflected':'Transmitted'}</th><td>{Math.abs(kx)<(k==='r'?c.top_index:c.bottom_index)?'Propagating':'Evanescent'}</td><td>{fmt(p)}</td><td>{fmt(re)}</td><td>{fmt(im)}</td><td>{p>.01?fmt(Math.atan2(im,re)):'Unresolved'}</td></tr>;})}</tbody></table></div>
      <p>Signed {data.metadata.field_component} amplitudes use a unit incident {data.metadata.field_component} wave. {planeLabel} Phase readouts require normal order power above 0.01.</p></>:<p role="status" className="studio-error">Wavelength masked · {s.reason}</p>}
    {data.field?<FieldMap f={data.field} finiteDifference={finiteDifference}/>:<p role="status">{data.metadata.field_reason||'No spatial field was stored at the requested wavelength.'}</p>}
    <button className="studio-action" onClick={()=>{const a=document.createElement('a'),u=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)+'\n'],{type:'application/json'}));a.href=u;a.download='periodic-diffraction-'+id.slice(0,8)+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000);}}>Export diffraction data JSON</button>
    {data.metadata.field_component==='Ey'&&<DiffractionPair key={id} id={id} finiteDifference={finiteDifference} jobs={jobs}/>}
  </section>;
}
