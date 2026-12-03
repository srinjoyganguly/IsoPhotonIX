import {useEffect,useMemo,useRef,useState} from 'react';
import {request} from './api';
import './emeResults.css';

type Row={wavelength_um:number;valid:boolean;computed:boolean;reasons:string[];power?:number[][];s_real?:number[][];s_imag?:number[][];
 phase_valid?:boolean[][];flux_to_all_channels?:number[];maximum_interface_jump?:number;condition?:number;reciprocity?:number;
 open_counts?:number[];outgoing_power_by_side_and_mode?:number[][];beta_real_per_um?:number[][];beta_imag_per_um?:number[][]};
type Face={left_um:number;right_um:number;width_um:number;center_y_um:number;index:number};
type Field={component:string;incident_port:number;wavelength_um:number;real:number[][];imag:number[][];x_um:number[];y_um:number[];epsilon_interior:number[][]};
type Data={rows:Row[];field:Field|null;field_wavelength_index:number;metadata:{geometry_summary:{sections:Face[];cladding_index:number};
 reference_planes_x_um:number[];timings:{total_cpu_wall_s:number}}};
const fmt=(x:number,n=6)=>String(Number(x.toPrecision(n)));
const coeffs=[[0,0,'S11'],[1,0,'S21'],[0,1,'S12'],[1,1,'S22']] as const;

function FieldMap({field,part}:{field:Field;part:string}){
  const fieldValues=useMemo(()=>part==='imag'?field.imag:part==='real'?field.real:part==='epsilon'?field.epsilon_interior:
    field.real.map((r,j)=>r.map((v,i)=>Math.hypot(v,field.imag[j][i]))),[field,part]);
  const y=part==='epsilon'?field.y_um.slice(1,-1):field.y_um,x=field.x_um;
  const [ix,setX]=useState(Math.floor(x.length/2)),[iy,setY]=useState(Math.floor(y.length/2));
  const i=Math.min(ix,x.length-1),j=Math.min(iy,y.length-1),canvas=useRef<HTMLCanvasElement>(null);
  useEffect(()=>{
    const c=canvas.current?.getContext('2d');if(!c)return;
    const nx=x.length,ny=y.length,image=c.createImageData(nx,ny);
    let max=0,min=Infinity;for(const row of fieldValues)for(const v of row){max=Math.max(max,Math.abs(v));min=Math.min(min,v);}
    for(let row=0;row<ny;row++)for(let col=0;col<nx;col++){
      const v=fieldValues[row][col],density=part==='epsilon'?(v-min)/(max-min||1):Math.abs(v)/(max||1);
      const rgb=part==='epsilon'||part==='magnitude'?[18,109,103]:v<0?[46,91,169]:[188,69,54],p=4*((ny-1-row)*nx+col);
      for(let k=0;k<3;k++)image.data[p+k]=Math.round(248+(rgb[k]-248)*density);
      image.data[p+3]=255;
    }
    c.putImageData(image,0,0);
  },[fieldValues,x,y,part]);
  return <figure><canvas role="img" aria-label="Modal field map at physical x and y positions" ref={canvas} width={x.length} height={y.length}
    style={{aspectRatio:(x[x.length-1]-x[0])/(y[y.length-1]-y[0])}}
    onClick={e=>{const b=e.currentTarget.getBoundingClientRect();setX(Math.max(0,Math.min(x.length-1,Math.floor((e.clientX-b.left)/b.width*x.length))));setY(Math.max(0,Math.min(y.length-1,y.length-1-Math.floor((e.clientY-b.top)/b.height*y.length))));}}/>
    <figcaption>x {fmt(x[0])} to {fmt(x.at(-1)!)} µm · y {fmt(y[0])} to {fmt(y.at(-1)!)} µm · {part==='epsilon'?'relative permittivity':part+' '+field.component}</figcaption>
    <div className="field-grid"><label>Modal x sample<input type="range" value={i} min={0} max={x.length-1} onChange={e=>setX(Number(e.target.value))}/></label>
    <label>Modal y sample<input type="range" value={j} min={0} max={y.length-1} onChange={e=>setY(Number(e.target.value))}/></label></div>
    <output aria-label="Modal field sample" data-value={fieldValues[j][i]}>{fmt(x[i])}, {fmt(y[j])} µm · {fmt(fieldValues[j][i],8)}</output>
  </figure>;
}
export function EmeResults({id}:{id:string}){
  const [data,setData]=useState<Data>(),[error,setError]=useState(''),[retry,setRetry]=useState(0),[port,setPort]=useState(0),[component,setComponent]=useState('Ez');
  const [quantity,setQuantity]=useState('power'),[part,setPart]=useState('real'),[index,setIndex]=useState(0);
  useEffect(()=>{let live=true;setError('');request<Data>('/api/jobs/'+id+'/eme?port='+port+'&component='+component).then(value=>{if(live)setData(value);}).catch(e=>{if(live)setError(e.message);});return()=>{live=false;};},[id,port,component,retry]);
  if(error)return <p role="alert">{error} <button onClick={()=>setRetry(n=>n+1)}>Retry modal results</button></p>;
  if(!data)return <p role="status">Reading the recorded mode expansion…</p>;
  const r=data.rows[index],field=data.field,sections=data.metadata.geometry_summary.sections;
  function cell(row:Row,out:number,inc:number){
    if(!row.computed)return 'Unavailable';
    if(quantity==='phase')return row.phase_valid![out][inc]?fmt(Math.atan2(row.s_imag![out][inc],row.s_real![out][inc])):'Masked';
    return fmt((quantity==='power'?row.power:quantity==='real'?row.s_real:row.s_imag)![out][inc]);
  }
  return <section className="studio-eme-results" aria-label="Bilateral mode-matching results">
    <h3>Modal scattering at both ports</h3>
    <p>Reference planes x = {data.metadata.reference_planes_x_um.map(x=>fmt(x)).join(' and ')} µm · {sections.length} physical sections · {fmt(data.metadata.timings.total_cpu_wall_s,4)} s on CPU</p>
    <label>Scattering quantity<select value={quantity} onChange={e=>setQuantity(e.target.value)}><option value="power">Fundamental power |S|²</option><option value="phase">Signed phase (rad)</option><option value="real">Real coefficient</option><option value="imag">Imaginary coefficient</option></select></label>
    <div className="eme-table"><table><caption>Outgoing row, incident column · unit input power</caption><thead><tr><th>λ (µm)</th><th>Qualification</th>{coeffs.map(c=><th key={c[2]}>{c[2]}</th>)}</tr></thead>
    <tbody>{data.rows.map(row=><tr key={row.wavelength_um}><td>{row.wavelength_um}</td><td>{row.valid?'Qualified':row.reasons.join(' · ')}</td>{coeffs.map(([out,inc,label])=><td key={label}>{cell(row,out,inc)}</td>)}</tr>)}</tbody></table></div>
    <details><summary>Channel powers and interface errors</summary>
      <label>Diagnostic wavelength<select value={index} onChange={e=>setIndex(Number(e.target.value))}>{data.rows.map((r,i)=><option key={r.wavelength_um} value={i}>{r.wavelength_um} µm</option>)}</select></label>
      {r.computed?<><p>All outgoing channels · left launch {fmt(r.flux_to_all_channels![0],9)} · right launch {fmt(r.flux_to_all_channels![1],9)}</p>
      <p>Largest relative E/H jump {fmt(r.maximum_interface_jump!)} · |S12 − S21| {fmt(r.reciprocity!)} · maximum condition number {fmt(r.condition!)}</p>
      <p>Open channels in successive sections: {r.open_counts!.join(', ')}. Fundamental transmission and reflection can leave power in other propagating modes.</p>
      <div className="eme-table"><table><caption>Outgoing powers for the selected incident port</caption><thead><tr><th>Order</th><th>Left output</th><th>Right output</th></tr></thead><tbody>{r.outgoing_power_by_side_and_mode![0].map((_,i)=><tr key={i}><td>{i+1}</td>{[0,1].map(side=>{const sec=side?sections.length-1:0;return <td key={side}>{r.beta_imag_per_um![sec][i]>0?'Evanescent':fmt(r.outgoing_power_by_side_and_mode![side][i])}</td>;})}</tr>)}</tbody></table></div></>:<p>{r.reasons.join(' · ')}</p>}
    </details>
    <h4>Reconstructed physical fields</h4>
    <div className="field-grid"><label>Incident port<select value={port} onChange={e=>setPort(Number(e.target.value))}><option value={0}>Left · positive x</option><option value={1}>Right · negative x</option></select></label>
      <label>Field component<select value={component} onChange={e=>setComponent(e.target.value)}>{['Ez','Hx','Hy'].map(c=><option key={c}>{c}</option>)}</select></label>
      <label>Map quantity<select value={part} onChange={e=>setPart(e.target.value)}><option value="real">Real field</option><option value="imag">Imaginary field</option><option value="magnitude">Field magnitude</option><option value="epsilon">Relative permittivity</option></select></label></div>
    {field?(field.component===component&&field.incident_port===port?<><p>{field.wavelength_um} µm · PEC sidewalls · {component==='Ez'?'unit-power electric mode':'magnetic field scaled by vacuum impedance'}</p><FieldMap field={field} part={part}/></>:<p role="status">Reading the selected excitation…</p>):
    <p role="status">Field masked at {data.rows[data.field_wavelength_index].wavelength_um} µm. {data.rows[data.field_wavelength_index].reasons.join(' · ')}</p>}
  </section>;
}
