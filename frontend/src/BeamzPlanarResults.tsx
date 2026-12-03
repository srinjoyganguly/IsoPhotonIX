import {useEffect,useRef,useState} from 'react';
import {request} from './api';
import './planarPulse.css';
type Row={wavelength_um:number;valid:boolean;reasons:string[];r_real:number;r_imag:number;R:number;r_phase_rad:number|null;
  t_real:number;t_imag:number;T:number;t_phase_rad:number|null;maximum_residual:number;condition:number;late_change:number;
  analytic_reference_phase_error_rad:number;reference_center_modal_difference_rad:number};
type Data={rows:Row[];frame_index:number;frame_times_fs:number[];field_ez:number[][];x_um:number[];y_um:number[];cell_epsilon:number[][];
  metadata:{device:string;amplitude_planes_x_um:number[];timings:{reference:{seconds:number};device:{seconds:number}}}};
const fmt=(v:number|null,n=6)=>v===null?'Masked':String(Number(v.toPrecision(n)));
function Heatmap({d,quantity}:{d:Data;quantity:'ez'|'epsilon'}){
  const field=quantity==='ez',a=field?d.field_ez:d.cell_epsilon;
  const x=field?d.x_um:d.x_um.slice(0,-1).map((v,i)=>(v+d.x_um[i+1])/2),y=field?d.y_um:d.y_um.slice(0,-1).map((v,i)=>(v+d.y_um[i+1])/2);
  const canvas=useRef<HTMLCanvasElement>(null),[ix,setX]=useState(Math.floor(x.length/2)),[iy,setY]=useState(Math.floor(y.length/2));
  const j=Math.min(iy,y.length-1),i=Math.min(ix,x.length-1);
  useEffect(()=>{const c=canvas.current?.getContext('2d');if(!c)return;
    const ny=a.length,nx=a[0].length,im=c.createImageData(nx,ny);
    const high=Math.max(...a.map(row=>Math.max(...row))),low=Math.min(...a.map(row=>Math.min(...row)));
    const scale=Math.max(Math.abs(high),Math.abs(low),1e-30);
    for(let y=0;y<ny;y++)for(let x=0;x<nx;x++){
      const v=a[y][x],t=field?Math.min(1,Math.abs(v)/scale):(v-low)/(high-low||1),sign=v<0;
      const foreground=field?(sign?[26,100,178]:[185,58,48]):[71,103,131],k=4*((ny-y-1)*nx+x);
      for(let p=0;p<3;p++)im.data[k+p]=Math.round(249+(foreground[p]-249)*t);
      im.data[k+3]=255;
    }
    c.putImageData(im,0,0);
  },[a,field]);
  return <figure style={{margin:'1em 0'}}><canvas ref={canvas} width={a[0].length} height={a.length} role="img"
      aria-label={field?'Signed native Ez pulse in the planar circuit':'Native cell-centered dielectric map'} style={{width:'100%',height:'auto',display:'block'}}
      onClick={e=>{const b=e.currentTarget.getBoundingClientRect();setX(Math.max(0,Math.min(x.length-1,Math.floor((e.clientX-b.left)/b.width*x.length))));setY(Math.max(0,Math.min(y.length-1,y.length-1-Math.floor((e.clientY-b.top)/b.height*y.length))));}}/>
    <figcaption>{field?'Signed Ez · blue negative, red positive':'Relative permittivity · darker is higher'} · x {fmt(x[0])} to {fmt(x.at(-1)!)} µm · y {fmt(y[0])} to {fmt(y.at(-1)!)} µm</figcaption>
    <div className="field-grid"><label>Lateral x sample<input type="range" min={0} max={x.length-1} value={i} onChange={e=>setX(Number(e.target.value))}/></label>
      <label>Transverse y sample<input type="range" min={0} max={y.length-1} value={j} onChange={e=>setY(Number(e.target.value))}/></label></div>
    <output aria-label="Native planar sample" data-value={a[j][i]}>({fmt(x[i])}, {fmt(y[j])}) µm · {field?'Ez':'εr'} = {fmt(a[j][i],8)}</output>
  </figure>;
}
export function BeamzPlanarResults({id}:{id:string}){
  const [frame,setFrame]=useState<number>(),[d,setData]=useState<Data>(),[error,setError]=useState(''),[retry,setRetry]=useState(0);
  const [quantity,setQuantity]=useState<'ez'|'epsilon'>('ez');
  useEffect(()=>{let live=true;setError('');request<Data>('/api/jobs/'+id+'/beamz-planar'+(frame===undefined?'':'?frame='+frame)).then(v=>{if(live)setData(v);}).catch(e=>{if(live)setError(e.message);});return()=>{live=false;};},[frame,id,retry]);
  if(error)return <p role="alert">{error} <button onClick={()=>setRetry(n=>n+1)}>Retry pulse results</button></p>;
  if(!d)return <p role="status">Reading the measured planar pulse…</p>;
  return <section className="studio-planar-results" aria-label="Planar pulse results"><h3>Guided pulse transfer</h3>
    <p>Left-port excitation · native amplitude planes x = {d.metadata.amplitude_planes_x_um.map(v=>fmt(v)).join(' and ')} µm</p>
    <div className="mesh-scroll"><table><caption>Fundamental guided power and signed phase</caption><thead><tr>{['λ (µm)','Status','T','Phase t (rad)','R','Phase r (rad)','Fit residual','Late change'].map(v=><th key={v}>{v}</th>)}</tr></thead>
      <tbody>{d.rows.map(r=><tr key={r.wavelength_um}><td>{r.wavelength_um}</td><td>{r.valid?'Qualified':r.reasons.join(' · ')}</td><td>{fmt(r.T)}</td>
        <td>{fmt(r.t_phase_rad)}</td><td>{fmt(r.R)}</td><td>{fmt(r.r_phase_rad)}</td><td>{fmt(r.maximum_residual,4)}</td><td>{fmt(r.late_change,3)}</td></tr>)}</tbody></table></div>
    {d.rows.some(r=>!r.valid)&&<p role="status">Power estimates remain visible for failed samples. Inspect the residual and integration window before using them.</p>}
    <details><summary>Complex coefficients and reference checks</summary><div className="mesh-scroll"><table><thead><tr>{['λ (µm)','Re t','Im t','Re r','Im r','Condition','Straight phase error (rad)'].map(v=><th key={v}>{v}</th>)}</tr></thead>
      <tbody>{d.rows.map(r=><tr key={r.wavelength_um}>{[r.wavelength_um,r.t_real,r.t_imag,r.r_real,r.r_imag,r.condition,r.analytic_reference_phase_error_rad].map((v,i)=><td key={i}>{fmt(v)}</td>)}</tr>)}</tbody></table></div>
      <p>The matched straight run supplies incident power and backward leakage. Native forward and backward bases share electric orientation. Reflection is referenced to the Hy plane half a cell beyond the electric sampler. Phases require a qualified sample and power above 0.001.</p>
    </details>
    <h4>Measured planar fields</h4><div className="field-grid"><label>Map quantity<select value={quantity} onChange={e=>setQuantity(e.target.value as typeof quantity)}>
      <option value="ez">Electric field Ez</option><option value="epsilon">Relative permittivity</option></select></label>
      <label>Stored pulse snapshot<select value={frame??d.frame_index} onChange={e=>setFrame(Number(e.target.value))}>{d.frame_times_fs.map((v,i)=><option key={i} value={i}>{fmt(v,5)} fs</option>)}</select></label></div>
    {(frame===undefined||frame===d.frame_index)?<Heatmap d={d} quantity={quantity}/>:<p role="status">Loading selected native field…</p>}
    <p className="studio-muted">Measured {d.metadata.device.toUpperCase()} study wall time · straight reference {fmt(d.metadata.timings.reference.seconds,4)} s · device {fmt(d.metadata.timings.device.seconds,4)} s</p>
  </section>;
}
