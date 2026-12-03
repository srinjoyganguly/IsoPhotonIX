import {useEffect,useRef,useState} from 'react';
import {request} from './api';
import './electrostatic.css';

const fields={
  potential_V:'Electric potential',Ey_V_per_m:'Lateral electric field Ey',
  Ez_V_per_m:'Vertical electric field Ez',epsilon_r:'Static relative permittivity'
} as const;
type Field=keyof typeof fields;
type Summary={
  capacitance_F_per_m:number;capacitance_energy_F_per_m:number;top_charge_C_per_m:number;
  bottom_charge_C_per_m:number;energy_J_per_m:number;charge_imbalance_relative:number;gauss_residual_relative:number;
  ny:number;nz:number;dy_um:number;dz_um:number;wall_seconds:number;
};
type Result={field:Field;units:string;values:number[][];y_um:number[];z_um:number[];range:[number,number];
  native_shape:number[];summary:Summary;scope:string;actual_device:string};
const sequential=[[24,49,70],[21,114,124],[113,193,165],[253,229,147]];
const diverging=[[40,83,148],[115,171,200],[244,243,227],[228,153,98],[165,65,43]];
const tex=(v:number)=>String(Number(v.toPrecision(5)));
function color(value:number,scale:[number,number],signed:boolean){
  const stops=signed?diverging:sequential;
  const span=scale[1]-scale[0];
  const f=Math.max(0,Math.min(1,span>0?(value-scale[0])/span:.5))*(stops.length-1);
  const j=Math.min(stops.length-2,Math.floor(f));
  return 'rgb('+stops[j].map((a,k)=>Math.round(a+(stops[j+1][k]-a)*(f-j))).join(',')+')';
}
function boundaries(coordinates:number[],lo:number,hi:number){
  return [lo,...coordinates.slice(1).map((v,i)=>(v+coordinates[i])/2),hi];
}
function nearest(values:number[],coordinate:number){
  return values.reduce((best,v,i)=>Math.abs(v-coordinate)<Math.abs(values[best]-coordinate)?i:best,0);
}
function MeasuredMap({result}:{result:Result}){
  const canvas=useRef<HTMLCanvasElement>(null);
  const s=result.summary,y=result.y_um,z=result.z_um;
  const [point,setPoint]=useState(()=>({y:Math.floor(y.length/2),z:Math.floor(z.length/2)}));
  const yi=Math.min(point.y,y.length-1),zi=Math.min(point.z,z.length-1);
  const width=s.ny*s.dy_um,height=s.nz*s.dz_um;
  const signed=result.field==='Ey_V_per_m'||result.field==='Ez_V_per_m';
  const limit=Math.max(Math.abs(result.range[0]),Math.abs(result.range[1]));
  const lo=signed?-limit:result.range[0],hi=signed?limit:result.range[1];
  const unit=result.units==='1'?'':(' '+result.units);
  const palette=signed?diverging:sequential;
  useEffect(()=>{
    const c=canvas.current,ctx=c?.getContext('2d');
    if(!c||!ctx)return;
    // The full raster has the physical aspect ratio. Approximate sample boundaries
    // by adjacent midpoints when the API decimates a large native grid.
    const py=boundaries(y,-width/2,width/2).map(a=>Math.round(c.width*(a/width+.5)));
    const pz=boundaries(z,0,height).map(a=>Math.round(c.height*(1-a/height)));
    for(let row=0;row<z.length;row++)for(let col=0;col<y.length;col++){
      ctx.fillStyle=color(result.values[row][col],[lo,hi],signed);
      ctx.fillRect(py[col],pz[row+1],py[col+1]-py[col],pz[row]-pz[row+1]);
    }
    const yPixel=(y[yi]/width+.5)*c.width,zPixel=(1-z[zi]/height)*c.height;
    for(const [stroke,line] of [['#fff',4],['#1b2832',1.4]] as const){
      ctx.strokeStyle=stroke;ctx.lineWidth=line;ctx.beginPath();
      ctx.arc(yPixel,zPixel,5,0,2*Math.PI);ctx.stroke();
    }
  },[result,y,z,width,height,signed,lo,hi,yi,zi]);
  // Derive both dimensions from the same scale for undistorted ordinary sections.
  const pxPerUm=Math.min(900/width,560/height);
  const pw=Math.max(1,Math.round(width*pxPerUm)),ph=Math.max(1,Math.round(height*pxPerUm));
  return <figure className="electro-map">
    <figcaption>{fields[result.field]}{unit&&' ('+unit.trim()+')'} · y–z section</figcaption>
    <div className="electro-imageframe" style={{maxWidth:pw}}>
      <div className="electro-edge">Top electrode · z = {tex(height)} µm</div>
      <canvas ref={canvas} role="img" aria-label={fields[result.field]+' measured across y and z'} width={pw} height={ph}
        onClick={e=>{const r=e.currentTarget.getBoundingClientRect();setPoint({
          y:nearest(y,((e.clientX-r.left)/r.width-.5)*width),z:nearest(z,(1-(e.clientY-r.top)/r.height)*height)
        });}}/>
      <div className="electro-edge">Bottom electrode · z = 0 µm</div>
      <div className="electro-endpoints"><span>{tex(-width/2)} µm</span><span>y</span><span>{tex(width/2)} µm</span></div>
    </div>
    <div className="electro-legend"><span>{tex(lo)}{unit}</span><span aria-hidden="true"
      style={{background:'linear-gradient(to right,'+palette.map(c=>'rgb('+c.join(',')+')').join(',')+')'}}/>
      <span>{tex(hi)}{unit}</span></div>
    <div className="electro-sample"><label>Sample column<input type="number" min={1} max={y.length} value={yi+1}
      onChange={e=>setPoint(p=>({...p,y:Math.max(0,Math.min(y.length-1,Math.floor(Number(e.target.value)||1)-1))}))}/></label>
      <label>Sample row<input type="number" min={1} max={z.length} value={zi+1}
        onChange={e=>setPoint(p=>({...p,z:Math.max(0,Math.min(z.length-1,Math.floor(Number(e.target.value)||1)-1))}))}/></label>
      <output aria-label="Measured point value">y = {tex(y[yi])} µm, z = {tex(z[zi])} µm · {tex(result.values[zi][yi])}{unit}</output>
    </div>
  </figure>;
}
export function ElectrostaticResults({id}:{id:string}){
  const [field,setField]=useState<Field>('potential_V');
  const [record,setRecord]=useState<{key:string;data?:Result;error?:string}>();
  const key=id+'/'+field;
  useEffect(()=>{
    let alive=true;
    request<Result>('/api/jobs/'+encodeURIComponent(id)+'/electrostatics?field='+field+'&samples=128')
      .then(data=>{if(alive)setRecord({key,data});}).catch(err=>{if(alive)setRecord({key,error:err.message});});
    return ()=>{alive=false;};
  },[id,field,key]);
  const current=record?.key===key?record:undefined;
  const data=current?.data,s=data?.summary;
  return <section className="electro-results" aria-label="Electrostatic field results">
    <h4>Electrode charge and capacitance</h4>
    {s&&<dl className="study-summary">
      {[
        ['Capacitance from charge',tex(s.capacitance_F_per_m*1e12)+' pF/m'],
        ['Capacitance from energy',tex(s.capacitance_energy_F_per_m*1e12)+' pF/m'],
        ['Stored energy',tex(s.energy_J_per_m*1e12)+' pJ/m'],
        ['Bottom electrode charge',tex(s.bottom_charge_C_per_m*1e12)+' pC/m'],
        ['Top electrode charge',tex(s.top_charge_C_per_m*1e12)+' pC/m']
      ].map(([label,value])=><div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}
    </dl>}
    <label className="electro-switch">Field to inspect<select value={field} onChange={e=>setField(e.target.value as Field)}>
      {Object.entries(fields).map(([k,v])=><option key={k} value={k}>{v}</option>)}
    </select></label>
    {current?.error ? <p className="studio-error" role="alert">{current.error}</p>:
      !data||!s ? <p role="status">Reading stored electrostatic measurements…</p> : <>
      <MeasuredMap result={data}/>
      <details><summary>Measurement and conservation</summary>
        <p>{data.scope}</p><p>Native grid {s.ny} × {s.nz} cells · displayed {data.y_um.length} × {data.z_um.length} samples · {data.actual_device} · {tex(s.wall_seconds)} s</p>
        <p>Relative charge imbalance {s.charge_imbalance_relative.toExponential(3)} · relative Gauss residual {s.gauss_residual_relative.toExponential(3)}</p>
      </details></>}
  </section>;
}
