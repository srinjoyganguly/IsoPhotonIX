import { useEffect,useMemo,useRef,useState } from 'react';
import { request } from './api';

type FieldData = {
  field:string;source_sha256:string;amplitude_unit:string;wavelength_um:number[];
  sample_z_um:number[];pixel_z_edges_um:number[];shape:number[];payload:string;
};
type Plane = FieldData & (
  {kind?:'spectrum';plane_x_um:number;sample_y_um:number[];pixel_y_edges_um:number[]} |
  {kind:'transient';guide_receiver_x_um:number;plane_y_um:number;detector_sample_fs:number;completed_steps:number;sample_x_um:number[];pixel_x_edges_um:number[]}
);

const frame={left:68,right:597,top:20,bottom:374,width:630,height:422};
function decoded(plane:Plane){
  const bytes=Uint8Array.from(atob(plane.payload),c=>c.charCodeAt(0));
  const view=new DataView(bytes.buffer);
  const count=plane.shape.reduce((a,b)=>a*b,1);
  if(view.byteLength!==4*count)throw Error('Recorded field length differs from its physical grid.');
  return Float32Array.from({length:count},(_,i)=>view.getFloat32(4*i,true));
}
function nearest(v:number[],x:number){
  return v.reduce((best,at,index)=>Math.abs(x-at)<Math.abs(x-v[best])?index:best,0);
}

function Plot({plane}:{plane:Plane}){
  const values=useMemo(()=>decoded(plane),[plane]);
  const transient=plane.kind==='transient';
  const horizontal=transient?'x':'y';
  const samples=transient?plane.sample_x_um:plane.sample_y_um;
  const [wave,chooseWave]=useState(()=>transient?0:nearest(plane.wavelength_um,1.55)),[part,choosePart]=useState(0);
  const [yi,chooseY]=useState(()=>nearest(samples,0)),[zi,chooseZ]=useState(()=>nearest(plane.sample_z_um,.13));
  const canvas=useRef<HTMLCanvasElement>(null);
  const ny=samples.length,nz=plane.sample_z_um.length,stride=ny*nz;
  const quadratures=plane.shape[1],offset=(quadratures*wave+part)*stride;
  const y=transient?plane.pixel_x_edges_um:plane.pixel_y_edges_um,z=plane.pixel_z_edges_um;
  const top=frame.top, bottom=frame.bottom, left=frame.left,right=frame.right;
  const px=(v:number)=>left+(v-y[0])*(right-left)/(y[ny]-y[0]);
  const py=(v:number)=>bottom-(v-z[0])*(bottom-top)/(z[nz]-z[0]);
  const max=useMemo(()=>{
    let a=0;
    for(let j=quadratures*wave*stride;j<quadratures*(wave+1)*stride;j++)a=Math.max(a,Math.abs(values[j]));
    return a;
  },[values,wave,stride,quadratures]);
  useEffect(()=>{
    const ctx=canvas.current?.getContext('2d');if(!ctx)return;
    ctx.fillStyle='#fff';ctx.fillRect(0,0,frame.width,frame.height);
    for(let j=0;j<ny;j++)for(let k=0;k<nz;k++){
      const t=max?values[offset+j*nz+k]/max:0;
      const f=Math.min(1,Math.abs(t));
      const end=t<0?[49,84,157]:[179,47,66];
      ctx.fillStyle=`rgb(${end.map(v=>Math.round(251+(v-251)*f)).join(',')})`;
      const xx=px(y[j]),yy=py(z[k+1]);
      ctx.fillRect(xx,yy,px(y[j+1])-xx+.25,py(z[k])-yy+.25);
    }
    if(transient){
      ctx.save();ctx.strokeStyle='#334155';ctx.setLineDash([4,4]);ctx.lineWidth=1;
      for(const at of [plane.guide_receiver_x_um,0]){
        ctx.beginPath();ctx.moveTo(px(at),top);ctx.lineTo(px(at),bottom);ctx.stroke();
      }
      ctx.beginPath();ctx.moveTo(left,py(0));ctx.lineTo(right,py(0));ctx.stroke();ctx.restore();
    }
    ctx.strokeStyle='#354059';ctx.lineWidth=1;ctx.strokeRect(left,top,right-left,bottom-top);
    ctx.font='15px sans-serif';ctx.fillStyle='#243249';
    ctx.textAlign='center';
    for(let j=0;j<=4;j++){
      const t=j/4, x=left+(right-left)*t;
      ctx.fillText((y[0]+t*(y[ny]-y[0])).toFixed(2),x,bottom+21);
    }
    ctx.fillText(`${horizontal} (µm)`,(left+right)/2,bottom+42);
    ctx.textAlign='right';
    for(let j=0;j<=4;j++){
      const t=j/4;ctx.fillText((z[0]+t*(z[nz]-z[0])).toFixed(2),left-7,bottom-t*(bottom-top)+5);
    }
    ctx.save();ctx.translate(15,(top+bottom)/2);ctx.rotate(-Math.PI/2);ctx.textAlign='center';ctx.fillText('z (µm)',0,0);ctx.restore();
    const u=px(samples[yi]),v=py(plane.sample_z_um[zi]);
    ctx.strokeStyle='#fff';ctx.lineWidth=4;ctx.beginPath();ctx.arc(u,v,5,0,2*Math.PI);ctx.stroke();
    ctx.strokeStyle='#131a27';ctx.lineWidth=1.5;ctx.stroke();
  },[values,plane,ny,nz,offset,max,yi,zi,y,z,samples,horizontal,transient]);
  return <>
    {!transient&&<>
    <label>Field wavelength <select value={wave} onChange={e=>chooseWave(Number(e.target.value))}>
      {plane.wavelength_um.map((w,i)=><option key={w} value={i}>{Math.round(1000*w)} nm</option>)}</select></label>
    <label>Ey quadrature <select value={part} onChange={e=>choosePart(Number(e.target.value))}>
      <option value={0}>Real</option><option value={1}>Imaginary</option></select></label></>}
    <canvas width={frame.width} height={frame.height} ref={canvas} tabIndex={0} role="img"
      aria-label={transient?'Signed instantaneous Ey across the grating and taper. Choose a sample by clicking or using the arrow keys.':'Signed output-strip Ey. Choose a grid point by clicking or using the arrow keys.'}
      style={{display:'block',width:'100%',maxWidth:630,height:'auto'}}
      onClick={e=>{
        const box=e.currentTarget.getBoundingClientRect(),xp=(e.clientX-box.left)*frame.width/box.width,yp=(e.clientY-box.top)*frame.height/box.height;
        if(xp<left||xp>right||yp<top||yp>bottom)return;
        chooseY(nearest(samples,y[0]+(xp-left)*(y[ny]-y[0])/(right-left)));
        chooseZ(nearest(plane.sample_z_um,z[0]+(bottom-yp)*(z[nz]-z[0])/(bottom-top)));
      }}
      onKeyDown={e=>{
        const move:Record<string,[number,number]>={ArrowRight:[1,0],ArrowLeft:[-1,0],ArrowUp:[0,1],ArrowDown:[0,-1]};
        if(!move[e.key])return;e.preventDefault();const [dy,dz]=move[e.key];
        chooseY(Math.max(0,Math.min(ny-1,yi+dy)));chooseZ(Math.max(0,Math.min(nz-1,zi+dz)));
      }}/>
    <p>Blue −{max.toExponential(3)} · zero · red +{max.toExponential(3)} ({plane.amplitude_unit}). {transient?`At ${plane.detector_sample_fs.toFixed(3)} fs and y = ${plane.plane_y_um.toFixed(5)} µm. The axes use independent scales to show the silicon layer.`:`Sample plane x = ${plane.plane_x_um.toFixed(3)} µm.`}</p>
    <p aria-live="polite" aria-label={transient?'Measured longitudinal field sample':'Measured strip field sample'}>{horizontal} = {samples[yi].toFixed(4)} µm, z = {plane.sample_z_um[zi].toFixed(4)} µm · {transient?'Instantaneous':part?'Im':'Re'} Ey = {values[offset+yi*nz+zi].toExponential(6)}</p>
    {transient&&<p>Dashed lines mark the strip receiver at x = {plane.guide_receiver_x_um.toFixed(3)} µm, the grating origin at x = 0 and the silicon base at z = 0.</p>}
    <p>{transient?'Native solver state':'Native field archive'} SHA-256 <code>{plane.source_sha256}</code></p>
  </>;
}

export function NonuniformStripField({endpoint='/api/benchmarks/metric-gratings/compact-40/field',title='Inspect the signed output-strip field'}:{endpoint?:string;title?:string}={}){
  const [plane,setPlane]=useState<Plane|null>(null),[error,setError]=useState(''),[busy,setBusy]=useState(false);
  async function load(){
    if(plane||busy)return;setBusy(true);setError('');
    try{setPlane(await request<Plane>(endpoint));}
    catch(e){setError(e instanceof Error?e.message:String(e));}finally{setBusy(false);}
  }
  return <details className="fiber-field" onToggle={e=>{if(e.currentTarget.open)void load();}}>
    <summary>{title}</summary>
    {busy&&<p role="status">Loading native field samples…</p>}
    {error&&<p role="alert">{error} <button type="button" onClick={()=>void load()}>Retry</button></p>}
    {plane&&<Plot plane={plane}/>}
  </details>;
}
