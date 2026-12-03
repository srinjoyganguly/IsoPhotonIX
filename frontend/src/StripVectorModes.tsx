import {useEffect,useRef,useState,useMemo} from 'react';
import {request} from './api';
import type {Project,StripModeStudy} from './projectStore';
import {useStudyAdmission} from './ProjectModalStudy';
import {useModeTarget} from './ProjectSlabModes';

type Config=StripModeStudy['settings']&{geometry:Project['geometry']};
const fmt=(n:number)=>Number(n.toPrecision(6)).toString();
export function useStripAdmission(project:Project,study?:StripModeStudy){return useStudyAdmission<Config>(project,study);}
export function StripAdmission({check}:{check:ReturnType<typeof useStripAdmission>}){
  if(check.error)return <p className="studio-error" role="alert">{check.error}</p>;
  if(!check.data)return check.checking?<p role="status">Checking the transverse cross-section…</p>:null;
  const c=check.data,o=c.geometry.objects.find(x=>x.id===c.core_object_id)!;
  return <p aria-label="Rectangular strip geometry check">{fmt(o.size.y)} × {fmt(o.size.z)} µm core in a {fmt(c.geometry.domain.y)} × {fmt(c.geometry.domain.z)} µm transverse window. Propagation along +x.</p>;
}

export function StripModeForm({project,study,onApply}:{project:Project;study?:StripModeStudy;onApply:(s:StripModeStudy)=>void}){
  const s=study?.settings;
  const [name,setName]=useState(study?.name??'Finite strip vector mode'),[id]=useState(()=>study?.id??crypto.randomUUID());
  const [core,setCore]=useState(s?.core_object_id??project.geometry.objects[0]?.id??'');
  const [family,setFamily]=useState<StripModeStudy['settings']['family']>(s?.family??'quasi-TE');
  const [resolution,setResolution]=useState(String(s?.resolution??48)),[wave,setWave]=useState(String(s?.wavelength_um??1.55));
  const [clad,setClad]=useState(String(s?.cladding_index??Math.sqrt(2.1249983698346497)));
  const [target,setTarget]=useState(s?'mpb/cpu':''), available=useModeTarget(!!target);
  const ready=core&&name.trim()&&Number.isInteger(Number(resolution))&&Number(resolution)>=16&&Number(resolution)<=192&&Number(wave)>=.35&&Number(clad)>=1;
  const draft=useMemo<StripModeStudy|undefined>(()=>ready&&target==='mpb/cpu'?{id,name:name.trim(),settings:{schema_version:17,study_type:'strip-vector-modes',solver:'mpb',device:'cpu',
    core_object_id:core,family,wavelength_um:Number(wave),resolution:Number(resolution),cladding_index:Number(clad)}}:undefined,[id,name,core,clad,family,wave,resolution,ready,target]);
  const check=useStripAdmission(project,draft);
  return <form className="studio-form" onSubmit={e=>{e.preventDefault();if(draft&&check.data&&available?.available)onApply(draft);}}>
    <label>Study name<input value={name} maxLength={120} onChange={e=>setName(e.target.value)} required/></label>
    <label>Strip core<select value={core} onChange={e=>setCore(e.target.value)}>{project.geometry.objects.map(o=><option key={o.id} value={o.id}>{o.name}</option>)}</select></label>
    <label>Mode family<select value={family} onChange={e=>setFamily(e.target.value==='quasi-TM'?'quasi-TM':'quasi-TE')}><option>quasi-TE</option><option>quasi-TM</option></select></label>
    <div className="field-grid">{([['Vacuum wavelength (µm)',wave,setWave,.35,5,'any'],['Cladding index',clad,setClad,1,8,'any'],['Transverse cells per µm',resolution,setResolution,16,192,1]] as const).map(([n,v,set,min,max,step])=><label key={n}>{n}<input type="number" value={v} min={min} max={max} step={step} required onChange={e=>set(e.target.value)}/></label>)}</div>
    <label>Cross-section execution target<select value={target} onChange={e=>setTarget(e.target.value)}><option value="">Choose a local target…</option><option value="mpb/cpu">MPB · CPU</option></select></label>
    {target&&!available?.available&&<p role="status">{available?.reason??'Checking the local MPB installation…'}</p>}
    <StripAdmission check={check}/>
    <button className="studio-action primary" disabled={!draft||!check.data||!available?.available}>{study?'Apply settings':'Add study'}</button>
  </form>;
}

type Result={quantity:string;field:number[][];y_um:number[];z_um:number[];native_min:number;native_max:number;display_stride:number[];
  metadata:{config:Config;actual_device:string;grid_shape_yz:number[];metrics:{qualified:boolean;qualification_reasons:string[];n_eff:number;
    mode_area_um2:number;power_integral:number;energy_velocity_over_c:number;edge_intensity_fraction:number;relative_frequency_residual:number}}};
const labels:Record<string,string>={intensity:'Electric intensity |E|²',power_x:'Signed forward power density',epsilon:'Relative permittivity'};
for(const k of ['E','H','D'])for(const a of ['x','y','z'])for(const part of ['real','imag'])labels[k+a+'_'+part]=k+a+' · '+(part==='real'?'real':'imaginary');
function StripMap({data}:{data:Result}){
  const canvas=useRef<HTMLCanvasElement>(null),[iy,setY]=useState(Math.floor(data.y_um.length/2)),[iz,setZ]=useState(Math.floor(data.z_um.length/2));
  const nx=data.y_um.length,nz=data.z_um.length;const y=Math.min(iy,nx-1),z=Math.min(iz,nz-1);
  useEffect(()=>{
    const ctx=canvas.current?.getContext('2d');if(!ctx)return;
    const img=ctx.createImageData(nx,nz),signed=data.native_min<0&&data.quantity!=='epsilon'&&data.quantity!=='intensity';
    const peak=Math.max(Math.abs(data.native_min),Math.abs(data.native_max),Number.MIN_VALUE);
    for(let j=0;j<nz;j++)for(let i=0;i<nx;i++){
      const v=data.field[j][i],t=signed?v/peak:(v-data.native_min)/(data.native_max-data.native_min||1);
      const rgb=signed?(t<0?[242+201*t,244+158*t,246+57*t]:[242-50*t,244-189*t,246-153*t]):
        [19+210*t*t,34+182*t,65+96*Math.sin(Math.PI*t/2)];
      const k=4*((nz-1-j)*nx+i);for(let c=0;c<3;c++)img.data[k+c]=rgb[c];img.data[k+3]=255;
    }
    ctx.putImageData(img,0,0);
  },[data,nx,nz]);
  return <figure style={{margin:'1rem 0'}}><figcaption>{labels[data.quantity]} · y horizontal, z vertical</figcaption>
    <canvas ref={canvas} width={nx} height={nz} role="img" aria-label={'Measured transverse '+labels[data.quantity]}
      style={{display:'block',width:'min(100%, 440px)',height:'auto',aspectRatio:String(data.metadata.config.geometry.domain.y/data.metadata.config.geometry.domain.z),imageRendering:'pixelated',cursor:'crosshair'}}
      onPointerDown={e=>{const r=e.currentTarget.getBoundingClientRect();setY(Math.max(0,Math.min(nx-1,Math.floor((e.clientX-r.left)/r.width*nx))));setZ(Math.max(0,Math.min(nz-1,nz-1-Math.floor((e.clientY-r.top)/r.height*nz))));}}/>
    <p>Native range {fmt(data.native_min)} to {fmt(data.native_max)}. Display stride y × z · {data.display_stride.join(' × ')}.</p>
    <div className="field-grid"><label>y sample<input type="range" min={0} max={nx-1} value={y} onChange={e=>setY(Number(e.target.value))}/></label>
    <label>z sample<input type="range" min={0} max={nz-1} value={z} onChange={e=>setZ(Number(e.target.value))}/></label></div>
    <output aria-label="Physical field sample" data-value={data.field[z][y]}>y {fmt(data.y_um[y])} µm · z {fmt(data.z_um[z])} µm · {fmt(data.field[z][y])}</output></figure>;
}
export function StripModeResults({id}:{id:string}){
  const [quantity,setQuantity]=useState('intensity'),[result,setResult]=useState<Result>(),[error,setError]=useState('');
  useEffect(()=>{let live=true;setResult(undefined);setError('');
    request<Result>('/api/jobs/'+id+'/strip-mode?quantity='+quantity).then(r=>{if(live)setResult(r);}).catch(e=>{if(live)setError(e.message);});
    return()=>{live=false;};},[id,quantity]);
  const m=result?.metadata.metrics;
  return <section className="studio-card" aria-label="Measured rectangular strip mode"><h3>Transverse vector mode</h3>
    <label>Displayed physical quantity<select value={quantity} onChange={e=>setQuantity(e.target.value)}>{Object.entries(labels).map(([k,s])=><option key={k} value={k}>{s}</option>)}</select></label>
    {error?<p role="alert">{error}</p>:result&&m?<><p><strong>{result.metadata.config.family} · n_eff {fmt(m.n_eff)}</strong> · mode area {fmt(m.mode_area_um2)} µm²</p>
      <p role="status">{m.qualified?'Native mode checks passed':'Qualification withheld · '+m.qualification_reasons.join(', ')}</p>
      <StripMap data={result}/><p>{result.metadata.grid_shape_yz.join(' × ')} native samples · edge intensity {fmt(100*m.edge_intensity_fraction)}% ·
      frequency residual {m.relative_frequency_residual.toExponential(2)} · normalized forward power {fmt(m.power_integral)}.</p>
      <p>The area integrates all three electric components. This model extends the core uniformly along x. Refine the transverse grid and cladding window to check convergence.</p></>:<p role="status">Reading the native vector field…</p>}
  </section>;
}
