import {StripFieldMap} from './StripFieldMap';
import {useEffect,useState,useMemo} from 'react';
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

export type StripFieldResult={quantity:string;field:(number|null)[][];y_um:number[];z_um:number[];native_min:number|null;native_max:number|null;phase_support:{relative_amplitude_floor:number;resolved_nodes:number;total_nodes:number}|null;display_stride:number[];
  metadata:{config:Config;actual_device:string;derived_interface_area_um2?:Record<'all-faces'|'y-priority'|'z-priority',number>;grid_shape_yz:number[];metrics:{qualified:boolean;qualification_reasons:string[];n_eff:number;
    mode_area_um2:number;power_integral:number;energy_velocity_over_c:number;edge_intensity_fraction:number;relative_frequency_residual:number}}};
const labels:Record<string,string>={intensity:'Electric intensity |E|²',power_x:'Signed forward power density',epsilon:'Relative permittivity'};
for(const k of ['E','H','D'])for(const a of ['x','y','z']){
  for(const [part,title] of Object.entries({real:'real',imag:'imaginary',abs:'magnitude',phase:'phase'})){
    labels[k+a+'_'+part]=k+a+' · '+title;
  }
}
export function StripModeResults({id}:{id:string}){
  const [quantity,setQuantity]=useState('intensity'),[result,setResult]=useState<StripFieldResult>(),[error,setError]=useState('');
  useEffect(()=>{let live=true;setResult(undefined);setError('');
    request<StripFieldResult>('/api/jobs/'+id+'/strip-mode?quantity='+quantity).then(r=>{if(live)setResult(r);}).catch(e=>{if(live)setError(e.message);});
    return()=>{live=false;};},[id,quantity]);
  const m=result?.metadata.metrics;
  return <section className="studio-card" aria-label="Measured rectangular strip mode"><h3>Transverse vector mode</h3>
    <label>Displayed physical quantity<select value={quantity} onChange={e=>setQuantity(e.target.value)}>{Object.entries(labels).map(([k,s])=><option key={k} value={k}>{s}</option>)}</select></label>
    {error?<p role="alert">{error}</p>:result&&m?<><p><strong>{result.metadata.config.family} · n_eff {fmt(m.n_eff)}</strong></p>
      <p>Native nodal area {fmt(m.mode_area_um2)} µm²{result.metadata.derived_interface_area_um2&&
        <> · interface-integrated area {fmt(result.metadata.derived_interface_area_um2['all-faces'])} µm²</>}</p>
      <p role="status">{m.qualified?'Native mode checks passed':'Qualification withheld · '+m.qualification_reasons.join(', ')}</p>
      <StripFieldMap key={quantity} data={result} label={labels[quantity]} job={id}/><p>{result.metadata.grid_shape_yz.join(' × ')} native samples · edge intensity {fmt(100*m.edge_intensity_fraction)}% ·
      frequency residual {m.relative_frequency_residual.toExponential(2)} · normalized forward power {fmt(m.power_integral)}.</p>
      <p>Both areas integrate all three electric components. The interface integral reconstructs the normal electric field from the displacement on each side of the core. This model extends the core uniformly along x. Refine the transverse grid and cladding window to check convergence.</p></>:<p role="status">Reading the native vector field…</p>}
  </section>;
}
