import {useEffect,useMemo,useState} from 'react';
import {request} from './api';
import {useStudyAdmission} from './ProjectModalStudy';
import {isPeriodicStudy,type PeriodicStudy,type Project} from './projectStore';

export type SpectralLayer={thickness_um:number;ridge_index:number;groove_index:number;fill:number;centre_fraction:number};
export type NativeDiffraction={period_um:number;top_index:number;bottom_index:number;incidence_deg:number;wavelength_um:number[];half_orders:number;layers:SpectralLayer[];field_wavelength_index:number|null};
const optics=[['top_index','Incident medium index',1,8],['bottom_index','Exit medium index',1,8],['background_index','Groove medium index',1,8],['incidence_deg','Incidence angle (degrees)',-80,80]] as const;
export function useDiffractionTarget(device:'cpu'|'gpu'|'',retry=0){
  const [state,setState]=useState<{key:string;available:boolean;label?:string;reason?:string}>();
  const key=device+':'+retry;
  useEffect(()=>{if(!device)return;let live=true;
    request<{available:boolean;reason?:string;device_name?:string}>('/api/periodic/target?device='+device+(retry?'&refresh=true':''))
      .then(r=>{if(live)setState({key,available:r.available,label:r.device_name,reason:r.reason});})
      .catch(e=>{if(live)setState({key,available:false,reason:e.message});});
    return()=>{live=false;};
  },[device,retry,key]);
  return state?.key===key?state:undefined;
}
export function ToothTarget({onChange}:{onChange:(d:'cpu'|'gpu'|'')=>void}){
  const [device,setDevice]=useState<'cpu'|'gpu'|''>('');
  const [retry,setRetry]=useState(0);
  const target=useDiffractionTarget(device,retry);
  useEffect(()=>onChange(target?.available?device:''),[device,target,onChange]);
  return <><p>One repeating tooth at 14.5° incidence. Inspect all reflected and transmitted orders over 1500–1600 nm.</p>
    <label>Diffraction execution target<select required value={device} onChange={e=>{onChange('');setDevice(e.target.value as typeof device);}}>
      <option value="">Choose a local target…</option><option value="cpu">Fourier modal · CPU</option><option value="gpu">Fourier modal · NVIDIA GPU</option></select></label>
    {device&&<p role="status">{target?.available?'Available locally · '+(target.label||device.toUpperCase()):target?.reason||'Checking the selected local target…'}</p>}
    {target&&!target.available&&<button type="button" onClick={()=>setRetry(n=>n+1)}>Retry diffraction target</button>}</>;
}

export function useDiffractionAdmission(project:Project,study?:PeriodicStudy){return useStudyAdmission<NativeDiffraction>(project,study);}
export function DiffractionAdmission({check}:{check:ReturnType<typeof useDiffractionAdmission>}){
  if(check.error)return <p role="alert" className="studio-error">{check.error}</p>;
  const c=check.data;if(!c)return check.checking?<p role="status">Checking the periodic bar geometry…</p>:null;
  return <div aria-label="Periodic geometry check"><p>Period {c.period_um} µm · {2*c.half_orders+1} Fourier orders · incidence from the upper z face</p>
    <LayerTable layers={c.layers}/></div>;
}
export function LayerTable({layers}:{layers:SpectralLayer[]}){
  return <div className="mesh-scroll"><table><caption>Compiled layers, front to rear</caption><thead><tr><th>Layer</th><th>Depth (µm)</th><th>Fill fraction</th><th>Bar index</th><th>Groove index</th></tr></thead>
      <tbody>{layers.map((l,i)=><tr key={i}><th>{i+1}</th><td>{Number(l.thickness_um.toPrecision(7))}</td><td>{Number(l.fill.toPrecision(7))}</td><td>{l.ridge_index}</td><td>{l.groove_index}</td></tr>)}</tbody></table></div>;
}
type FormProps={preferredPolarization?:'periodic-te'|'periodic-tm';project:Project;study?:PeriodicStudy;onApply:(s:PeriodicStudy)=>void};
export function ProjectDiffraction(props:FormProps){
  const useExample=!props.study&&props.project.geometry.name==='Multilevel blazed diffraction cell';
  const [preset,setPreset]=useState<PeriodicStudy['settings']>(),[error,setError]=useState(''),[retry,setRetry]=useState(0);
  useEffect(()=>{if(!useExample)return;let live=true;setError('');
    request<Project>('/api/periodic/example?polarization=tm').then(p=>{
      const sample=p.studies.find(isPeriodicStudy);
      if(!sample||sample.settings.study_type!=='periodic-tm')throw Error('The multilevel grating example did not supply a TM study.');
      if(live)setPreset(sample.settings);
    }).catch(e=>{if(live)setError(e.message);});return()=>{live=false;};
  },[useExample,retry]);
  if(useExample&&!preset)return error?<p role="alert">{error} <button onClick={()=>setRetry(n=>n+1)}>Retry example</button></p>:<p role="status">Reading the multilevel grating settings…</p>;
  return <DiffractionForm {...props} preset={useExample?preset:undefined}/>;
}
function DiffractionForm({project,study,onApply,preset,preferredPolarization}:FormProps&{preset?:PeriodicStudy['settings']}){
  const s=study?.settings??preset;
  const [id]=useState(()=>study?.id??crypto.randomUUID()),[name,setName]=useState(study?.name??(preset?'Multilevel blazed diffraction':'Periodic diffraction'));
  const [mode,setMode]=useState<PeriodicStudy['settings']['study_type']>(study?.settings.study_type??preferredPolarization??preset?.study_type??'periodic-te');
  const [device,setDevice]=useState<'cpu'|'gpu'|''>(study?.settings.device??''),[retry,setRetry]=useState(0);
  const target=useDiffractionTarget(device,retry);
  const [values,setValues]=useState(()=>({top_index:String(s?.top_index??1.44),bottom_index:String(s?.bottom_index??1.44),
    background_index:String(s?.background_index??1.44),incidence_deg:String(s?.incidence_deg??0),half_orders:String(s?.half_orders??15)}));
  const [waves,setWaves]=useState((s?.wavelength_um??[1.5,1.525,1.55,1.575,1.6]).join(', '));
  const [field,setField]=useState(s?.field_wavelength_index==null?'middle':String(s.field_wavelength_index));
  const samples=useMemo(()=>waves.split(/[\s,]+/).filter(Boolean).map(Number),[waves]);
  const draft=useMemo<PeriodicStudy|undefined>(()=>{
    if(!name.trim()||!device||!samples.length||samples.some(v=>!Number.isFinite(v))||Object.values(values).some(v=>!v.trim()||!Number.isFinite(Number(v))))return;
    return {id,name:name.trim(),settings:{schema_version:9,study_type:mode,solver:'fourier-modal',device,wavelength_um:samples,
      field_wavelength_index:field==='middle'?null:Number(field),half_orders:Number(values.half_orders),top_index:Number(values.top_index),
      bottom_index:Number(values.bottom_index),background_index:Number(values.background_index),incidence_deg:Number(values.incidence_deg)}};
  },[id,name,mode,device,samples,field,values]);
  const check=useDiffractionAdmission(project,draft),allowed=!!target?.available&&!!check.data&&!!draft;
  return <form className="studio-form" onSubmit={e=>{e.preventDefault();if(allowed&&draft)onApply(draft);}}>
    <label>Study name<input value={name} onChange={e=>setName(e.target.value)} maxLength={120} required/></label>
    <label>Plane-wave polarization<select value={mode} onChange={e=>setMode(e.target.value as typeof mode)}><option value="periodic-te">TE · electric field along the bars (Ey)</option><option value="periodic-tm">TM · magnetic field along the bars (Hy)</option></select></label>
    <label>Execution target<select required value={device} onChange={e=>setDevice(e.target.value as typeof device)}><option value="">Choose a local target…</option><option value="cpu">Fourier modal · CPU</option><option value="gpu">Fourier modal · NVIDIA GPU</option></select></label>
    {device&&<p role="status">{target?.available?'Selected target available · '+(target.label||device.toUpperCase()):target?.reason||'Checking the selected local target…'}</p>}
    {target&&!target.available&&<button type="button" onClick={()=>setRetry(n=>n+1)}>Retry diffraction target</button>}
    <div className="field-grid">{optics.map(([k,l,lo,hi])=><label key={k}>{l}<input type="number" min={lo} max={hi} required step="any" value={values[k]} onChange={e=>setValues({...values,[k]:e.target.value})}/></label>)}</div>
    <label>Fourier orders on each side<input type="number" required min={1} max={63} value={values.half_orders} onChange={e=>setValues({...values,half_orders:e.target.value})}/></label>
    <label>Vacuum wavelengths (µm)<input value={waves} required onChange={e=>setWaves(e.target.value)} aria-describedby="wave-list-format"/></label>
    <small id="wave-list-format">Enter increasing wavelengths separated by commas.</small>
    <label>Reconstructed field wavelength<select value={field} onChange={e=>setField(e.target.value)}><option value="middle">Middle sample</option>
      {samples.map((v,i)=>Number.isFinite(v)&&<option key={i} value={i}>{v} µm</option>)}</select></label>
    <DiffractionAdmission check={check}/><button className="studio-action primary" disabled={!allowed}>{study?'Apply settings':'Add study'}</button>
  </form>;
}
