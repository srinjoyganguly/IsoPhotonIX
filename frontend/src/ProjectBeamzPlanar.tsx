import {useMemo,useState} from 'react';
import {useStudyAdmission} from './ProjectModalStudy';
import {useModeTarget} from './ProjectSlabModes';
import type {BeamzPlanarStudy,Project} from './projectStore';

const controls=[['cladding_index','Cladding index',1,5],['source_x_um','Launch x (µm)',-100,100],
  ['input_plane_x_um','Input plane x (µm)',-100,100],['output_plane_x_um','Output plane x (µm)',-100,100],
  ['aperture_um','Modal aperture (µm)',.01,12],['pml_um','Absorber thickness (µm)',.4,2],
  ['resolution','Resolution (cells/µm)',12,96],['duration_fs','Pulse run duration (fs)',100,600]] as const;
const defaults={cladding_index:1.44,source_x_um:-2.5,input_plane_x_um:-1,output_plane_x_um:1,aperture_um:4.5,pml_um:.75,resolution:24,duration_fs:220};
type Native=BeamzPlanarStudy['settings']&{geometry:Project['geometry']};
export function useBeamzAdmission(project:Project,study?:BeamzPlanarStudy){return useStudyAdmission<Native>(project,study);}
export function BeamzAdmission({check}:{check:ReturnType<typeof useBeamzAdmission>}){
  if(check.error)return <p className="studio-error" role="alert">{check.error}</p>;
  const c=check.data;if(!c)return check.checking?<p role="status">Checking planar geometry, guard regions and Yee-grid planes…</p>:null;
  const n=c.resolution,half=1/(2*n);
  return <p aria-label="Planar propagation geometry check">{Math.round(c.geometry.domain.x*n)} × {Math.round(c.geometry.domain.y*n)} cells · two local evolutions · Ez sampling planes {c.input_plane_x_um}, {c.output_plane_x_um} µm · native modal reference planes {Number((c.input_plane_x_um+half).toPrecision(7))}, {Number((c.output_plane_x_um+half).toPrecision(7))} µm</p>;
}
export function ProjectBeamzPlanar({project,study,onApply,bindings}:{project:Project;study?:BeamzPlanarStudy;bindings?:{input_core_object_id?:string;output_core_object_id?:string};onApply:(s:BeamzPlanarStudy)=>void}){
  const s=study?.settings,objects=project.geometry.objects;
  const [id]=useState(()=>study?.id??crypto.randomUUID()),[name,setName]=useState(study?.name??'Planar pulse propagation');
  const [left,setLeft]=useState(s?.input_core_object_id??bindings?.input_core_object_id??objects[0]?.id??''),[right,setRight]=useState(s?.output_core_object_id??bindings?.output_core_object_id??objects.find(o=>o.id==='receive')?.id??objects[0]?.id??'');
  const [target,setTarget]=useState(s?.device??''),[retry,setRetry]=useState(0);
  const available=useModeTarget(!!target,retry,'/api/beamz/planar/target?device='+target);
  const [values,setValues]=useState(()=>Object.fromEntries(controls.map(([k])=>[k,String(s?.[k]??defaults[k])])) as Record<keyof typeof defaults,string>);
  const [waves,setWaves]=useState((s?.wavelength_um??[1.5,1.55,1.6]).join(', '));
  const draft=useMemo<BeamzPlanarStudy|undefined>(()=>{
    const w=waves.trim().split(/[\s,]+/).map(Number);
    if(!left||!right||!name.trim()||!target||!waves.trim()||!w.every(Number.isFinite)||Object.values(values).some(v=>!v.trim()||!Number.isFinite(Number(v))))return;
    const settings=Object.fromEntries(controls.map(([k])=>[k,Number(values[k])])) as typeof defaults;
    return {id,name:name.trim(),settings:{...settings,schema_version:12,study_type:'beamz-planar',solver:'beamz',device:target as 'cpu'|'gpu',
      input_core_object_id:left,output_core_object_id:right,wavelength_um:w}};
  },[id,name,left,right,values,waves,target]);
  const check=useBeamzAdmission(project,draft),ready=!!available?.available&&!!draft&&!!check.data;
  return <form className="studio-form" onSubmit={e=>{e.preventDefault();if(ready&&draft)onApply(draft);}}>
    <label>Study name<input value={name} required maxLength={120} onChange={e=>setName(e.target.value)}/></label>
    <div className="field-grid">{(['left','right'] as const).map(side=><label key={side}>{side==='left'?'Input strip':'Output strip'}<select required value={side==='left'?left:right} onChange={e=>(side==='left'?setLeft:setRight)(e.target.value)}>
      <option value="">Select a terminal…</option>{objects.map(o=><option value={o.id} key={o.id}>{o.name}</option>)}</select></label>)}</div>
    <label>Execution target<select required value={target} onChange={e=>setTarget(e.target.value)}><option value="">Choose a local target…</option><option value="cpu">BeamZ · CPU</option><option value="gpu">BeamZ · NVIDIA GPU</option></select></label>
    {target&&<p role="status">{available?.available?'Available · '+available.device_name:available?.reason||'Checking the selected local BeamZ worker…'}</p>}
    {available&&!available.available&&<button type="button" onClick={()=>setRetry(n=>n+1)}>Retry BeamZ target</button>}
    <label>Vacuum wavelengths (µm)<input required value={waves} onChange={e=>setWaves(e.target.value)}/></label>
    <div className="field-grid">{controls.map(([key,label,min,max])=><label key={key}>{label}<input required type="number" step={key==='resolution'?1:'any'} min={min} max={max} value={values[key]} onChange={e=>setValues({...values,[key]:e.target.value})}/></label>)}</div>
    <BeamzAdmission check={check}/><button className="studio-action primary" disabled={!ready}>{study?'Apply settings':'Add study'}</button>
  </form>;
}
