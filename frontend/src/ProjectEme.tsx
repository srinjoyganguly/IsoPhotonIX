import {useMemo,useState} from 'react';
import {useStudyAdmission} from './ProjectModalStudy';
import {useModeTarget} from './ProjectSlabModes';
import type {EmeStudy,Project} from './projectStore';

export function useEmeAdmission(project:Project,study?:EmeStudy){return useStudyAdmission<EmeStudy['settings'] & {geometry:Project['geometry']}>(project,study);}
export function EmeAdmission({check}:{check:ReturnType<typeof useEmeAdmission>}){
  if(check.error)return <p role="alert" className="studio-error">{check.error}</p>;
  if(!check.data)return check.checking?<p role="status">Checking the section faces and physical port planes…</p>:null;
  const cfg=check.data;
  return <p aria-label="Physical mode-matching geometry">{cfg.section_object_ids.length} contiguous section{cfg.section_object_ids.length===1?'':'s'} · reference planes x = {cfg.left_plane_x_um} and {cfg.right_plane_x_um} µm · conducting walls y = ±{cfg.geometry.domain.y/2} µm</p>;
}
const fields=[['cladding_index','Cladding index',1,6],['left_plane_x_um','Left reference plane x (µm)',-500,500],
  ['right_plane_x_um','Right reference plane x (µm)',-500,500],['resolution','Transverse resolution (cells/µm)',12,192],
  ['mode_count','Retained modes per section',1,64],['field_x_samples','Longitudinal field samples',33,321]] as const;
const defaults={cladding_index:1,left_plane_x_um:-1,right_plane_x_um:1,resolution:48,mode_count:24,field_x_samples:129};
export function ProjectEme({project,study,onApply}:{project:Project;study?:EmeStudy;onApply:(s:EmeStudy)=>void}){
  const s=study?.settings,[id]=useState(()=>study?.id??crypto.randomUUID()),[name,setName]=useState(study?.name??'Finite-wall modal scattering');
  const [target,setTarget]=useState(s?.device??''),[retry,setRetry]=useState(0);
  const native=useModeTarget(!!target,retry,'/api/modes/eme/target');
  const [values,setValues]=useState(()=>Object.fromEntries(fields.map(([k])=>[k,String(s?.[k]??defaults[k])])) as Record<keyof typeof defaults,string>);
  const [waves,setWaves]=useState((s?.wavelength_um??[1.5,1.55,1.6]).join(', '));
  const [field,setField]=useState(s?.field_wavelength_index??1);
  const list=useMemo(()=>waves.trim()?waves.trim().split(/[\s,]+/).map(Number):[],[waves]);
  const ordered=useMemo(()=>[...project.geometry.objects].sort((a,b)=>(a.position.x-a.size.x/2)-(b.position.x-b.size.x/2)),[project.geometry.objects]);
  const draft=useMemo<EmeStudy|undefined>(()=>{
    if(!target||!name.trim()||!list.length||!list.every(Number.isFinite)||Object.values(values).some(v=>!v.trim()||!Number.isFinite(Number(v))))return;
    const numbers=Object.fromEntries(fields.map(([k])=>[k,Number(values[k])])) as typeof defaults;
    return {id,name:name.trim(),settings:{schema_version:14,study_type:'planar-eme',solver:'eigenmode-expansion',device:'cpu',
      section_object_ids:ordered.map(o=>o.id),wavelength_um:list,field_wavelength_index:field,...numbers}};
  },[target,name,list,values,id,field,ordered]);
  const check=useEmeAdmission(project,draft),ready=!!native?.available&&!!check.data&&!!draft;
  return <form className="studio-form" onSubmit={e=>{e.preventDefault();if(ready&&draft)onApply(draft);}}>
    <label>Study name<input required value={name} maxLength={120} onChange={e=>setName(e.target.value)}/></label>
    <label>Execution target<select required value={target} onChange={e=>setTarget(e.target.value)}><option value="">Choose a local target…</option><option value="cpu">Eigenmode expansion · CPU</option></select></label>
    {target&&<p role="status">{native?.available?'Available · '+native.device_name:native?.reason||'Checking the CPU mode solver…'}</p>}
    {native&&!native.available&&<button type="button" onClick={()=>setRetry(n=>n+1)}>Retry CPU target</button>}
    <label>Vacuum wavelengths (µm)<input value={waves} required onChange={e=>setWaves(e.target.value)}/></label>
    <label>Field wavelength<select value={field} onChange={e=>setField(Number(e.target.value))}>{list.map((w,i)=><option key={i} value={i}>{Number.isFinite(w)?w+' µm':'Invalid wavelength'}</option>)}</select></label>
    <div className="field-grid">{fields.map(([k,label,min,max])=><label key={k}>{label}<input type="number" required min={min} max={max} step={['resolution','mode_count','field_x_samples'].includes(k)?1:'any'} value={values[k]} onChange={e=>setValues({...values,[k]:e.target.value})}/></label>)}</div>
    <p>Ordered physical sections: {ordered.map(o=>o.name).join(' → ')||'Add unrotated boxes in Design.'}</p>
    <EmeAdmission check={check}/><button className="studio-action primary" disabled={!ready}>{study?'Apply settings':'Add study'}</button>
  </form>;
}
