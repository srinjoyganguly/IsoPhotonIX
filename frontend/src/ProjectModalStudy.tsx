import { useEffect, useMemo, useState } from 'react';
import { request } from './api';
import type { ModalSettings, ModalStudy, Project, ProjectStudy, StudyTarget } from './projectStore';

const defaults = {cladding_index:1, wavelength_min_um:1.45, wavelength_max_um:1.65,
  frequency_points:5, resolution:16, pml_um:.75, max_after_sources_fs:600, decay_by:1e-7, spectrum_tolerance:1e-4};
type Parameter = keyof typeof defaults;
const fields: [Parameter,string,number,number,number|'any'][] = [
  ['wavelength_min_um','Minimum wavelength (µm)',.8,2.8,'any'], ['wavelength_max_um','Maximum wavelength (µm)',.8,2.8,'any'],
  ['frequency_points','Frequency samples',3,9,1], ['resolution','Resolution (cells/µm)',12,32,1],
  ['cladding_index','Cladding index',1,2.5,'any'], ['pml_um','PML thickness (µm)',.5,1.5,'any'],
  ['max_after_sources_fs','After-source time cap (fs)',150,1200,'any'], ['decay_by','Energy decay',1e-9,1e-4,'any'],
  ['spectrum_tolerance','Complex spectrum tolerance',1e-6,1e-2,'any'],
];
type Admission = {
  valid:boolean; config:{gap_um:number;gap_center_separation_um?:number}; layout:{port_1_x_um:number;port_2_x_um:number;aperture_y_um:number;aperture_z_um:number};
  estimate:{grid:number[];stage_count:number;planning_memory_mib:number}; warnings:string[];
};

export function useStudyAdmission<T>(project:Project, study:ProjectStudy | undefined, validationEndpoint?:string) {
  const input = useMemo(() => {
    if (!study) return null;
    const studies=project.studies.some(s=>s.id===study.id) ? project.studies.map(s=>s.id===study.id?study:s) : [...project.studies,study];
    return {studyId:study.id, project:{...project,schema_version:2,studies}};
  },[project,study]);
  const [response,setResponse] = useState<{input:typeof input;data?:T;error?:string}>();
  useEffect(()=>{
    if (!input) return;
    let live=true;
    const timer=setTimeout(async ()=>{
      try {
        const config=await request<unknown>('/api/projects/'+encodeURIComponent(input.studyId)+'/config',input.project);
        if (!live) return;
        const data=validationEndpoint ? await request<T>(validationEndpoint,config) : config as T;
        if (live) setResponse({input,data});
      } catch(e) {if(live)setResponse({input,error:(e as Error).message});}
    },180);
    return ()=>{live=false;clearTimeout(timer);};
  },[input,validationEndpoint]);
  return {checking:!!input && response?.input!==input, data: response?.input===input ? response.data : undefined,
    error:response?.input===input ? response.error : undefined};
}

export function useModalAdmission(project:Project,study:ModalStudy|undefined) {
  return useStudyAdmission<Admission>(project,study,'/api/ports3d/validate');
}

export function ModalAdmission({value}: {value:ReturnType<typeof useModalAdmission>}) {
  const {data,error,checking}=value;
  if (error) return <p className="studio-error" role="alert">{error}</p>;
  if (!data) return checking ? <p className="studio-muted" role="status">Checking the current geometry and port planes…</p> : null;
  const {layout,estimate}=data;
  return <div className="studio-modal-admission" aria-label="Two-port geometry check">
    <dl className="study-summary">{[
      ['Port 1',layout.port_1_x_um+' µm'],['Port 2',layout.port_2_x_um+' µm'],['Gap',data.config.gap_um+' µm'],
      ...(data.config.gap_center_separation_um!==undefined?[['Gap centre spacing',data.config.gap_center_separation_um+' µm']]:[]),
      ['Aperture (y × z)',layout.aperture_y_um+' × '+layout.aperture_z_um+' µm'],
    ].map(([label,v])=><div key={label}><dt>{label}</dt><dd>{v}</dd></div>)}</dl>
    <p className="studio-muted">Physical x reference planes · {estimate.grid.join(' × ')} cells · {estimate.stage_count} solves · {estimate.planning_memory_mib} MiB estimated memory.</p>
    <details><summary>Mode and numerical limits</summary>{data.warnings.map(w=><p key={w}>{w}</p>)}</details>
  </div>;
}

export function ProjectModalForm({project,study,targets,onTargetChange,onApply,bindings}:{
  project:Project;study?:ModalStudy;bindings?:{core_object_ids?:string[];substrate_object_id?:string|null};targets:StudyTarget[];onTargetChange:(route:string)=>void;onApply:(s:ModalStudy)=>void;
}) {
  const settings=study?.settings;
  const objects=project.geometry.objects;
  const [id]=useState(()=>study?.id??crypto.randomUUID());
  const [name,setName]=useState(study?.name??'Finite-height two-port scattering');
  const [route,setRoute]=useState(settings?settings.solver+'/'+settings.device:'');
  const [left,setLeft]=useState(settings?.core_object_ids[0]??bindings?.core_object_ids?.[0]??objects.find(o=>o.id==='core')?.id??'');
  const [middle,setMiddle]=useState(settings?.core_object_ids.length===3?settings.core_object_ids[1]:bindings?.core_object_ids?.length===3?bindings.core_object_ids[1]:'');
  const [right,setRight]=useState(settings ? (settings.core_object_ids.length>1?settings.core_object_ids[settings.core_object_ids.length-1]:'') : bindings?.core_object_ids&&bindings.core_object_ids.length>1?bindings.core_object_ids.at(-1)!:objects.find(o=>o.id==='core-right')?.id??'');
  const [sub,setSub]=useState(settings ? settings.substrate_object_id??'' : bindings?.substrate_object_id??objects.find(o=>o.id==='substrate')?.id??'');
  const [numbers,setNumbers]=useState<Record<Parameter,string>>(()=>Object.fromEntries(fields.map(([k])=>[k,String(settings?.[k]??defaults[k])])) as Record<Parameter,string>);
  const target=targets.find(t=>t.solver+'/'+t.device===route);
  const draft=useMemo<ModalStudy|undefined>(()=>{
    if (!left || (middle && !right) || !target || !name.trim() || fields.some(([k])=>numbers[k].trim()==='' || !Number.isFinite(Number(numbers[k])))) return;
    const values=Object.fromEntries(fields.map(([k])=>[k,Number(numbers[k])])) as Pick<ModalSettings,Parameter>;
    return {id,name:name.trim(),settings:{...values,schema_version:4,study_type:'waveguide-ports-3d',solver:target.solver,device:target.device,
      core_object_ids:[left,middle,right].filter(Boolean),substrate_object_id:sub||null}};
  },[id,name,left,middle,right,sub,target,numbers]);
  const admission=useModalAdmission(project,draft);
  function choices(value:string) {
    return <>
      {value && !objects.some(o=>o.id===value) && <option value={value}>Missing solid · {value}</option>}
      {objects.map(obj=><option key={obj.id} value={obj.id}>{obj.name} · {obj.id}</option>)}
    </>;
  }
  function numberField([key,label,min,max,step]:typeof fields[number]) {
    return <label key={key}>{label}<input type="number" required name={key} min={min} max={max} step={step}
      value={numbers[key]} onChange={e=>setNumbers(prev=>({...prev,[key]:e.target.value}))}/></label>;
  }
  return <form className="studio-form" onSubmit={e=>{e.preventDefault();if(draft && admission.data?.valid && target?.available)onApply(draft);}}>
    <label>Study name<input value={name} maxLength={120} required onChange={e=>setName(e.target.value)}/></label>
    <fieldset><legend>Scene solids</legend>
      <label>Left or straight core<select required value={left} onChange={e=>setLeft(e.target.value)}><option value="">Choose a core…</option>{choices(left)}</select></label>
      <label>Right core (optional)<select value={right} onChange={e=>setRight(e.target.value)}><option value="">None · straight guide</option>{choices(right)}</select></label>
      <label>Middle core (double gap)<select value={middle} onChange={e=>setMiddle(e.target.value)}><option value="">None</option>{choices(middle)}</select></label>
      <label>Substrate (optional)<select value={sub} onChange={e=>setSub(e.target.value)}><option value="">None</option>{choices(sub)}</select></label>
      <small>Bind every solid in the scene. Use two equal-cross-section rails for one centred gap. For a symmetric pair, bind the middle rail as well and select Meep CPU.</small>
    </fieldset>
    <label>Execution target<select required value={route} onChange={e=>{setRoute(e.target.value);onTargetChange(e.target.value);}}><option value="">Choose a local target…</option>
      {targets.map(t=><option key={t.solver+'/'+t.device} value={t.solver+'/'+t.device} disabled={t.checked!==false&&!t.available}>{t.solver==='meep'?'Meep':'FDTDX'} · {t.device==='gpu'?'NVIDIA GPU':'CPU'}{t.available ? t.device_name ? ' · '+t.device_name : '' : t.checked===false?'':' · unavailable'}</option>)}</select></label>
    <div className="field-grid">{fields.slice(0,6).map(numberField)}</div>
    <details><summary>Settling controls</summary><div className="field-grid">{fields.slice(6).map(numberField)}</div></details>
    <ModalAdmission value={admission}/>
    <button className="studio-action primary" disabled={!draft || !target?.available || !admission.data?.valid}>{study?'Apply settings':'Add study'}</button>
  </form>;
}
