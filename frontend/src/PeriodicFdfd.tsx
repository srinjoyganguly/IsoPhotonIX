import {useEffect,useMemo,useRef,useState} from 'react';
import {request} from './api';
import {isFdfdStudy,type FdfdStudy,type PeriodicStudy,type Project} from './projectStore';
import {useStudyAdmission} from './ProjectModalStudy';
import {useModeTarget} from './ProjectSlabModes';
import {LayerTable,type SpectralLayer} from './ProjectDiffraction';

export const FDFD_TARGET='/api/periodic/fdfd/target';
type Config={period_um:number;cells_per_period:number;incidence_deg:number;layers:SpectralLayer[]};
export function useFdfdAdmission(project:Project,study?:FdfdStudy){return useStudyAdmission<Config>(project,study);}
export function FdfdAdmission({check}:{check:ReturnType<typeof useFdfdAdmission>}){
  if(check.error)return <p className="studio-error" role="alert">{check.error}</p>;
  if(!check.data)return check.checking?<p role="status">Checking the periodic cell for a finite-difference solve…</p>:null;
  const c=check.data;
  return <div aria-label="Finite-difference geometry check"><p>Period {c.period_um} µm · {c.cells_per_period} lateral cells · TE incidence {c.incidence_deg}°</p>
    <LayerTable layers={c.layers}/></div>;
}

export function AddFdfdStudy({project,source,onCreated}:{project:Project;source:PeriodicStudy;onCreated:(p:Project,s:FdfdStudy)=>void}){
  const [target,setTarget]=useState(''),[cells,setCells]=useState('64'),[busy,setBusy]=useState(false),[error,setError]=useState('');
  const t=useModeTarget(!!target,0,FDFD_TARGET),latest=useRef<Project|null>(project);
  useEffect(()=>{latest.current=project;return()=>{latest.current=null;};},[project]);
  const n=Number(cells);
  async function create(){
    if(!t?.available||!Number.isInteger(n)||n<32||n>192||!target)return;
    setBusy(true);setError('');
    try{
      const reply=await request<Project>('/api/periodic/fdfd/project',{project,study_id:source.id,cells_per_period:n,target});
      if(latest.current!==project)return;
      const study=reply.studies.find((s):s is FdfdStudy=>isFdfdStudy(s)&&!project.studies.some(old=>old.id===s.id));
      if(!study||reply.id!==project.id)throw Error('The response omitted the new finite-difference study.');
      onCreated(reply,study);
    }catch(e){if(latest.current===project)setError((e as Error).message);}
    finally{if(latest.current)setBusy(false);}
  }
  return <details className="studio-queue"><summary>Compare with finite differences</summary>
    <p>Reuse this TE cell, incidence and wavelengths for an independent grid-based frequency-domain solve. Both studies share the editable geometry.</p>
    <label>Comparison grid · cells per period<input type="number" min="32" max="192" step="1" value={cells} onChange={e=>{setCells(e.target.value);setError('');}}/></label>
    <label>Finite-difference execution target<select value={target} onChange={e=>{setTarget(e.target.value);setError('');}}>
      <option value="">Choose a local target…</option><option value="fdfd/cpu">Finite-difference frequency domain · CPU</option></select></label>
    {target&&<p role="status">{t?.available?'Selected CPU target available':t?.reason||'Checking the selected CPU target…'}</p>}
    <button className="studio-action" disabled={busy||!t?.available||!Number.isInteger(n)||n<32||n>192||project.studies.length>=64} onClick={()=>void create()}>Add finite-difference study</button>
    {error&&<p className="studio-error" role="alert">{error}</p>}</details>;
}

export function FdfdEdit({project,study,onApply}:{project:Project;study:FdfdStudy;onApply:(s:FdfdStudy)=>void}){
  const original=study.settings;
  const [name,setName]=useState(study.name),[cells,setCells]=useState(String(original.cells_per_period)),[waves,setWaves]=useState(original.wavelength_um.join(', '));
  const [indices,setIndices]=useState({top_index:String(original.top_index),bottom_index:String(original.bottom_index),background_index:String(original.background_index)});
  const [angle,setAngle]=useState(String(original.incidence_deg)),[field,setField]=useState(String(original.field_wavelength_index)),[target,setTarget]=useState('fdfd/cpu');
  const t=useModeTarget(!!target,0,FDFD_TARGET);
  const wave=useMemo(()=>waves.split(/[\s,]+/).filter(Boolean).map(Number),[waves]);
  const draft=useMemo<FdfdStudy|undefined>(()=>{
    if(!name.trim()||!target||!cells.trim()||!angle.trim()||!wave.length||wave.length>9||!Number.isInteger(+cells)||+cells<32||+cells>192||
       !Number.isFinite(+angle)||wave.some(v=>!Number.isFinite(v))||Object.values(indices).some(s=>!s.trim()||!Number.isFinite(+s)))return;
    return {...study,name:name.trim(),settings:{...original,top_index:+indices.top_index,bottom_index:+indices.bottom_index,background_index:+indices.background_index,
      incidence_deg:+angle,wavelength_um:wave,field_wavelength_index:+field,cells_per_period:+cells}};
  },[name,study,original,cells,angle,indices,wave,field,target]);
  const check=useFdfdAdmission(project,draft);
  return <form className="studio-form" onSubmit={e=>{e.preventDefault();if(draft&&check.data&&t?.available)onApply(draft);}}>
    <label>Study name<input value={name} required maxLength={120} onChange={e=>setName(e.target.value)}/></label>
    <label>Execution target<select required value={target} onChange={e=>setTarget(e.target.value)}><option value="">Choose a local target…</option><option value="fdfd/cpu">Finite-difference frequency domain · CPU</option></select></label>
    {target&&<p role="status">{t?.available?'Selected CPU target available':t?.reason||'Checking the selected CPU target…'}</p>}
    <div className="field-grid">{([['top_index','Incident medium index'],['bottom_index','Exit medium index'],['background_index','Groove medium index']] as const).map(([k,label])=><label key={k}>{label}<input type="number" min="1" max="8" required step="any" value={indices[k]} onChange={e=>setIndices({...indices,[k]:e.target.value})}/></label>)}
      <label>Incidence angle (degrees)<input type="number" min="-45" max="45" required step="any" value={angle} onChange={e=>setAngle(e.target.value)}/></label></div>
    <label>Lateral cells per period<input type="number" min="32" max="192" required step="1" value={cells} onChange={e=>setCells(e.target.value)}/></label>
    <label>Vacuum wavelengths (µm)<input value={waves} required onChange={e=>setWaves(e.target.value)}/></label>
    <label>Saved field wavelength<select value={field} onChange={e=>setField(e.target.value)}>{wave.map((v,i)=>Number.isFinite(v)&&<option value={i} key={i}>{v} µm</option>)}</select></label>
    <FdfdAdmission check={check}/><button className="studio-action primary" disabled={!draft||!check.data||!t?.available}>Apply settings</button>
  </form>;
}
