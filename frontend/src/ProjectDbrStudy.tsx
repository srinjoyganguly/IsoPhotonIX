import {useEffect,useMemo,useState} from 'react';
import {request} from './api';
import {useStudyAdmission} from './ProjectModalStudy';
import type {DbrStudy,Project,RateSettings,StudyTarget} from './projectStore';

const fields = [
  ['sheet_gain_slope_m2_s','Effective sheet gain slope (m²/s)'],['transparency_m2','Transparency sheet density (m⁻²)'],
  ['carrier_lifetime_ns','Carrier lifetime (ns)'],['injection_efficiency','Injection efficiency'],['spontaneous_fraction','Spontaneous fraction into mode'],
  ['step_current_density_a_m2','Step current density (A/m²)'],['step_duration_ns','Current step duration (ns)'],['trace_points','Transient samples'],
] as const;

export function ProjectDbrStudy({project,study,targets,onTargetChange,onApply}:{project:Project;study?:DbrStudy;targets:StudyTarget[];onTargetChange:(route:string)=>void;onApply:(s:DbrStudy)=>void}) {
  const [id]=useState(()=>study?.id??crypto.randomUUID());
  const [name,setName]=useState(study?.name??'DBR cavity loss');
  const [core,setCore]=useState(study?.settings.core_object_id??(project.geometry.objects.find(o=>o.id==='cavity')?.id??''));
  const [route,setRoute]=useState(study?'meep/cpu':'');
  const [res,setRes]=useState(study?.settings.resolution??256);
  const [loss,setLoss]=useState(String(study?.settings.sigma_d_per_um??.04));
  const [active,setActive]=useState(!!study?.settings.active_model);
  const [values,setValues]=useState<Record<string,string>>({});
  const [currents,setCurrents]=useState('');
  const [error,setError]=useState('');
  useEffect(()=>{
    let live=true;
    const fill=(s:RateSettings)=>{
      setValues(Object.fromEntries(fields.map(([key])=>[key,String(s[key])])));
      setCurrents(s.current_density_a_m2.join(', '));
    };
    if(study?.settings.active_model)fill(study.settings.active_model);
    else request<Project>('/api/cavities/dbr/active-example').then(p=>{
      const native=(p.studies[0] as DbrStudy).settings.active_model;
      if(live&&native)fill(native);
    }).catch(e=>{if(live)setError(e.message);});
    return()=>{live=false;};
  },[study]);
  const draft=useMemo<DbrStudy|undefined>(()=>{
    if(!name.trim()||!core||!loss.trim()||route!=='meep/cpu'||!Number.isFinite(Number(loss)))return;
    const input=currents.split(',').map(v=>v.trim());
    if(active&&(fields.some(([k])=>!values[k]?.trim()||!Number.isFinite(Number(values[k])))||input.some(s=>!s||!Number.isFinite(Number(s)))))return;
    const model=active?{active_model:{...Object.fromEntries(fields.map(([k])=>[k,Number(values[k])])),current_density_a_m2:input.map(Number)} as RateSettings}:{};
    return {id,name:name.trim(),settings:{schema_version:10,study_type:'dbr-cavity-1d',core_object_id:core,
      sigma_d_per_um:Number(loss),resolution:res,solver:'meep',device:'cpu',...model}};
  },[id,name,core,loss,route,res,active,values,currents]);
  const admission=useStudyAdmission<unknown>(project,draft);
  const available=targets.some(t=>t.solver==='meep'&&t.device==='cpu'&&t.available);
  return <form className="studio-form" onSubmit={e=>{e.preventDefault();if(available&&draft&&admission.data)onApply(draft);}}>
    <label>Study name<input required value={name} onChange={e=>setName(e.target.value)} maxLength={120}/></label>
    <label>Cavity core<select required value={core} onChange={e=>setCore(e.target.value)}><option value="">Choose the central layer…</option>
      {project.geometry.objects.map(o=><option value={o.id} key={o.id}>{o.name}</option>)}</select></label>
    <label>Execution target<select required value={route} onChange={e=>{setRoute(e.target.value);onTargetChange(e.target.value);}}><option value="">Choose a local target…</option>
      <option value="meep/cpu" disabled={targets.some(t=>t.solver==='meep'&&t.checked!==false&&!t.available)}>Meep · CPU</option></select></label>
    <div className="field-grid"><label>Resolution (cells/µm)<select value={res} onChange={e=>setRes(Number(e.target.value) as 64|128|256)}>{[64,128,256].map(n=><option key={n}>{n}</option>)}</select></label>
      <label>Core D conductivity (c/µm)<input type="number" step="any" min={0} max={.1} required value={loss} onChange={e=>setLoss(e.target.value)}/></label></div>
    <label><input type="checkbox" checked={active} onChange={e=>setActive(e.target.checked)}/> Model single-mode carrier and photon dynamics</label>
    {active&&<fieldset><legend>Effective sheet laser parameters</legend>
      <p className="studio-muted">The example gain, injection and recombination values are synthetic. Meep supplies longitudinal cavity loss and output coupling.</p>
      <div className="field-grid">{fields.map(([k,l])=><label key={k}>{l}<input type="number" step="any" required value={values[k]??''} onChange={e=>setValues({...values,[k]:e.target.value})}/></label>)}</div>
      <label>Current density sweep (A/m², comma-separated)<input value={currents} onChange={e=>setCurrents(e.target.value)} required/></label>
    </fieldset>}
    {(admission.error||error)&&<p role="alert" className="studio-error">{admission.error||error}</p>}
    {admission.data!==undefined&&<p role="status">The scene matches the longitudinal DBR stack.</p>}
    <button className="studio-action primary" disabled={!draft||!available||!admission.data}>{study?'Apply settings':'Add study'}</button>
  </form>;
}
