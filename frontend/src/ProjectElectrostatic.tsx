import {useEffect, useMemo, useState} from 'react';
import {request} from './api';
import {useStudyAdmission} from './ProjectModalStudy';
import {useModeTarget} from './ProjectSlabModes';
import {isElectrostaticStudy, type ElectrostaticStudy, type Project} from './projectStore';

type Settings = ElectrostaticStudy['settings'];
type Controls = 'top_V'|'bottom_V'|'background_epsilon_r'|'ny'|'nz';
type Native = Settings & {geometry: Project['geometry']};

export function useElectrostaticAdmission(project:Project, study?:ElectrostaticStudy) {
  return useStudyAdmission<Native>(project,study);
}

export function ElectrostaticAdmission({check}:{check:ReturnType<typeof useElectrostaticAdmission>}) {
  if(check.error) return <p className="studio-error" role="alert">{check.error}</p>;
  const cfg=check.data;
  if(!cfg) return check.checking ? <p role="status">Checking electrode spacing, dielectric edges and mesh…</p> : null;
  const {y,z}=cfg.geometry.domain;
  return <div aria-label="Electrostatic geometry check">
    <p>{cfg.ny} × {cfg.nz} y–z cells · {(y/cfg.ny).toPrecision(4)} × {(z/cfg.nz).toPrecision(4)} µm per cell</p>
    <p className="studio-muted">Bottom electrode z = 0 · top electrode z = {z} µm · insulated sidewalls · uniform extrusion along x</p>
  </div>;
}

export function ProjectElectrostatic({project,study,onApply}:{project:Project;study?:ElectrostaticStudy;onApply:(s:ElectrostaticStudy)=>void}) {
  const initial=study?.settings;
  const [id]=useState(()=>study?.id??crypto.randomUUID());
  const [name,setName]=useState(study?.name??'Electrode capacitance');
  const [target,setTarget]=useState(initial?.device??'');
  const [retry,setRetry]=useState(0);
  const availability=useModeTarget(!!target,retry,'/api/electrostatics/target');
  const [values,setValues]=useState<Record<Controls,string>>({
    top_V:String(initial?.top_V??1),bottom_V:String(initial?.bottom_V??0),
    background_epsilon_r:String(initial?.background_epsilon_r??1),ny:String(initial?.ny??64),nz:String(initial?.nz??32)
  });
  const objects=project.geometry.objects;
  const [bySolid,setBySolid]=useState<Record<string,string>>(()=>Object.fromEntries(
    Object.entries(initial?.static_epsilon_by_id??{}).map(([key,value])=>[key,String(value)])));
  useEffect(()=>{
    if(study || project.geometry.name!=='Dielectric-loaded electrodes') return;
    let live=true;
    request<Project>('/api/electrostatics/example').then(example=>{
      const reference=example.studies.find(isElectrostaticStudy);
      if(!live||!reference) return;
      const base=reference.settings.static_epsilon_by_id;
      setBySolid(existing=>({...Object.fromEntries(objects.filter(o=>base[o.id]!==undefined).map(o=>[o.id,String(base[o.id])])),...existing}));
    }).catch(()=>{/* Each displayed material value remains editable when the starter is unavailable. */});
    return ()=>{live=false;};
  },[study,objects,project.geometry.name]);
  const draft=useMemo<ElectrostaticStudy|undefined>(()=>{
    if(!name.trim()||target!=='cpu'||Object.values(values).some(v=>!v.trim()||!Number.isFinite(Number(v)))) return;
    if(objects.some(o=>!bySolid[o.id]?.trim()||!Number.isFinite(Number(bySolid[o.id])))) return;
    return {id,name:name.trim(),settings:{
      schema_version:15,study_type:'electrostatic-capacitance',solver:'electrostatic-fvm',device:'cpu',
      top_V:Number(values.top_V),bottom_V:Number(values.bottom_V),
      ny:Number(values.ny),nz:Number(values.nz),background_epsilon_r:Number(values.background_epsilon_r),
      static_epsilon_by_id:Object.fromEntries(objects.map(o=>[o.id,Number(bySolid[o.id])]))
    }};
  },[id,name,target,values,objects,bySolid]);
  const admission=useElectrostaticAdmission(project,draft);
  const ready=!!draft&&!!admission.data&&availability?.available;
  const input=(key:Controls,label:string,min:number,max:number,step:number|'any')=><label>{label}<input type="number"
    value={values[key]} min={min} max={max} step={step} required onChange={e=>setValues(x=>({...x,[key]:e.target.value}))}/></label>;
  return <form className="studio-form" onSubmit={e=>{e.preventDefault();if(ready&&draft)onApply(draft);}}>
    <label>Study name<input value={name} maxLength={120} required onChange={e=>setName(e.target.value)}/></label>
    <label>Execution target<select required value={target} onChange={e=>setTarget(e.target.value)}>
      <option value="">Choose a local target…</option><option value="cpu">Electrostatic finite volume · CPU</option>
    </select></label>
    {target&&<p role="status">{availability?.available ? 'Available · '+(availability.device_name??'Local SciPy CPU') : availability?.reason??'Checking the local CPU solver…'}</p>}
    {availability&&!availability.available&&<button className="studio-action" type="button" onClick={()=>setRetry(v=>v+1)}>Retry electrostatic target</button>}
    <div className="field-grid">{input('bottom_V','Bottom electrode (V)',-1000,1000,'any')}{input('top_V','Top electrode (V)',-1000,1000,'any')}
      {input('ny','Cells across y',4,512,1)}{input('nz','Cells across z',4,512,1)}
    </div>
    <fieldset><legend>Static relative permittivity</legend>
      <p className="studio-muted">Enter the dielectric coefficient at zero frequency for each solid. Optical index values belong to the optical study.</p>
      <div className="field-grid">{input('background_epsilon_r','Background εr',0,10000,'any')}
        {objects.map(o=><label key={o.id}>{o.name} εr<input required type="number" min={0} max={10000} step="any"
          value={bySolid[o.id]??''} onChange={e=>setBySolid(v=>({...v,[o.id]:e.target.value}))}/></label>)}
      </div>
    </fieldset>
    <ElectrostaticAdmission check={admission}/>
    <button className="studio-action primary" disabled={!ready}>{study?'Apply settings':'Add study'}</button>
  </form>;
}
