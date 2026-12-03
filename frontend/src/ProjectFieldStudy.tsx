import {useMemo,useState} from 'react';
import type {FieldSettings,FieldStudy,Project,StudyTarget} from './projectStore';
import {useStudyAdmission} from './ProjectModalStudy';

const controls=[
  ['wavelength_um','Wavelength (µm)',.5,3,'any'],['resolution','Resolution (cells/µm)',10,40,'1'],
  ['duration_fs','Duration (fs)',5,120,'any'],['pml_um','PML thickness (µm)',.5,1.5,'any'],
  ['cladding_index','Cladding index',1,2.5,'any']
] as const;
const axes=['x','y','z'] as const;
type Coordinates = Record<typeof axes[number],string>;
function strings(p:{x:number;y:number;z:number}):Coordinates{return {x:String(p.x),y:String(p.y),z:String(p.z)};}
function point(p:Coordinates){return {x:Number(p.x),y:Number(p.y),z:Number(p.z)};}
const finite=(s:string)=>s.trim().length>0 && Number.isFinite(Number(s));
export function hasCausalSolid(project:Project, model:'lorentz'|'uniaxial'='lorentz') {
  const assigned=new Set(project.geometry.objects.map(o=>o.material_id));
  return project.geometry.materials?.some(m=>m.model===model&&assigned.has(m.id))??false;
}
function PointInputs({legend,probe,p,onChange}:{legend:string;probe?:boolean;p:Coordinates;onChange:(v:Coordinates)=>void}) {
  return <fieldset><legend>{legend}</legend><div className="source-grid">{axes.map(k=><label key={k}>{k.toUpperCase()}
    <input name={probe?'probe-'+k:k} aria-label={probe?'Probe '+k.toUpperCase():k.toUpperCase()} type="number" step="any" required value={p[k]} onChange={e=>onChange({...p,[k]:e.target.value})}/></label>)}</div></fieldset>;
}
export function ProjectFieldStudy({project,study,targets,onTargetChange,onApply}:{project:Project;study?:FieldStudy;targets:StudyTarget[];onTargetChange:(route:string)=>void;onApply:(s:FieldStudy)=>void}) {
  const s=study?.settings,crystal=hasCausalSolid(project,'uniaxial'),causal=crystal||hasCausalSolid(project);
  const [id]=useState(()=>study?.id??crypto.randomUUID());
  const [name,setName]=useState(study?.name??'Finite layout fields');
  const [route,setRoute]=useState(s?s.solver+'/'+s.device:'');
  const [sampling,setSampling]=useState(s?s.interface_sampling??'cell-center':causal?'cell-center':'yee-average');
  const [recordProbe,setRecordProbe]=useState(causal||!!s?.field_probe_um);
  const [source,setSource]=useState(()=>strings(s?.source_um??(causal?{x:-.8,y:-.17,z:0}:{x:0,y:0,z:0})));
  const [probe,setProbe]=useState(()=>strings(s?.field_probe_um??{x:.75,y:.15,z:0}));
  const defaults={wavelength_um:1.55,resolution:causal?24:16,duration_fs:causal?45:35,pml_um:causal ? .5 : .75,cladding_index:1};
  const [values,setValues]=useState(()=>Object.fromEntries(controls.map(([k])=>[k,String(s?.[k]??defaults[k])])));
  const target=targets.find(t=>t.solver+'/'+t.device===route);
  const needsProbe=causal||recordProbe;
  const draft=useMemo<FieldStudy|undefined>(()=>{
    if(!target||!name.trim()||!controls.every(([k])=>finite(values[k]))||!axes.every(k=>finite(source[k])&&(!needsProbe||finite(probe[k]))))return;
    const settings=Object.fromEntries(controls.map(([k])=>[k,Number(values[k])])) as Pick<FieldSettings,typeof controls[number][0]>;
    return {id,name:name.trim(),settings:{...settings,schema_version:6,study_type:'layout-3d',solver:target.solver,device:target.device,
      source_um:point(source),...(needsProbe?{field_probe_um:point(probe)}:{}),...(sampling!=='cell-center'?{interface_sampling:sampling}:{})}};
  },[target,name,id,values,source,probe,needsProbe,sampling]);
  const check=useStudyAdmission<unknown>(project,needsProbe?draft:undefined);
  const canApply=!!target?.available&&!!draft&&(!needsProbe||!!check.data);
  return <form className="studio-form" onSubmit={e=>{e.preventDefault();if(canApply&&draft)onApply(draft);}}>
    <label>Study name<input name="name" value={name} onChange={e=>setName(e.target.value)} maxLength={120} required/></label>
    <label>Execution target<select required value={route} onChange={e=>{setRoute(e.target.value);onTargetChange(e.target.value);}}>
      <option value="">Choose a local target…</option>{targets.map(t=>{
        const compatible=(!causal&&!recordProbe)||t.solver==='meep'&&t.device==='cpu'||causal&&!crystal&&t.solver==='fdtdx';
        return <option value={t.solver+'/'+t.device} key={t.solver+'/'+t.device} disabled={t.checked!==false&&!t.available||!compatible}>
          {t.solver==='meep'?'Meep':'FDTDX'} · {t.device.toUpperCase()}{!compatible?' · unsupported for this study':t.checked!==false&&!t.available?' · unavailable':t.device_name?' · '+t.device_name:''}</option>;
      })}</select></label>
    <div className="field-grid">{controls.map(([k,title,lo,hi,step])=><label key={k}>{title}
      <input type="number" name={k} required min={lo} max={hi} step={step} value={values[k]} onChange={e=>setValues({...values,[k]:e.target.value})}/></label>)}</div>
    <label>Dielectric interface sampling<select name="sampling" value={sampling} onChange={e=>setSampling(e.target.value==='yee-half-open'?'yee-half-open':e.target.value==='yee-average'?'yee-average':'cell-center')}>
      <option value="cell-center">Cell centre</option>{causal&&!crystal&&<option value="yee-half-open">Match staggered cell faces across solvers</option>}<option value="yee-average" disabled={causal}>Yee-component average</option></select>
      <small>{crystal?'Native tensor media use the labelled cell-centre material grid.':sampling==='yee-half-open'?'Native electric update sites on each voxel face receive the same Lorentz material label in both solvers.':causal?'Native Lorentz polarizations use the cell-centred material assignment.':'Yee averaging improved mirror symmetry in a centred strip test. Check convergence for your layout.'}</small></label>
    <PointInputs legend="Ey dipole position (µm)" p={source} onChange={setSource}/>
    <label><span><input type="checkbox" checked={needsProbe} disabled={causal||target?.solver==='fdtdx'} onChange={e=>setRecordProbe(e.target.checked)}/> Record electric field at a point</span></label>
    {needsProbe&&<PointInputs legend="Electric-field probe position (µm)" probe p={probe} onChange={setProbe}/>}
    {check.error&&<p role="alert" className="studio-error">{check.error}</p>}
    {needsProbe&&check.data!==undefined&&<p role="status">The solver accepts the scene, source and physical probe.</p>}
    <button className="studio-action primary" disabled={!canApply}>{study?'Apply settings':'Add study'}</button>
  </form>;
}
