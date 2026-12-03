import {useMemo,useState} from 'react';
import type {FilmSettings,FilmStudy,Project,StudyTarget} from './projectStore';
import type {GeometryDocument} from './geometryModel';
import {useStudyAdmission} from './ProjectModalStudy';

const fields = [
  ['wavelength_min_um','Minimum wavelength (µm)',1.42,.5,3,'any'],['wavelength_max_um','Maximum wavelength (µm)',1.68,.5,3,'any'],
  ['frequency_points','Frequency samples',9,3,33,1],['resolution','Resolution (cells/µm)',192,16,320,1],
  ['after_source_fs','After-source time (fs)',480,80,1500,'any'],['pml_um','PML thickness (µm)',1,.5,1.25,'any'],
] as const;
type Native = FilmSettings & {geometry:GeometryDocument};
export function useFilmAdmission(project:Project,study:FilmStudy|undefined){return useStudyAdmission<Native>(project,study);}
export function FilmAdmission({admission}:{admission:ReturnType<typeof useFilmAdmission>}) {
  if(admission.error)return <p role="alert" className="studio-error">{admission.error}</p>;
  if(!admission.data)return admission.checking?<p role="status">Checking the film geometry and material…</p>:null;
  const cfg=admission.data;
  const film=cfg.geometry.objects.find(s=>s.id===cfg.film_object_id)!;
  const material=cfg.geometry.materials?.find(m=>m.id===film.material_id);
  const half=film.size.z/2;
  return <div className="studio-modal-admission" aria-label="Planar film geometry check">
    <dl className="study-summary">{[['Film thickness',film.size.z+' µm'],['Front face z',-half+' µm'],['Back face z',half+' µm'],
      ['Material',material?.name??''],['Propagation','+z; Ex at normal incidence']].map(([k,v])=><div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
    <p className="studio-muted">Vacuum on both sides. The solver extends the film uniformly across x and y. Reference and device pulses use the same grid.</p>
  </div>;
}
export function FilmForm({project,study,targets,onApply}:{project:Project;study?:FilmStudy;targets:StudyTarget[];onApply:(s:FilmStudy)=>void}) {
  const [id]=useState(()=>study?.id??crypto.randomUUID());
  const [name,setName]=useState(study?.name??'Causal film at normal incidence');
  const [solid,setSolid]=useState(study?.settings.film_object_id??project.geometry.objects.find(s=>s.id==='film')?.id??'');
  const [route,setRoute]=useState(study?'meep/cpu':'');
  const [values,setValues]=useState(()=>Object.fromEntries(fields.map(([k,,value])=>[k,String(study?.settings[k]??value)])));
  const available=targets.find(t=>t.solver==='meep'&&t.device==='cpu')?.available??false;
  const draft=useMemo<FilmStudy|undefined>(()=>{
    if(!name.trim()||!solid||route!=='meep/cpu'||fields.some(([k])=>!values[k].trim()||!Number.isFinite(Number(values[k]))))return;
    const settings=Object.fromEntries(fields.map(([k])=>[k,Number(values[k])])) as Pick<FilmSettings,typeof fields[number][0]>;
    return {id,name:name.trim(),settings:{...settings,schema_version:8,study_type:'causal-film-1d',film_object_id:solid,solver:'meep',device:'cpu'}};
  },[id,name,solid,route,values]);
  const admission=useFilmAdmission(project,draft);
  return <form className="studio-form" onSubmit={e=>{e.preventDefault();if(available&&admission.data&&draft)onApply(draft);}}>
    <label>Study name<input maxLength={120} value={name} onChange={e=>setName(e.target.value)} required/></label>
    <label>Film solid<select value={solid} onChange={e=>setSolid(e.target.value)} required><option value="">Choose the slab…</option>
      {solid&&!project.geometry.objects.some(s=>s.id===solid)&&<option value={solid}>Missing · {solid}</option>}
      {project.geometry.objects.map(s=><option key={s.id} value={s.id}>{s.name} · {s.id}</option>)}</select></label>
    <label>Execution target<select value={route} onChange={e=>setRoute(e.target.value)} required><option value="">Choose a local target…</option>
      <option value="meep/cpu" disabled={!available}>Meep · CPU{available?'':' · unavailable'}</option></select></label>
    <div className="field-grid">{fields.map(([k,label,,lo,hi,step])=><label key={k}>{label}<input required type="number" min={lo} max={hi} step={step}
      value={values[k]} onChange={e=>setValues({...values,[k]:e.target.value})}/></label>)}</div>
    <FilmAdmission admission={admission}/><button className="studio-action primary" disabled={!draft||!available||!admission.data}>{study?'Apply settings':'Add study'}</button>
  </form>;
}
