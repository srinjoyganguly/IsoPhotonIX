import {useMemo,useState} from 'react';
import type {FilmHeatSettings,FilmSettings,FilmStudy,Project,StudyTarget} from './projectStore';
import type {GeometryDocument} from './geometryModel';
import {useStudyAdmission} from './ProjectModalStudy';

const fields = [
  ['wavelength_min_um','Minimum wavelength (µm)',1.42,.5,3,'any'],['wavelength_max_um','Maximum wavelength (µm)',1.68,.5,3,'any'],
  ['frequency_points','Frequency samples',9,3,33,1],['resolution','Resolution (cells/µm)',192,16,320,1],
  ['after_source_fs','After-source time (fs)',480,80,1500,'any'],['pml_um','PML thickness (µm)',1,.5,1.25,'any'],
] as const;
const heatFields = [
  ['irradiance_w_m2','Incident irradiance (W/m²)',2e8],['conductivity_w_m_k','Thermal conductivity (W/m/K)',1.4],
  ['front_temperature_k','Front face temperature (K)',300],['rear_temperature_k','Rear face temperature (K)',300],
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
      ['Material',material?.name??''],['Interface sampling',cfg.interface_sampling==='tangential-cell-average'?'Tangential cell average':'Native Meep block'],['Propagation','+z; Ex at normal incidence']].map(([k,v])=><div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
    <p className="studio-muted">Vacuum on both sides. The solver extends the film uniformly across x and y. Reference and device pulses use the same grid.</p>
  </div>;
}
export function FilmForm({project,study,targets,onTargetChange,onApply}:{project:Project;study?:FilmStudy;targets:StudyTarget[];onTargetChange:(route:string)=>void;onApply:(s:FilmStudy)=>void}) {
  const [id]=useState(()=>study?.id??crypto.randomUUID());
  const [name,setName]=useState(study?.name??'Causal film at normal incidence');
  const [solid,setSolid]=useState(study?.settings.film_object_id??project.geometry.objects.find(s=>s.id==='film')?.id??'');
  const [route,setRoute]=useState(study?'meep/cpu':'');
  const [values,setValues]=useState(()=>Object.fromEntries(fields.map(([k,,value])=>[k,String(study?.settings[k]??value)])));
  const [sampling,setSampling]=useState<NonNullable<FilmSettings['interface_sampling']>>(study?.settings.interface_sampling??'native-block');
  const [heating,setHeating]=useState(!!study?.settings.heat_flow);
  const [wavelengthIndex,setWavelengthIndex]=useState(study?.settings.heat_flow?.wavelength_index??4);
  const [thermal,setThermal]=useState(()=>Object.fromEntries(heatFields.map(([key,,fallback])=>[key,String(study?.settings.heat_flow?.[key]??fallback)])));
  const count=Number(values.frequency_points);
  const wavelengths=Number.isInteger(count)&&count>=3&&count<=33?Array.from({length:count},(_,i)=>{
    const min=Number(values.wavelength_min_um),max=Number(values.wavelength_max_um);
    return 1/(1/min+(1/max-1/min)*i/(count-1));}):[];
  const available=targets.find(t=>t.solver==='meep'&&t.device==='cpu')?.available??false;
  const draft=useMemo<FilmStudy|undefined>(()=>{
    if(!name.trim()||!solid||route!=='meep/cpu'||fields.some(([k])=>!values[k].trim()||!Number.isFinite(Number(values[k]))))return;
    const settings=Object.fromEntries(fields.map(([k])=>[k,Number(values[k])])) as Pick<FilmSettings,typeof fields[number][0]>;
    if(heating&&(wavelengthIndex<0||wavelengthIndex>=count||heatFields.some(([key])=>!thermal[key].trim()||!Number.isFinite(Number(thermal[key])))))return;
    const heat=heating?{heat_flow:{...Object.fromEntries(heatFields.map(([key])=>[key,Number(thermal[key])])),wavelength_index:wavelengthIndex} as FilmHeatSettings}:{};
    return {id,name:name.trim(),settings:{...settings,...heat,...(sampling==='native-block'?{}:{interface_sampling:sampling}),schema_version:8,study_type:'causal-film-1d',film_object_id:solid,solver:'meep',device:'cpu'}};
  },[id,name,solid,route,values,heating,wavelengthIndex,count,thermal,sampling]);
  const admission=useFilmAdmission(project,draft);
  return <form className="studio-form" onSubmit={e=>{e.preventDefault();if(available&&admission.data&&draft)onApply(draft);}}>
    <label>Study name<input maxLength={120} value={name} onChange={e=>setName(e.target.value)} required/></label>
    <label>Film solid<select value={solid} onChange={e=>setSolid(e.target.value)} required><option value="">Choose the slab…</option>
      {solid&&!project.geometry.objects.some(s=>s.id===solid)&&<option value={solid}>Missing · {solid}</option>}
      {project.geometry.objects.map(s=><option key={s.id} value={s.id}>{s.name} · {s.id}</option>)}</select></label>
    <label>Execution target<select value={route} onChange={e=>{setRoute(e.target.value);onTargetChange(e.target.value);}} required><option value="">Choose a local target…</option>
      <option value="meep/cpu" disabled={targets.some(t=>t.solver==='meep'&&t.checked!==false&&!t.available)}>Meep · CPU{route&&targets.some(t=>t.checked&&!t.available)?' · unavailable':''}</option></select></label>
    <div className="field-grid">{fields.map(([k,label,,lo,hi,step])=><label key={k}>{label}<input required type="number" min={lo} max={hi} step={step}
      value={values[k]} onChange={e=>setValues({...values,[k]:e.target.value})}/></label>)}</div>
    <label>Film interface sampling<select value={sampling} onChange={e=>setSampling(e.target.value as NonNullable<FilmSettings['interface_sampling']>)}>
      <option value="native-block">Native Meep block</option><option value="tangential-cell-average">Average tangential susceptibility over cells</option></select></label>
    <label><input type="checkbox" checked={heating} onChange={e=>setHeating(e.target.checked)}/> Calculate steady film temperature</label>
    {heating&&<fieldset><legend>Heating from absorbed light</legend>
      <label>Illumination wavelength<select value={wavelengthIndex} onChange={e=>setWavelengthIndex(Number(e.target.value))} required>
        {!wavelengths[wavelengthIndex]&&<option value="">Choose a wavelength…</option>}
        {wavelengths.map((w,i)=><option key={i} value={i}>{Number.isFinite(w)?Number(w.toPrecision(7)):'—'} µm</option>)}</select></label>
      <div className="field-grid">{heatFields.map(([key,label])=><label key={key}>{label}<input required type="number" step="any"
        value={thermal[key]} onChange={e=>setThermal({...thermal,[key]:e.target.value})}/></label>)}</div>
    </fieldset>}
    <FilmAdmission admission={admission}/><button className="studio-action primary" disabled={!draft||!available||!admission.data}>{study?'Apply settings':'Add study'}</button>
  </form>;
}
