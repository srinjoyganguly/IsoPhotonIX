import {VectorEmeEvidence} from './VectorEmeEvidence';
import {useMemo,useState} from 'react';
import {useStudyAdmission} from './ProjectModalStudy';
import {useModeTarget} from './ProjectSlabModes';
import type {Project,VectorEmeStudy} from './projectStore';

const numeric={resolution:24,mode_count:2,auxiliary_mode_count:0,guess_index:3.50,pml_um:0,background_index:1.4577374,background_k:0};
const labels:Record<keyof typeof numeric,string>={resolution:'Transverse cells per µm',mode_count:'Excitable modes per end',auxiliary_mode_count:'Additional unexcited matching modes',guess_index:'Effective index shift',
  pml_um:'Absorbing layer thickness (µm, zero for periodic edges)',background_index:'Background refractive index',background_k:'Background extinction coefficient'};

export function ProjectVectorEme({project,study,onApply}:{project:Project;study?:VectorEmeStudy;onApply:(s:VectorEmeStudy)=>void}){
  const s=study?.settings;
  const [sector,setSector]=useState<VectorEmeStudy['settings']['mirror_sector']>(s?.mirror_sector);
  const [id]=useState(()=>study?.id??crypto.randomUUID()),[name,setName]=useState(study?.name??'Full-vector mode expansion');
  const [target,setTarget]=useState<string>(s?.device??''),[waves,setWaves]=useState((s?.wavelength_um??[1.55]).join(', '));
  const [field,setField]=useState(s?.field_wavelength_index??0),[retry,setRetry]=useState(0);
  const [values,setValues]=useState(()=>Object.fromEntries(Object.keys(numeric).map(k=>[k,String(s?.[k as keyof typeof numeric]??(k==='pml_um'&&project.geometry.name.endsWith('lossy') ? .4 : numeric[k as keyof typeof numeric]))])) as Record<keyof typeof numeric,string>);
  const native=useModeTarget(!!target,retry,'/api/modes/vector-eme/target');
  const list=useMemo(()=>waves.trim()?waves.trim().split(/[\s,]+/).map(Number):[],[waves]);
  const ordered=useMemo(()=>[...project.geometry.objects].sort((a,b)=>(a.position.x-a.size.x/2)-(b.position.x-b.size.x/2)),[project.geometry.objects]);
  const draft=useMemo<VectorEmeStudy|undefined>(()=>{
    if(!target||!name.trim()||!list.length||!list.every(Number.isFinite)||!Object.values(values).every(v=>v.trim()!==''&&Number.isFinite(Number(v))))return;
    const options=Object.fromEntries(Object.entries(values).map(([k,v])=>[k,Number(v)])) as typeof numeric;
    return {id,name:name.trim(),settings:{schema_version:23,study_type:'vector-eme',solver:'vector-eme',device:'cpu',
      section_object_ids:ordered.map(o=>o.id),wavelength_um:list,field_wavelength_index:field,...(sector?{mirror_sector:sector}:{}),...options}};
  },[target,name,list,values,id,field,ordered,sector]);
  const check=useStudyAdmission<unknown>(project,draft);
  return <form className="study-form" onSubmit={e=>{e.preventDefault();if(draft&&check.data&&native?.available)onApply(draft);}}>
    <label>Study name<input value={name} onChange={e=>setName(e.target.value)} required/></label>
    <label>Execution target<select value={target} onChange={e=>setTarget(e.target.value)}><option value="">Choose a local target…</option><option value="cpu">Full-vector eigenmode expansion · CPU</option></select></label>
    {target&&<p role="status">{native?.available?'Available · '+native.device_name:native?.reason??'Checking local sparse eigensolver…'}</p>}
    {native&&!native.available&&<button type="button" onClick={()=>setRetry(v=>v+1)}>Retry CPU target</button>}
    <label>Transverse mirror sector<select value={sector??''} onChange={e=>setSector((e.target.value||undefined) as typeof sector)}>
      <option value="">All mode symmetries</option>
      <option value="even-even">Even y · even z</option><option value="even-odd">Even y · odd z</option>
      <option value="odd-even">Odd y · even z</option><option value="odd-odd">Odd y · odd z</option>
    </select></label>
    {sector&&<p>Both transverse mirrors pass through the core center. All retained electric and magnetic components are reconstructed on the full grid.</p>}
    <label>Vacuum wavelengths (µm)<input value={waves} onChange={e=>setWaves(e.target.value)} required/></label>
    <label>Field wavelength<select value={field} onChange={e=>setField(Number(e.target.value))}>{list.map((v,i)=><option key={i} value={i}>{String(v)} µm</option>)}</select></label>
    <div className="field-grid">{(Object.keys(numeric) as (keyof typeof numeric)[]).map(k=><label key={k}>{labels[k]}
      <input type="number" step={k==='resolution'||k==='mode_count'||k==='auxiliary_mode_count'?1:'any'} value={values[k]} onChange={e=>setValues({...values,[k]:e.target.value})} required/></label>)}</div>
    <VectorEmeEvidence/>
    <p>Mode matching uses all tangential electric and magnetic components at each shared section face. Edit the finite core width, height, position or material in Design.</p>
    {check.error?<p role="alert">{check.error}</p>:check.data?<p role="status">The solver accepts the finite sections and transverse boundaries.</p>:null}
    <button className="studio-action primary" disabled={!draft||!check.data||!native?.available}>{study?'Apply settings':'Add study'}</button>
  </form>;
}
