import {useEffect,useMemo,useState} from 'react';
import {request} from './api';
import {useStudyAdmission} from './ProjectModalStudy';
import type {Project,SlabModeStudy} from './projectStore';

type Native=SlabModeStudy['settings']&{geometry:Project['geometry']};
export function useModeAdmission(project:Project,study?:SlabModeStudy){return useStudyAdmission<Native>(project,study);}
export function useModeTarget(selected:boolean,retry=0,endpoint='/api/modes/slab/target'){
  const [target,setTarget]=useState<{key:string;available:boolean;reason?:string;device_name?:string}>();
  const key=endpoint+'|'+retry;
  useEffect(()=>{if(!selected)return;let live=true;
    request<{available:boolean;reason?:string;device_name?:string}>(endpoint+(retry?(endpoint.includes('?')?'&':'?')+'refresh=true':''))
      .then(reply=>{if(live)setTarget({...reply,key});}).catch(e=>{if(live)setTarget({available:false,reason:e.message,key});});
    return()=>{live=false;};
  },[selected,retry,endpoint,key]);
  return selected&&target?.key===key?target:undefined;
}
export function ModeAdmission({check}:{check:ReturnType<typeof useModeAdmission>}){
  if(check.error)return <p role="alert" className="studio-error">{check.error}</p>;
  const cfg=check.data,core=cfg?.geometry.objects.find(o=>o.id===cfg.core_object_id);
  if(!cfg||!core)return check.checking?<p role="status">Checking slab geometry…</p>:null;
  return <p aria-label="Slab geometry check">Core thickness {core.size.y} µm · transverse domain {cfg.geometry.domain.y} µm · propagation along +x · invariant along z</p>;
}
export function ProjectSlabModes({project,study,onApply}:{project:Project;study?:SlabModeStudy;onApply:(s:SlabModeStudy)=>void}){
  const s=study?.settings;
  const [id]=useState(()=>study?.id??crypto.randomUUID()),[name,setName]=useState(study?.name??'Guided slab modes');
  const [core,setCore]=useState(s?.core_object_id??project.geometry.objects[0]?.id??'');
  const [pol,setPol]=useState<'TE'|'TM'>(s?.polarization??'TE'),[target,setTarget]=useState(s?.device??'');
  const [cladding,setCladding]=useState(String(s?.cladding_index??1.44)),[orders,setOrders]=useState(String(s?.mode_count??3));
  const [resolution,setResolution]=useState(String(s?.resolution??64)),[waves,setWaves]=useState((s?.wavelength_um??[1.05,1.2,1.35,1.4,1.55]).join(', '));
  const [retry,setRetry]=useState(0),available=useModeTarget(!!target,retry);
  const draft=useMemo<SlabModeStudy|undefined>(()=>{
    const wl=waves.trim().split(/[\s,]+/).map(Number);
    if(!name.trim()||!core||!target||!cladding||!resolution||!orders||!waves.trim()||!wl.every(Number.isFinite))return;
    return {id,name:name.trim(),settings:{schema_version:11,study_type:'slab-modes',solver:'mpb',device:'cpu',core_object_id:core,
      cladding_index:Number(cladding),mode_count:Number(orders),resolution:Number(resolution),polarization:pol,wavelength_um:wl}};
  },[name,core,target,cladding,resolution,orders,pol,waves,id]);
  const check=useModeAdmission(project,draft),ready=!!draft&&!!check.data&&!!available?.available;
  return <form className="studio-form" onSubmit={e=>{e.preventDefault();if(ready&&draft)onApply(draft);}}>
    <label>Study name<input required maxLength={120} value={name} onChange={e=>setName(e.target.value)}/></label>
    <label>Slab core<select required value={core} onChange={e=>setCore(e.target.value)}><option value="">Select a solid…</option>{project.geometry.objects.map(o=><option key={o.id} value={o.id}>{o.name}</option>)}</select></label>
    <label>Modal polarization<select value={pol} onChange={e=>setPol(e.target.value as typeof pol)}><option value="TE">TE · electric field Ez</option><option value="TM">TM · magnetic field Hz</option></select></label>
    <label>Execution target<select value={target} required onChange={e=>setTarget(e.target.value)}><option value="">Choose a local target…</option><option value="cpu">MPB · CPU</option></select></label>
    {target&&<p role="status">{available?.available?'Available · '+available.device_name:available?.reason||'Checking MPB on the selected CPU…'}</p>}
    {available&&!available.available&&<button type="button" onClick={()=>setRetry(n=>n+1)}>Retry MPB target</button>}
    <div className="field-grid"><label>Cladding index<input type="number" min="1" max="6" step="any" value={cladding} required onChange={e=>setCladding(e.target.value)}/></label>
      <label>Number of modal orders<input type="number" min="1" max="5" value={orders} required onChange={e=>setOrders(e.target.value)}/></label>
      <label>Resolution (cells/µm)<input required type="number" min="16" max="192" value={resolution} onChange={e=>setResolution(e.target.value)}/></label></div>
    <label>Vacuum wavelengths (µm)<input value={waves} onChange={e=>setWaves(e.target.value)} required aria-describedby="slab-wavelength-list"/></label>
    <small id="slab-wavelength-list">Enter increasing wavelengths separated by commas.</small>
    <ModeAdmission check={check}/><button className="studio-action primary" disabled={!ready}>{study?'Apply settings':'Add study'}</button>
  </form>;
}
