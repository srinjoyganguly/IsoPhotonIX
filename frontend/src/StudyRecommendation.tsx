import {useEffect,useState} from 'react';
import {request} from './api';
import type {Project} from './projectStore';
import './studyRecommendation.css';

export type NewStudyKind='field'|'modal'|'film'|'periodic'|'dbr'|'modes'|'eme'|'vector-eme'|'vector-cell'|'beamz'|'wave'|'electrostatic'|'vector';
type Bindings={distances_um?:number[];waist_um?:number;core_object_ids?:string[];substrate_object_id?:string|null;input_core_object_id?:string;output_core_object_id?:string};
export type StudyChoice={studyId?:string;form?:NewStudyKind;studyType:string;bindings?:Bindings};
type Route={title:string;study_type:string;form:NewStudyKind|'guide';study_name:string|null;study_id:string|null;
  limits:string;reason:string|null;facts:string[];bindings?:Bindings;target:{solver:string;device:string}|null;
  status:'saved-admitted'|'saved-needs-edit'|'configure'|'select-bindings'|'preview-rejected'};
type Response={quantity:string;routes:Route[];solid_count:number};
const quantities=[['fields','Electric fields in a finite 3D device'],['guided-transfer','Guided transmission and reflection'],
  ['guided-modes','Guided modes and cutoff'],['diffraction','Periodic diffraction orders'],
  ['free-space','Free-space beam propagation'],['capacitance','Static electrode capacitance']];

export function StudyRecommendation({project,onChoose,onDesign}:{project:Project;onChoose:(v:StudyChoice)=>void;onDesign:()=>void}){
  const [quantity,setQuantity]=useState(''),[retry,setRetry]=useState(0);
  const [response,setResponse]=useState<{project:Project;quantity:string;data?:Response;error?:string}>();
  useEffect(()=>{
    if(!quantity)return;
    let live=true;
    request<Response>('/api/projects/recommend?quantity='+encodeURIComponent(quantity),project)
      .then(data=>{if(live)setResponse({project,quantity,data});})
      .catch(e=>{if(live)setResponse({project,quantity,error:e.message});});
    return ()=>{live=false;};
  },[project,quantity,retry]);
  const current=response?.project===project&&response.quantity===quantity?response:undefined;
  function route(r:Route){
    const admitted=r.status==='saved-admitted',preview=r.status==='configure';
    return <section key={r.study_id??r.study_type} className="measurement-route" aria-label={r.study_name??r.title}>
      <h3>{r.study_name??r.title}</h3>
      <p className="route-status">{admitted?'Saved study · inputs admitted':preview?'Example controls fit this scene':r.status==='select-bindings'?'Choose physical port bindings':r.study_id?'Saved study needs changes':'Example controls failed the geometry check'}</p>
      {r.study_name&&<p>{r.title}</p>}<p>{r.limits}</p>
      {r.reason&&<p className="route-reason">{r.reason}</p>}
      {r.facts.map(f=><p key={f}>{f}</p>)}
      {r.target&&<p>Saved target · {r.target.solver} / {r.target.device.toUpperCase()}</p>}
      {(r.study_id||preview||r.status==='select-bindings')&&<button className="studio-action" onClick={()=>onChoose({studyId:r.study_id??undefined,form:r.form==='guide'?undefined:r.form,studyType:r.study_type,bindings:r.bindings})}>
        {r.study_id?'Open saved study':'Configure study'}</button>}
    </section>;
  }
  const good=current?.data?.routes.filter(r=>r.status!=='preview-rejected')??[],rest=current?.data?.routes.filter(r=>r.status==='preview-rejected')??[];
  return <article className="studio-card measurement-guide"><h2>Find a study</h2>
    <label>What do you want to measure?<select value={quantity} onChange={e=>setQuantity(e.target.value)}><option value="">Choose a physical quantity…</option>
      {quantities.map(([v,l])=><option key={v} value={v}>{l}</option>)}</select></label>
    {quantity&&!current&&<p role="status">Checking the current scene…</p>}
    {current?.error&&<p className="studio-error" role="alert">{current.error} <button onClick={()=>setRetry(n=>n+1)}>Retry</button></p>}
    {current?.data&&<><p className="studio-muted">{current.data.solid_count} {current.data.solid_count===1?'solid':'solids'} in the current scene. New study previews use example controls. Choose physical settings and an execution target in the study form.</p>
      {good.map(route)}
      {rest.length>0&&(good.length?<details><summary>Other models checked ({rest.length})</summary>{rest.map(route)}</details>:<><p role="status">No checked model accepted this scene with the example controls.</p>{rest.map(route)}</>)}
    </>}
    <button className="studio-action" onClick={onDesign}>Return to design</button>
  </article>;
}
