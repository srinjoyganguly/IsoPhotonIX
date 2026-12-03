import {useEffect,useRef,useState} from 'react';
import type {Project} from './projectStore';
import {request} from './api';

type Result={current_material_matches_original:boolean;material_present:boolean;original_material_sha256:string;
  exploratory_override:boolean;fit:{qualified:boolean;table_sha256:string;method:string;samples:{held_out:boolean}[];held_out_errors:{max_abs_n:number;max_abs_k:number;max_relative_k:number|null}}};

export function MaterialFitOrigin({project}:{project:Project}){
  const [result,setResult]=useState<Result>(),[busy,setBusy]=useState(false),[error,setError]=useState('');
  const seq=useRef(0);
  useEffect(()=>{seq.current++;setResult(undefined);setBusy(false);setError('');return()=>{seq.current++;};},[project]);
  const [selected,setSelected]=useState('');
  const origins=[...(project.material_fit?[project.material_fit]:[]),...(project.material_library??[])];
  const origin=origins.find(v=>v.material_id===selected)??origins[0];
  if(!origin)return null;
  async function inspect(){
    const rev=++seq.current;setBusy(true);setError('');
    try{const info=await request<Result>('/api/materials/fit/original?material_id='+encodeURIComponent(origin.material_id),project);if(seq.current===rev)setResult(info);}
    catch(e){if(seq.current===rev)setError((e as Error).message);}
    finally{if(seq.current===rev)setBusy(false);}
  }
  async function download(){
    if(!origin)return;const rev=++seq.current;setBusy(true);setError('');
    try{const response=await fetch('/api/materials/fit/export',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(origin.inputs)});
      if(!response.ok)throw Error('Could not export the original fit.');const data=await response.blob();if(rev!==seq.current)return;
      const url=URL.createObjectURL(data),link=document.createElement('a');link.href=url;link.download='original-material-fit.zip';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
    catch(e){if(seq.current===rev)setError((e as Error).message);}
    finally{if(seq.current===rev)setBusy(false);}
  }
  return <details className="studio-card"><summary>Original measured material</summary>
    {origins.length>1&&<label>Recorded material<select value={origin.material_id} onChange={e=>{seq.current++;setBusy(false);setError('');setResult(undefined);setSelected(e.target.value);}}>
      {origins.map(r=><option key={r.material_id} value={r.material_id}>{r.inputs.table.name} · {r.inputs.method??'fixed-dictionary'} · {r.material_id}</option>)}</select></label>}
    <p>This project carries its source wavelengths and optical constants. Recompute the fit to check the current material.</p>
    <button type="button" className="studio-action" disabled={busy} onClick={()=>void inspect()}>Compare current material with fit</button>
    {result&&<div role="status"><strong>{result.current_material_matches_original?'Current material matches its recorded fit':result.material_present?'Current material differs from its recorded fit':'Fitted material is absent from this design'}</strong>
      <p>{result.fit.samples.filter(v=>v.held_out).length} held-out wavelengths · {result.fit.qualified?'within the recorded limits':'outside the recorded limits'} · maximum |Δn| {result.fit.held_out_errors.max_abs_n.toPrecision(4)}, |Δk| {result.fit.held_out_errors.max_abs_k.toPrecision(4)}.</p></div>}
    {error&&<p className="studio-error" role="alert">{error}</p>}
    <button type="button" className="studio-action" disabled={busy} onClick={()=>void download()}>Download original fit and notebook</button></details>;
}
