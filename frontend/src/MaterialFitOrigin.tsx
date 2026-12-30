import {useEffect,useRef,useState} from 'react';
import type {Project} from './projectStore';
import {request} from './api';

type TransferRow={nm:number;predicted_k:number;central:boolean;both_endpoints:boolean};
type Series={label:string;doi:string;rows:TransferRow[];central:number;endpoints:number};
export type Qualification={band_um:[number,number];series:Series[];archived_series?:Series[];message:string;scope:string;
  state:'matched'|'unverified'|'no_record'};

export function FitQualification({evidence:q,requested}:{evidence:Qualification;requested?:number[]}){
  const [lo,hi]=q.band_um;
  const series=q.archived_series??q.series;
  function selection(s:Series){
    if(!requested)return '';
    const rows=s.rows.filter(r=>r.nm/1000>=requested[0]&&r.nm/1000<=requested[requested.length-1]);
    if(rows.length===s.rows.length)return '';
    if(!rows.length)return ' · No data in the current selection';
    return ' · Selection '+rows.filter(r=>r.both_endpoints).length+'/'+rows.length+' at both endpoints';
  }
  return <section aria-label="Scope of material evidence">
    <p><strong>Source band {lo}–{hi} µm.</strong> {q.scope}</p>
    <p className={q.state==='unverified'?'studio-error':undefined}>{q.message}</p>
    {!!series.length&&<>
      {series.some(s=>s.endpoints<s.rows.length)&&<p className="studio-warning">The {q.archived_series?'archived ':''}fit misses at least one external uncertainty check.</p>}
      <p>Counts show how many points pass both |Δk| ≤ 0.0005 and relative error ≤ 15%. Wavelengths may share uncertainty.</p>
      {series.map(s=><details key={s.label}>
        <summary>{q.archived_series&&'Archived fit · '}{s.label} · {s.central}/{s.rows.length} central · {s.endpoints}/{s.rows.length} at both endpoints{selection(s)}</summary>
        <div className="circuit-table" tabIndex={0}><table aria-label={s.label+' extinction checks'}>
          <thead><tr><th>λ (nm)</th><th>Predicted k</th><th>Central</th><th>Both endpoints</th></tr></thead>
          <tbody>{s.rows.map(r=><tr key={r.nm}><td>{r.nm}</td><td>{r.predicted_k.toPrecision(5)}</td>
            <td>{r.central?'Pass':'Fail'}</td><td>{r.both_endpoints?'Pass':'Fail'}</td></tr>)}</tbody></table></div>
        <p><a href={s.doi} rel="noreferrer" target="_blank">Measurement source</a>
          {s.label.startsWith('Wang')&&' · Wang used different wafers at 820 and 840 nm. The 830 nm assignment is uncertain.'}</p>
      </details>)}
    </>}
  </section>;
}

type Result={current_material_matches_original:boolean;material_present:boolean;original_material_sha256:string;
  exploratory_override:boolean;fit:{qualification:Qualification;qualified:boolean;table_sha256:string;method:string;samples:{held_out:boolean}[];held_out_errors:{max_abs_n:number;max_abs_k:number;max_relative_k:number|null}}};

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
      <p>{result.fit.samples.filter(v=>v.held_out).length} held-out wavelengths · {result.fit.qualified?'within the recorded limits':'outside the recorded limits'} · maximum |Δn| {result.fit.held_out_errors.max_abs_n.toPrecision(4)}, |Δk| {result.fit.held_out_errors.max_abs_k.toPrecision(4)}.</p>
      {!result.current_material_matches_original&&<p>These checks apply only to the recorded fit.</p>}
      <FitQualification evidence={result.fit.qualification}/></div>}
    {error&&<p className="studio-error" role="alert">{error}</p>}
    <button type="button" className="studio-action" disabled={busy} onClick={()=>void download()}>Download original fit and notebook</button></details>;
}
