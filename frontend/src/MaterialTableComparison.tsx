import {useEffect,useRef,useState} from 'react';
import {request} from './api';
import {downloadCircuit,jsonFile,saveCircuitJson} from './circuitModel';

export type OpticalTable={name:string;source:string;wavelength_um:number[];n:number[];k:number[];temperature_K?:number};
type SourceUncertainty={rows:{wavelength_nm:number;schinke_k_interval_295K:number[];expanded_uncertainty_percent:number;
  jellison_central_k:number;minimum_jellison_halfwidth_for_overlap_293_to_303K:number}[]};
type Comparison={published_uncertainty?:SourceUncertainty;left:string;right:string;rows:{wavelength_um:number;rounded_k:{joint_interval:[number,number]|null};
  rounded_minimum_worst_absolute_k_error:number;film_flux_left:{A:number};film_flux_right:{A:number}}[]};

export function MaterialTableComparison({left,defaultStep}:{left:OpticalTable;defaultStep:string}){
  const [open,setOpen]=useState(false),[right,setRight]=useState<OpticalTable>();
  const [thickness,setThickness]=useState('1'),[leftStep,setLeftStep]=useState(defaultStep),[rightStep,setRightStep]=useState('0.001');
  const [result,setResult]=useState<Comparison>(),[busy,setBusy]=useState(false),[error,setError]=useState('');
  const generation=useRef(0),choice=useRef(0);
  function invalidate(){generation.current++;setResult(undefined);setBusy(false);setError('');}
  useEffect(()=>{
    if(!open||right)return;
    const id=++choice.current;
    request<OpticalTable>('/api/materials/fit/independent-silicon').then(t=>{
      if(id===choice.current){setRight(t);setRightStep('0.001');}
    }).catch(e=>{if(id===choice.current)setError(e.message);});
    return ()=>{choice.current++;};
  },[open,right]);
  const readRight=async(file?:File)=>{
    if(!file)return;
    const id=++choice.current;
    invalidate();
    try{
      const t=await jsonFile(file);
      if(!t||!Array.isArray(t.n)||!Array.isArray(t.k)||!Array.isArray(t.wavelength_um)||typeof t.name!=='string')throw Error('Choose an optical n and k table with wavelengths.');
      if(id===choice.current){setRight(t);setRightStep('0');}
    }catch(e){if(id===choice.current)setError((e as Error).message);}
  };
  const valid=right&&[thickness,leftStep,rightStep].every(v=>v.trim()!==''&&Number.isFinite(Number(v)))&&Number(thickness)>0&&Number(leftStep)>=0&&Number(rightStep)>=0;
  async function calculate(exportBundle=false){
    if(!valid)return;
    const id=++generation.current;
    setBusy(true);setError('');
    const inputs={left,right,thickness_um:Number(thickness),k_step_left:Number(leftStep),k_step_right:Number(rightStep)};
    try{
      if(exportBundle){
        const response=await fetch('/api/materials/fit/export-comparison',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(inputs)});
        if(!response.ok)throw Error('The comparison could not be exported.');
        const zip=await response.blob();
        if(id===generation.current)downloadCircuit(zip,'optical-measurements.zip');
      }else{
        const data=await request<Comparison>('/api/materials/fit/compare-tables',inputs);
        if(id===generation.current)setResult(data);
      }
    }catch(e){if(id===generation.current)setError((e as Error).message);}
    finally{if(id===generation.current)setBusy(false);}
  }
  return <details onToggle={e=>setOpen(e.currentTarget.open)}><summary>Compare independent optical measurements</summary>
    {open&&<section aria-label="Independent optical measurements">
      <p>{left.name} and {right?.name??'loading reference'} · exact shared wavelengths</p>
      <label>Second optical table<input type="file" accept=".json" onChange={e=>void readRight(e.currentTarget.files?.[0])}/></label>
      <div className="circuit-fields">{([
        ['Film thickness (µm)',thickness,setThickness],['First table k reporting step',leftStep,setLeftStep],
        ['Second table k reporting step',rightStep,setRightStep]] as const).map(([name,value,change])=>
          <label key={name}>{name}<input type="number" step="any" min="0" value={value} onChange={e=>{invalidate();change(e.target.value);}}/></label>)}</div>
      <button type="button" className="studio-action" disabled={busy||!valid} onClick={()=>void calculate()}>Compare measurements</button>
      {error&&<p role="alert">{error}</p>}
      {result&&<><p>{result.rows.filter(r=>!r.rounded_k.joint_interval).length} of {result.rows.length} wavelengths have no common acceptable extinction coefficient after rounding.</p>
        <div className="circuit-table" tabIndex={0}><table aria-label="Independent extinction and film absorption"><thead><tr><th>λ (nm)</th><th>Common k range</th>
          <th>Minimum worst k error</th><th>Film A · first</th><th>Film A · second</th></tr></thead><tbody>{result.rows.map(r=>
            <tr key={r.wavelength_um}><td>{Number((r.wavelength_um*1000).toFixed(6))}</td><td>{r.rounded_k.joint_interval?.map(v=>v.toPrecision(4)).join(' to ')??'Disjoint'}</td>
              <td>{r.rounded_minimum_worst_absolute_k_error.toPrecision(4)}</td><td>{(r.film_flux_left.A*100).toFixed(2)}%</td><td>{(r.film_flux_right.A*100).toFixed(2)}%</td></tr>)}</tbody></table></div>
        <p>Ranges use the stated tolerance and printed precision of k. Film absorptions are calculated for a free-standing film in air.</p>
        {result.published_uncertainty&&<details aria-label="Published experimental uncertainty"><summary>Published experimental uncertainty</summary>
          <p>Schinke et al. report expanded uncertainties at 295 K with a coverage factor of two. The last column gives the minimum uncertainty around each Jellison value needed for overlap anywhere from 293 to 303 K, holding the relative Schinke uncertainty fixed.</p>
          <div className="circuit-table" tabIndex={0}><table aria-label="Schinke and Jellison experimental uncertainty"><thead><tr><th>λ (nm)</th><th>Schinke k interval at 295 K</th><th>Jellison k</th><th>Required Jellison half-width</th></tr></thead>
          <tbody>{result.published_uncertainty.rows.map(r=><tr key={r.wavelength_nm}><td>{r.wavelength_nm}</td><td>{r.schinke_k_interval_295K.map(n=>n.toPrecision(4)).join(' to ')}</td>
            <td>{r.jellison_central_k.toPrecision(3)}</td><td>{r.minimum_jellison_halfwidth_for_overlap_293_to_303K.toPrecision(4)}</td></tr>)}</tbody></table></div>
          <p>The paired Jellison transcription supplies central values only. The Schinke interval uses the published experimental uncertainty.</p></details>}
        <button type="button" className="studio-action" onClick={()=>saveCircuitJson(result,'material-comparison.json')}>Download measurement comparison</button>
        <button type="button" className="studio-action" disabled={busy} onClick={()=>void calculate(true)}>Export comparison Python + notebook</button></>}
    </section>}
  </details>;
}
