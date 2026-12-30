import {useEffect,useRef,useState} from 'react';
import {FilmPowerBounds,type PublishedBounds} from './FilmPowerBounds';
import {request} from './api';
import {downloadCircuit,jsonFile,saveCircuitJson} from './circuitModel';

export type OpticalTable={name:string;source:string;wavelength_um:number[];n:number[];k:number[];temperature_K?:number};
type SourceUncertainty={independent_wavelengths:number;independent_with_overlapping_limits_295K:number;rows:{wavelength_nm:number;schinke_k_interval_295K:number[];expanded_uncertainty_percent:number;
  oxide_sensitivity:{recovered_k_range:number[];target_k:number;thickness_change_to_temperature_upper_nm:number};jellison_central_k:number;jellison_propagated_k_limit:number;gap_between_reported_limits_295K:number;independent_of_oxide_calibration:boolean;minimum_jellison_halfwidth_for_overlap_293_to_303K:number}[]};
type Comparison={published_bounds?:PublishedBounds;thickness_um:number;max_relative_k:number;max_abs_k:number;relative_k_floor:number;published_uncertainty?:SourceUncertainty;left:string;right:string;rows:{wavelength_um:number;rounded_k:{joint_interval:[number,number]|null};robust_k:{joint_interval:[number,number]|null};
  rounded_minimum_worst_absolute_k_error:number;film_flux_left:{A:number};film_flux_right:{A:number}}[]};

export function MaterialTableComparison({left,defaultStep,compareWithSchinke=false}:{left:OpticalTable;defaultStep:string;compareWithSchinke?:boolean}){
  const [open,setOpen]=useState(false),[right,setRight]=useState<OpticalTable>();
  const [thickness,setThickness]=useState('1'),[leftStep,setLeftStep]=useState(defaultStep),[rightStep,setRightStep]=useState('0.001');
  const [result,setResult]=useState<Comparison>(),[busy,setBusy]=useState(false),[error,setError]=useState('');
  const generation=useRef(0),choice=useRef(0);
  const dialog=useRef<HTMLDialogElement>(null);
  useEffect(()=>()=>{generation.current++;choice.current++;},[]);
  function invalidate(){generation.current++;setResult(undefined);setBusy(false);setError('');}
  useEffect(()=>{
    if(!open||right)return;
    const id=++choice.current;
    request<OpticalTable>(compareWithSchinke?'/api/materials/fit/example?dataset=silicon-295K':'/api/materials/fit/independent-silicon').then(t=>{
      if(id===choice.current){setRight(t);setRightStep(compareWithSchinke?'0.0000001':'0.001');}
    }).catch(e=>{if(id===choice.current)setError(e.message);});
    return ()=>{choice.current++;};
  },[open,right,compareWithSchinke]);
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
  return <>
    <button type="button" className="studio-action" aria-haspopup="dialog" onClick={()=>{setOpen(true);dialog.current?.showModal();}}>Compare independent optical measurements</button>
    <dialog ref={dialog} className="material-check" aria-label="Optical measurement comparison"
      onClose={()=>{generation.current++;setBusy(false);setOpen(false);}} onKeyDown={e=>{
        if(e.key==='Enter'&&e.target instanceof HTMLInputElement&&e.target.type==='number'){
          e.preventDefault();if(!busy)void calculate();
        }
      }}>
      <header><h2>Optical measurement comparison</h2>
        <button type="button" className="studio-action" onClick={()=>dialog.current?.close()}>Close</button></header>
      {open&&<section aria-label="Independent optical measurements">
      <aside><h3>Measured tables</h3>
      <p>{left.name} and {right?.name??'loading reference'} · exact shared wavelengths</p>
      <label>Second optical table<input type="file" accept=".json" onChange={e=>void readRight(e.currentTarget.files?.[0])}/></label>
      <div className="mc-fields">{([
        ['Film thickness (µm)',thickness,setThickness],['First table k reporting step',leftStep,setLeftStep],
        ['Second table k reporting step',rightStep,setRightStep]] as const).map(([name,value,change])=>
          <label key={name}>{name}<input type="number" step="any" min="0" value={value} onChange={e=>{invalidate();change(e.target.value);}}/></label>)}</div>
      <button type="button" className="studio-action primary" disabled={busy||!valid} onClick={()=>void calculate()}>Compare measurements</button>
      {busy&&<p role="status">Calculating…</p>}
      {error&&<p role="alert">{error}</p>}
      {result&&<div className="mc-exports">
        <button type="button" className="studio-action" onClick={()=>saveCircuitJson(result,'material-comparison.json')}>Download measurement comparison</button>
        <button type="button" className="studio-action" disabled={busy} onClick={()=>void calculate(true)}>Export comparison Python + notebook</button>
      </div>}
      </aside>
      <div className="mc-results">
      {!result?<><h3>Compare optical constants and film absorption</h3>
        <p>Choose two measured tables with common wavelengths. The calculation checks their printed precision and predicts absorption for a film in air.</p>
        <p>For the original Schinke and Jellison silicon tables you can also inspect the film power bounds from the published measurement limits.</p></>:<>
        {result.published_bounds&&<FilmPowerBounds bounds={result.published_bounds} thickness={result.thickness_um}/>}
        <h3>Extinction and rounding</h3>
        <p role="status">{result.rows.filter(r=>!r.rounded_k.joint_interval).length} of {result.rows.length} wavelengths have no common acceptable extinction coefficient after rounding.</p>
        <div className="circuit-table" tabIndex={0}><table aria-label="Independent extinction and film absorption"><thead><tr><th>λ (nm)</th><th>Possible k</th><th>Robust k</th>
          <th>Minimum worst k error</th><th>Film A · first</th><th>Film A · second</th></tr></thead><tbody>{result.rows.map(r=>
            <tr key={r.wavelength_um}><td>{Number((r.wavelength_um*1000).toFixed(6))}</td><td>{r.rounded_k.joint_interval?.map(v=>v.toPrecision(4)).join(' to ')??'Disjoint'}</td>
              <td>{r.robust_k.joint_interval?.map(v=>v.toPrecision(4)).join(' to ')??'None'}</td>
              <td>{r.rounded_minimum_worst_absolute_k_error.toPrecision(4)}</td><td>{(r.film_flux_left.A*100).toFixed(2)}%</td><td>{(r.film_flux_right.A*100).toFixed(2)}%</td></tr>)}</tbody></table></div>
        <p>Possible <i>k</i> meets the tolerances for some value in each rounding interval. Robust <i>k</i> meets them throughout both intervals.
          The absolute tolerance is {result.max_abs_k} and the relative tolerance is {100*result.max_relative_k}% from <i>k</i> = {result.relative_k_floor}.
          Film absorptance A uses each table’s printed values.</p>
        {result.published_uncertainty&&<details aria-label="Published experimental uncertainty"><summary>Published experimental uncertainty</summary>
          <p>{result.published_uncertainty.independent_with_overlapping_limits_295K} of {result.published_uncertainty.independent_wavelengths} independent comparison wavelengths have overlapping experimental limits at 295 K. Schinke et al. use a coverage factor of two. Jellison reports propagated limits with unspecified coverage.</p>
          <div className="circuit-table" tabIndex={0}><table aria-label="Schinke and Jellison experimental uncertainty"><thead><tr><th>λ (nm)</th><th>Schinke k interval at 295 K</th><th>Jellison k ± limit</th><th>Limits at 295 K</th><th>Half-width needed at 293–303 K</th></tr></thead>
          <tbody>{result.published_uncertainty.rows.map(r=><tr key={r.wavelength_nm}><td>{r.wavelength_nm}</td><td>{r.schinke_k_interval_295K.map(n=>n.toPrecision(4)).join(' to ')}</td>
            <td>{r.jellison_central_k.toPrecision(3)} ± {r.jellison_propagated_k_limit.toPrecision(2)}</td><td>{r.independent_of_oxide_calibration?(r.gap_between_reported_limits_295K===0?'Overlap':'Disjoint'):'Calibration point'}</td><td>{r.minimum_jellison_halfwidth_for_overlap_293_to_303K.toPrecision(4)}</td></tr>)}</tbody></table></div>
          <p>The 800 nm value helped calibrate the oxide layer and is excluded from the independent count. The last column varies the Schinke temperature while holding its relative uncertainty fixed.</p>
          <details><summary>Native oxide sensitivity</summary>
            <p>Jellison inferred the silicon index after correcting for a 0.77 nm surface oxide. This calculation holds the modeled ellipsometry signal fixed and varies the oxide by ±0.02 nm and the incidence angle by ±0.02°. Schinke’s 800–840 nm values come from a fit to ellipsometry and transmission measurements.</p>
            <div className="circuit-table" tabIndex={0}><table aria-label="Calculated native oxide sensitivity"><thead><tr><th>λ (nm)</th><th>Recovered k range</th><th>Schinke upper k, 293–303 K</th><th>Oxide shift to reach upper k (nm)</th></tr></thead>
              <tbody>{result.published_uncertainty.rows.map(r=><tr key={r.wavelength_nm}><td>{r.wavelength_nm}</td><td>{r.oxide_sensitivity.recovered_k_range.map(n=>n.toPrecision(4)).join(' to ')}</td><td>{r.oxide_sensitivity.target_k.toPrecision(4)}</td><td>{r.oxide_sensitivity.thickness_change_to_temperature_upper_nm.toFixed(4)}</td></tr>)}</tbody></table></div>
            <p>The last column holds incidence at 67.24°. These are calculated sensitivities. Repeating the experimental inference would require the original ellipsometer readings.</p>
          </details></details>}
        </>}
      </div>
    </section>}
    </dialog>
  </>;
}
