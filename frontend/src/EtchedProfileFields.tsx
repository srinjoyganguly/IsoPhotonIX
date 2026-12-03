import {useEffect,useRef,useState} from 'react';
import {request} from './api';
import type {Project} from './projectStore';

type Recipe={schema:string;schema_version:number;rails:{center_um:number;mask_width_um:number}[];material:unknown;
  cladding_index:number;film_height_um:number;etch_depth_um:number;sidewall_angle_deg:number;side_bias_um:number;wafer_width_um:number;length_um:number};
type Measurement={source:string;schema:string;optically_extracted_mean_base_width_nm?:number;optically_extracted_mean_height_nm?:number;sem_bottom_width_nm?:number;sem_height_nm?:number;top_width_nm?:number;top_width_source?:string};
type Preview={project:Project;recipe:Recipe;report:{rails:{top_width_um:number;base_width_um:number}[];
  retained_slab_height_um:number;retained_volume_um3:number;design_grid:{signed_relative_volume_error:number;within_eight_percent:boolean}};
  estimate:{grid:number[]};mask_provenance:{gds_sha256:string}|null};
const units=[
  ['mask_width_um','Protected mask width (µm)'],['length_um','Rail length (µm)'],['film_height_um','Film height (µm)'],
  ['etch_depth_um','Etch depth (µm)'],['sidewall_angle_deg','Sidewall angle from vertical (°)'],
  ['side_bias_um','Bias per side (µm)'],['wafer_width_um','Wafer strip width (µm)'],
] as const;
async function encodeMask(file:File){
  if(file.size>4*1024*1024)throw Error('The GDS mask must fit within 4 MiB.');
  const bytes=new Uint8Array(await file.arrayBuffer());
  let raw='';for(let i=0;i<bytes.length;i+=16384)raw+=String.fromCharCode(...bytes.subarray(i,i+16384));
  return btoa(raw);
}

export function EtchedProfileFields({change}:{change:(p:Project|null)=>void}){
  const [base,setBase]=useState<Recipe>(),[values,setValues]=useState<Record<string,string>>({});
  const [target,setTarget]=useState(''),[mesh,setMesh]=useState('24'),[mask,setMask]=useState<File>(),[stack,setStack]=useState<File>();
  const [preview,setPreview]=useState<Preview>(),[error,setError]=useState(''),[busy,setBusy]=useState(false),[retry,setRetry]=useState(0);
  const [preset,setPreset]=useState('example');
  const [measurement,setMeasurement]=useState<Measurement>();
  const revision=useRef(0);
  function invalidate(){revision.current++;setBusy(false);setPreview(undefined);setError('');change(null);}
  useEffect(()=>{
    let alive=true;
    if(preset==='example'){
      request<Recipe>('/api/fabrication/etch-profile/example').then(r=>{if(alive){setBase(r);setMeasurement(undefined);}})
        .catch(e=>{if(alive)setError(e.message);});
    } else {
      request<{recipe:Recipe;measurement:NonNullable<typeof measurement>}>('/api/fabrication/etch-profile/measured/'+preset)
        .then(v=>{if(alive){setBase(v.recipe);setMeasurement(v.measurement);}})
        .catch(e=>{if(alive)setError(e.message);});
    }
    return()=>{alive=false;revision.current++;change(null);};
  },[change,retry,preset]);
  async function review(){
    if(!base || !target)return;
    const sequence=++revision.current;setBusy(true);setPreview(undefined);setError('');change(null);
    try{
      const recipe={...base,rails:base.rails.map(r=>({...r}))};
      for(const [key] of units){
        if(mask&&['mask_width_um','length_um','film_height_um'].includes(key))continue;
        const text=values[key];if(text===undefined)continue;
        if(!text.trim()||!Number.isFinite(Number(text)))throw Error('Enter a finite number for each physical dimension.');
        if(key==='mask_width_um')recipe.rails[0].mask_width_um=Number(text);else recipe[key]=Number(text);
      }
      if(!!mask!==!!stack)throw Error('Choose both the GDS mask and its process JSON.');
      if(stack&&stack.size>1024*1024)throw Error('The process JSON must fit within 1 MiB.');
      const uploaded=mask&&stack?{gds_base64:await encodeMask(mask),process:JSON.parse(await stack.text())}:{};
      const result=await request<Preview>('/api/fabrication/etch-profile',{recipe,target,resolution:Number(mesh),...uploaded});
      if(sequence===revision.current){setPreview(result);change(result.project);}
    }catch(e){if(sequence===revision.current)setError((e as Error).message);}
    finally{if(sequence===revision.current)setBusy(false);}
  }
  function download(){
    if(!preview)return;
    const {recipe,report,mask_provenance,estimate}=preview;
    const url=URL.createObjectURL(new Blob([JSON.stringify({recipe,report,mask_provenance,estimate,starting_measurement:measurement},null,2)],{type:'application/json'}));
    const a=document.createElement('a');a.href=url;a.download='etched-fabrication-record.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
  }
  if(!base)return <p role={error?'alert':'status'}>{error||'Reading etch recipe…'} {error&&<button type="button" onClick={()=>setRetry(n=>n+1)}>Retry</button>}</p>;
  return <fieldset><legend>Protected mask and etch</legend>
    <label>Starting process <select aria-label="Starting process" value={preset} onChange={e=>{invalidate();setBase(undefined);setValues({});setMask(undefined);setStack(undefined);setPreset(e.target.value);}}>
      <option value="example">Example etch</option><option value="center">Xing et al. · wafer centre die</option>
      <option value="edge">Xing et al. · wafer edge die</option>
      <option value="sem-470">Dwivedi et al. · 470 nm strip</option><option value="sem-607">Dwivedi et al. · 606.7 nm strip</option>
      <option value="sem-805">Dwivedi et al. · 805 nm strip</option></select></label>
    {measurement?.schema==='isophotonix-extracted-die-mean-v1'&&<p>Optically extracted die means for the 450 nm mask: base width {measurement.optically_extracted_mean_base_width_nm} nm,
      {' '}film height {measurement.optically_extracted_mean_height_nm} nm. <a href={measurement.source} target="_blank" rel="noreferrer">Published measurements, Table 4</a></p>}
    {measurement?.schema==='isophotonix-sem-guide-v1'&&<p>Measured base width {measurement.sem_bottom_width_nm} nm and film height {measurement.sem_height_nm} nm.
      {' '}Top width {measurement.top_width_nm} nm ({measurement.top_width_source}).{' '}
      <a href={measurement.source} target="_blank" rel="noreferrer">Dwivedi et al., Figure 6</a></p>}
    <p>Wafer height runs along +y. Light propagates along +z. A positive angle widens each rail at its base.</p>
    <details><summary>Use a local GDS mask</summary><p>Choose straight protected rectangles along GDS x on one process layer. Their width, length and film height come from the files.</p>
      <label>Protected GDS mask<input type="file" accept=".gds,.gdsii" onChange={e=>{invalidate();setMask(e.target.files?.[0]);}}/></label>
      <label>Process stack JSON<input type="file" accept=".json" onChange={e=>{invalidate();setStack(e.target.files?.[0]);}}/></label></details>
    <div className="field-grid">{units.map(([key,label])=><label key={key}>{label}
      <input type="number" step="any" disabled={!!mask&&['mask_width_um','length_um','film_height_um'].includes(key)} value={values[key]??(key==='mask_width_um'?base.rails[0].mask_width_um:base[key])}
        onChange={e=>{invalidate();setValues({...values,[key]:e.target.value});}}/></label>)}
      <label>Grid cells per µm<input type="number" min="10" max="40" step="1" value={mesh} onChange={e=>{invalidate();setMesh(e.target.value);}}/></label></div>
    <label>Execution target<select value={target} onChange={e=>{invalidate();setTarget(e.target.value);}}>
      <option value="">Select local hardware</option><option value="meep/cpu">Meep · CPU</option></select></label>
    <button type="button" className="studio-action" onClick={()=>void review()} disabled={!target||busy}>{busy?'Checking geometry…':'Preview fabricated geometry'}</button>
    {error&&<p role="alert">{error}</p>}
    {preview&&<section aria-label="Fabrication preview"><p>{preview.report.rails.map((r,i)=><span key={i}>Rail {i+1} top {r.top_width_um.toFixed(4)} µm · base {r.base_width_um.toFixed(4)} µm. </span>)}
      Retained slab {preview.report.retained_slab_height_um.toFixed(4)} µm.</p>
      <p>Grid {preview.estimate.grid.join(' × ')}. Sampled material volume differs from the drawn volume by {(preview.report.design_grid.signed_relative_volume_error*100).toFixed(2)}%.
      {' '}{preview.report.design_grid.within_eight_percent?'Within the 8% occupancy criterion.':'Exceeds the 8% occupancy criterion.'} Native field and phase convergence require separate checks.</p>
      {preview.mask_provenance&&<p>Source GDS SHA-256 <code style={{overflowWrap:'anywhere'}}>{preview.mask_provenance.gds_sha256}</code></p>}
      <button type="button" className="studio-action" onClick={download}>Download fabrication record</button></section>}
  </fieldset>;
}
