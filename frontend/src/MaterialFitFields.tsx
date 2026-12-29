import {MaterialTableComparison} from './MaterialTableComparison';
import {FitQualification,type Qualification} from './MaterialFitOrigin';
import {useEffect, useRef, useState} from 'react';
import {request} from './api';
import {useModeTarget} from './ProjectSlabModes';
import type {Project} from './projectStore';

type Table = {name:string;source:string;wavelength_um:number[];n:number[];k:number[];temperature_K?:number};
type Sample = {wavelength_um:number;n:number;k:number;fit_n:number;fit_k:number;held_out:boolean};
type Fit = {qualified:boolean;qualification:Qualification;checks:Record<string,boolean|null>;limits:Record<string,number>;held_out_errors:Record<string,number|null>;
  samples:Sample[];material:{poles:unknown[]};scope:string;refinement?:{local_identifiability_gate:boolean}};
const labels = {max_abs_n:'Absolute n error',max_abs_k:'Absolute k error',max_relative_k:'Relative k error'};
const sources = [['silicon-295K','Schinke et al. · silicon at 295 K'],['green-300K','Green · silicon at 300 K'],['jellison-room-temperature','Jellison · n-type Si (100), room temperature'],['custom','Local optical table (JSON)']];

function FitChart({samples,quantity}:{samples:Sample[];quantity:'n'|'k'}){
  const fitted = quantity==='n'?'fit_n':'fit_k';
  const yValues=samples.flatMap(s=>[s[quantity],s[fitted]]);
  const lower=Math.min(...yValues),upper=Math.max(...yValues);
  const first=samples[0].wavelength_um,last=samples[samples.length-1].wavelength_um;
  const x=(v:number)=>12+216*(v-first)/(last-first);
  const y=(v:number)=>68-56*(v-lower)/(upper-lower||1);
  return <figure style={{margin:'0.4rem 0',minWidth:0}}><figcaption>{quantity==='n'?'Refractive index n':'Extinction coefficient k'} · {lower.toPrecision(3)}–{upper.toPrecision(3)}</figcaption>
    <svg viewBox="0 0 240 78" role="img" aria-label={'Fit of '+quantity+' across the measured wavelengths'} style={{width:'100%',display:'block',maxHeight:104}}>
      <path d="M12 8 V68 H228" fill="none" stroke="currentColor" opacity=".35"/>
      <polyline fill="none" stroke="currentColor" strokeWidth="1.7" points={samples.map(s=>x(s.wavelength_um)+','+y(s[fitted])).join(' ')}/>
      {samples.map(s=><circle key={s.wavelength_um} cx={x(s.wavelength_um)} cy={y(s[quantity])} r={s.held_out?3.1:1.7} fill={s.held_out?'var(--studio-surface,Canvas)':'currentColor'} stroke="currentColor"><title>{s.wavelength_um} µm · {quantity} {s[quantity]} · {s.held_out?'withheld':'training'}</title></circle>)}
    </svg></figure>;
}

export function MaterialFitFields({change}:{change:(p:Project|null)=>void}){
  const [dataset,setDataset]=useState('silicon-295K'),[table,setTable]=useState<Table>(),[method,setMethod]=useState('fixed-dictionary');
  const [weighting,setWeighting]=useState('absolute'),[budget,setBudget]=useState(2);
  const [result,setResult]=useState<Fit>(),[error,setError]=useState(''),[busy,setBusy]=useState(false);
  const [override,setOverride]=useState(false),[target,setTarget]=useState(''),[thickness,setThickness]=useState('0.35');
  const [sampling,setSampling]=useState('native-block');
  const [shape,setShape]=useState<'film'|'ridge'>('film'),[ridgeWave,setRidgeWave]=useState('0.95');
  const [solver,device]=target.split('/');
  const local=useModeTarget(!!target,0,'/api/guide/target?solver='+solver+'&device='+device);
  const [resolution,setResolution]=useState('128'),[lo,setLo]=useState(''),[hi,setHi]=useState('');
  const requested=shape==='film'?[Number(lo),Number(hi)]:[Number(ridgeWave)];
  const validRange=!result||requested.every(w=>w>=result.qualification.band_um[0]&&w<=result.qualification.band_um[1])
    &&(shape==='ridge'||requested[0]<requested[1]);
  const seq=useRef(0);
  function invalidate(fit=true){seq.current++;setBusy(false);setError('');change(null);if(fit){setResult(undefined);setOverride(false);}}
  function loadTable(value:Table){
    const waves=value.wavelength_um, first=waves[0], last=waves[waves.length-1];
    setTable(value);setLo(String(first));setHi(String(last));
    setRidgeWave(current=>Number(current)>=first && Number(current)<=last ? current : String(waves[Math.floor(waves.length/2)]));
  }
  useEffect(()=>{let active=true;setTable(undefined);setResult(undefined);setError('');change(null);
    if(dataset!=='custom')request<Table>('/api/materials/fit/example?dataset='+dataset).then(v=>{if(active)loadTable(v);}).catch(e=>{if(active)setError(e.message);});
    return()=>{active=false;seq.current++;change(null);};},[dataset,change]);
  const inputs={table,method,weighting,max_poles:budget};
  async function upload(file?:File){
    invalidate();setTable(undefined);if(!file)return;const revision=seq.current;
    try{if(file.size>256*1024)throw Error('Limit optical tables to 256 KiB.');const json=JSON.parse(await file.text());
      if(!Array.isArray(json.wavelength_um)||!json.wavelength_um.length||!Array.isArray(json.k)||!Array.isArray(json.n))throw Error('Supply wavelength_um, n, k, name and source in the table.');
      if(revision===seq.current)loadTable(json);
    }catch(e){if(revision===seq.current)setError((e as Error).message);}
  }
  async function perform(action:'preview'|'film'|'ridge'|'export'){
    const revision=++seq.current;setBusy(true);setError('');
    try{
      if(action==='preview'){change(null);setOverride(false);const fit=await request<Fit>('/api/materials/fit/preview',inputs);if(revision===seq.current)setResult(fit);}
      if(action==='film'){const project=await request<Project>('/api/materials/fit/film',{inputs,target,interface_sampling:sampling,thickness_um:Number(thickness),resolution:Number(resolution),wavelength_min_um:Number(lo),wavelength_max_um:Number(hi),allow_failed_fit:override});if(revision===seq.current)change(project);}
      if(action==='ridge'){
        const project=await request<Project>('/api/materials/fit/ridge',{inputs,target,wavelength_um:Number(ridgeWave),allow_failed_fit:override});
        if(revision===seq.current)change(project);
      }
      if(action==='export'){const answer=await fetch('/api/materials/fit/export',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(inputs)});
        if(!answer.ok)throw Error('Could not export this material fit.');const blob=await answer.blob();if(revision!==seq.current)return;
        const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='measured-material.zip';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
    }catch(e){if(revision===seq.current)setError((e as Error).message);}
    finally{if(revision===seq.current)setBusy(false);}
  }
  return <fieldset><legend>Measured optical constants</legend>
    <label>Optical table<select value={dataset} onChange={e=>{invalidate();setDataset(e.target.value);}}>{sources.map(([v,label])=><option key={v} value={v}>{label}</option>)}</select></label>
    {dataset==='custom'&&<label>Local table JSON<input type="file" accept=".json,application/json" onChange={e=>void upload(e.target.files?.[0])}/><a href="/api/materials/fit/example" download="example-optical-table.json">Download an example table</a></label>}
    {table&&<p>{table.name} · {table.wavelength_um.length} wavelengths · {table.wavelength_um[0]}–{table.wavelength_um[table.wavelength_um.length-1]} µm. Source: {table.source}</p>}
    {table&&<MaterialTableComparison key={dataset+JSON.stringify(table)} left={table} defaultStep={dataset==='silicon-295K'?'0.0000001':dataset==='jellison-room-temperature'?'0.001':'0'} compareWithSchinke={dataset==='jellison-room-temperature'}/>}
    <div className="field-grid"><label>Pole frequencies<select value={method} onChange={e=>{invalidate();setMethod(e.target.value);}}><option value="fixed-dictionary">Fixed candidate frequencies</option><option value="continuous-variable-projection">Refine continuous frequencies</option></select></label>
    <label>Absorption weighting<select value={weighting} onChange={e=>{invalidate();setWeighting(e.target.value);}}><option value="absolute">Absolute error</option><option value="absolute-and-relative">Absolute and relative error</option></select></label>
    <label>Maximum passive poles<select value={budget} onChange={e=>{invalidate();setBudget(Number(e.target.value));}}><option>1</option><option>2</option></select></label></div>
    <button type="button" className="studio-action" disabled={!table||busy} onClick={()=>void perform('preview')}>Evaluate held-out wavelengths</button>
    {busy&&<p role="status">Working locally…</p>}{error&&<p className="studio-error" role="alert">{error}</p>}
    {result&&<section aria-label="Held-out fit results"><h3>{result.qualified?'Held-out limits passed':'Held-out limits missed'}</h3>
      <p>{result.samples.filter(s=>s.held_out).length} withheld wavelengths · {result.material.poles.length} passive poles. Hollow circles mark withheld measurements. Lines show the fitted model.</p>
      <div className="field-grid"><FitChart samples={result.samples} quantity="n"/><FitChart samples={result.samples} quantity="k"/></div>
      <dl>{Object.entries(labels).map(([key,label])=><div key={key}><dt>{label}</dt><dd>{result.held_out_errors[key]?.toPrecision(4)??'Below absorption floor'} · limit {result.limits[key]}</dd></div>)}</dl>
      <p>{result.scope}</p>{result.refinement&&<p>Individual oscillator parameters {result.refinement.local_identifiability_gate?'passed':'missed'} the local identifiability check. The exported report includes the condition number and active bounds.</p>}
      <FitQualification evidence={result.qualification} requested={validRange?requested:undefined}/>
      <button type="button" className="studio-action" disabled={busy} onClick={()=>void perform('export')}>Export fit Python and notebook</button>
      <label>Study geometry<select value={shape} onChange={e=>{invalidate(false);setShape(e.target.value==='ridge'?'ridge':'film');setTarget('');}}>
        <option value="film">Planar film spectrum</option><option value="ridge">Finite 3D ridge with a field probe</option></select></label>
      <div className="field-grid">{shape==='film'&&([['Thickness (µm)',thickness,setThickness],['Cells per µm',resolution,setResolution],['Minimum wavelength (µm)',lo,setLo],['Maximum wavelength (µm)',hi,setHi]] as const).map(([label,value,update])=><label key={label}>{label}<input type="number" step="any" value={value} onChange={e=>{invalidate(false);update(e.target.value);}}/></label>)}
      {shape==='film'&&<label>Film interface sampling<select value={sampling} onChange={e=>{invalidate(false);setSampling(e.target.value);}}><option value="native-block">Native Meep block</option><option value="tangential-cell-average">Average tangential susceptibility over cells</option></select></label>}
      {shape==='ridge'&&<><p>550 × 200 × 170 nm ridge · 25 nm grid · 15 fs point-current study. Edit the solid and probe in the project.</p>
        <label>Ridge wavelength (µm)<input type="number" min=".5" max="3" step="any" value={ridgeWave}
          onChange={e=>{invalidate(false);setRidgeWave(e.target.value);}}/></label></>}
      <label>Execution target<select value={target} onChange={e=>{invalidate(false);setTarget(e.target.value);}}><option value="">Choose a target</option><option value="meep/cpu">Meep · CPU</option>
        {shape==='ridge'&&<><option value="fdtdx/cpu">FDTDX · CPU</option><option value="fdtdx/gpu">FDTDX · NVIDIA GPU</option></>}</select></label></div>
      {target&&<p role="status">{local?.available?'Available locally · '+(local.device_name??target):local?.reason??'Checking the selected local target…'}</p>}
      {!result.qualified&&<label><input type="checkbox" checked={override} onChange={e=>{invalidate(false);setOverride(e.target.checked);}}/>{shape==='film'?'Use this failed fit for an exploratory film':'Use this failed fit for an exploratory ridge'}</label>}
      {!validRange&&<p role="alert" className="studio-error">{shape==='film'?'Enter increasing wavelength bounds':'Enter a wavelength'} within {result.qualification.band_um.join('–')} µm. This fit cannot be extrapolated.</p>}
      <button type="button" className="studio-action" disabled={busy||!validRange||!target||!local?.available||(!result.qualified&&!override)} onClick={()=>void perform(shape)}>{shape==='film'?'Prepare film project':'Prepare 3D ridge project'}</button>
    </section>}</fieldset>;
}
