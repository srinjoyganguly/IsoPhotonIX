import { useEffect, useState } from 'react';
import { request } from './api';

export type SlantedDesign = {
  period_um:number; height_um:number; fill:number; slant_deg:number; slices:number;
  ridge_index:number; top_index:number; bottom_index:number; half_orders:number;
  incidence_deg:number; wavelength_um:number[]; polarization:'te'|'tm'; device:'cpu'|'gpu';
};
type Presets = Record<'initial'|'optimized',SlantedDesign>;
const inputs = [
  ['period_um','Period (µm)',.1,10],['height_um','Ridge height (µm)',.01,10],
  ['fill','Ridge fill fraction',.0001,.9999],['slant_deg','Sidewall angle from vertical (°)',-80,80],
  ['slices','Horizontal slices',1,64],
] as const;

export function SlantedGratingFields({change}:{change:(d:SlantedDesign|null)=>void}){
  const [presets,setPresets]=useState<Presets>(),[preset,setPreset]=useState<keyof Presets>('optimized');
  const [parameters,setParameters]=useState<Record<string,string>>({});
  const [target,setTarget]=useState<''|'cpu'|'gpu'>(''),[error,setError]=useState(''),[retry,setRetry]=useState(0);
  useEffect(()=>{
    let active=true;
    request<Presets>('/api/periodic/slanted/presets').then(data=>{if(active){setPresets(data);setError('');}})
      .catch(e=>{if(active)setError(e.message);});
    return ()=>{active=false;};
  },[retry]);
  useEffect(()=>{
    if(!presets||!target){change(null);return;}
    const design={...presets[preset],device:target};
    for(const [key,,low,high] of inputs){
      const value=parameters[key]===undefined ? design[key] : Number(parameters[key]);
      if(parameters[key]===''||!Number.isFinite(value)||value<low||value>high||(key==='slices'&&!Number.isInteger(value))){change(null);return;}
      design[key]=value;
    }
    change(design);
  },[presets,preset,parameters,target,change]);
  if(error)return <p role="alert">{error} <button type="button" onClick={()=>setRetry(n=>n+1)}>Reload grating presets</button></p>;
  if(!presets)return <p role="status">Reading grating parameters…</p>;
  return <fieldset><legend>Slanted surface-relief grating</legend>
    <label>Reference geometry<select value={preset} onChange={e=>{setPreset(e.target.value as keyof Presets);setParameters({});}}>
      <option value="optimized">Ansys optimized in-coupler</option><option value="initial">Ansys initial in-coupler</option></select></label>
    <div className="field-grid">{inputs.map(([key,label,min,max])=><label key={key}>{label}
      <input type="number" required min={min} max={max} step={key==='slices'?'1':'any'} value={parameters[key]??presets[preset][key]}
        onChange={e=>setParameters(prev=>({...prev,[key]:e.target.value}))}/></label>)}</div>
    <label>Execution target<select required value={target} onChange={e=>setTarget(e.target.value as typeof target)}>
      <option value="">Select local hardware</option><option value="cpu">CPU · NumPy</option><option value="gpu">NVIDIA GPU · JAX</option></select></label>
    <p>Each slice is editable in the 3D view. The study uses 550 nm light, incident from air, with its electric field along the ridges.</p>
  </fieldset>;
}
