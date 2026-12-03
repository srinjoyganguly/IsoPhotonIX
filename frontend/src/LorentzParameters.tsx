import type {LorentzPole} from './geometryModel';

export type LorentzDraft = {epsilon_inf:string;lo:string;hi:string;poles:Record<keyof LorentzPole,string>[]};
const pole={delta_epsilon:'.8',resonance_per_um:'.81',gamma_per_um:'.06'};
export const defaultOscillator:LorentzDraft = {epsilon_inf:'2.25',lo:'1.35',hi:'1.75',poles:[pole]};
const specs=[['delta_epsilon','Strength Δε',1e-8,20],['resonance_per_um','Resonance (cycles/µm)',.05,5],['gamma_per_um','Damping (cycles/µm)',.0001,5]] as const;

export function LorentzParameters({value,onChange}:{value:LorentzDraft;onChange:(d:LorentzDraft)=>void}) {
  return <div className="lorentz-controls"><label>High-frequency permittivity ε∞<input type="number" min="1" max="20" step="any" value={value.epsilon_inf} onChange={e=>onChange({...value,epsilon_inf:e.target.value})}/></label>
    <label>Material band minimum (µm)<input type="number" min=".2" max="5" step="any" value={value.lo} onChange={e=>onChange({...value,lo:e.target.value})}/></label>
    <label>Material band maximum (µm)<input type="number" min=".2" max="5" step="any" value={value.hi} onChange={e=>onChange({...value,hi:e.target.value})}/></label>
    {value.poles.map((p,i)=><fieldset key={i}><legend>Oscillator {i+1}</legend>{specs.map(([key,label,min,max])=><label key={key}>{label}
      <input aria-label={'Oscillator '+(i+1)+' '+label} type="number" min={min} max={max} step="any" value={p[key]} onChange={e=>onChange({...value,poles:value.poles.map((v,n)=>n===i?{...v,[key]:e.target.value}:v)})}/></label>)}
      {value.poles.length>1&&<button type="button" onClick={()=>onChange({...value,poles:value.poles.filter((_,n)=>n!==i)})}>Remove oscillator {i+1}</button>}</fieldset>)}
    <button type="button" disabled={value.poles.length>=4} onClick={()=>onChange({...value,poles:[...value.poles,{...pole}]})}>Add oscillator</button>
    <p>Frequencies use cycles per micrometre. The time-domain response uses the same poles across the declared band. <a href="https://meep.readthedocs.io/en/stable/Materials/" target="_blank" rel="noreferrer">Meep material convention</a></p>
  </div>;
}
