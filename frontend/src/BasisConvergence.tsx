import {useEffect, useState} from 'react';
import {request} from './api';

type Maximum = {wavelength_um:number; order:number; direction:'r'|'t'; value:number};
type Pair = {
  half_orders:[number,number]; status:string; wavelengths:number; invalid_wavelengths_um:number[];
  channel_counts:{propagating:number; qualified_phase:number; weak_both:number; crossed_phase_floor:number; grazing:number};
  maximum_power_change:Maximum|null; maximum_eligible_phase_change_rad:Maximum|null; maximum_flux_closure_error:number|null;
};
type Report = {status:string; recommended_half_orders:number|null; pairs:Pair[]; scope:string; complete:boolean};
const defaults = {absolute_power:'0.005',phase_rad:'0.08',phase_power_floor:'0.01',flux_closure:'1e-8'};
const fields = [
  ['absolute_power','Absolute order power change'],['phase_rad','Wrapped phase change (rad)'],
  ['phase_power_floor','Minimum power for phase'],['flux_closure','Flux closure error']
] as const;

function measured(item:Maximum|null) {
  if(!item)return 'Unresolved';
  return <>{item.value.toPrecision(3)} <small>({item.direction.toUpperCase()}{item.order>=0?'+':''}{item.order}, {item.wavelength_um} µm)</small></>;
}

export function BasisConvergence({requestId,finished}:{requestId:string;finished:boolean}) {
  const [inputs,setInputs]=useState(defaults);
  const [query,setQuery]=useState(new URLSearchParams(defaults).toString());
  const [report,setReport]=useState<Report>();
  const [error,setError]=useState('');
  useEffect(()=>{
    let current=true;
    setError('');setReport(undefined);
    request<Report>('/api/analysis/project-sweeps/'+requestId+'/basis-convergence?'+query)
      .then(r=>{if(current)setReport(r);}).catch(e=>{if(current)setError(e.message);});
    return ()=>{current=false;};
  },[requestId,query,finished]);
  const path='/api/analysis/project-sweeps/'+requestId+'/basis-convergence?'+query;
  return <section className="basis-convergence" aria-label="Fourier basis convergence">
    <h3>Fourier basis convergence</h3>
    <p>Compare every propagating reflected and transmitted order at its recorded wavelength. Weak channels retain their power measurement.</p>
    <details><summary>Comparison tolerances</summary>
      <form onSubmit={e=>{e.preventDefault();setQuery(new URLSearchParams(inputs).toString());}}>
        <div className="studio-tools">{fields.map(([key,label])=><label key={key}>{label}
          <input required type="number" step="any" value={inputs[key]} onChange={e=>setInputs({...inputs,[key]:e.target.value})}/>
        </label>)}</div>
        <button type="submit" className="studio-action">Apply tolerances</button>
      </form>
    </details>
    {error&&<p role="alert">{error}</p>}
    {!error&&!report&&<p role="status">Reading registered measurements…</p>}
    {report&&<><p role="status"><strong>{report.status==='passed'?'Basis stability passed':report.status==='failed'?'Basis stability failed':report.status==='inconclusive'?'Basis stability inconclusive':'Waiting for the complete basis sweep'}</strong>
      {report.recommended_half_orders!==null&&<> · Use {report.recommended_half_orders} half-orders ({2*report.recommended_half_orders+1} harmonics) for the stated tolerances.</>}</p>
      {!!report.pairs.length&&<div className="sweep-scroll" tabIndex={0} aria-label="Scroll adjacent Fourier refinements"><table>
        <caption>Adjacent basis changes at the physical front and rear faces</caption><thead><tr><th>Half-orders</th><th>Max |Δ power|</th><th>Max |Δ phase| (rad)</th><th>Qualified / weak / crossing</th><th>Result</th></tr></thead>
        <tbody>{report.pairs.map(p=><tr key={p.half_orders.join('-')}><th>{p.half_orders.join(' → ')}</th><td>{measured(p.maximum_power_change)}</td><td>{measured(p.maximum_eligible_phase_change_rad)}</td><td>{p.channel_counts.qualified_phase} / {p.channel_counts.weak_both} / {p.channel_counts.crossed_phase_floor}</td><td>{p.status}</td></tr>)}</tbody>
      </table></div>}
      <p>Two consecutive refinements must pass. A later failed or unresolved comparison keeps the recommendation open. This checks the Fourier basis at fixed layer geometry.</p>
      <a className="studio-action" href={path} download="basis-convergence.json">Export convergence data</a>
      {finished&&<a className="studio-action" href={'/api/analysis/project-sweeps/'+requestId+'/reproduce?basis=true&'+query} download>Export convergence Python and notebook</a>}
    </>}
  </section>;
}
