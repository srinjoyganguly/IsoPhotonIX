import {useState} from 'react';
import type {CircuitResult} from './circuitModel';

const number=(n:number|null|undefined)=>n==null ? '—' : String(Number(n.toPrecision(7)));
function coefficient(result:CircuitResult, f:number, out:number, inc:number) {
  if(!result.valid_bin[f])return;
  const re=result.s_real[f]?.[out]?.[inc], im=result.s_imag[f]?.[out]?.[inc];
  if(re==null || im==null || !Number.isFinite(re) || !Number.isFinite(im))return;
  return {re,im,power:re*re+im*im,phase:result.phase_valid[f]?.[out]?.[inc]?Math.atan2(im,re):null};
}

export function CircuitResults({result}:{result:CircuitResult}) {
  const ports=result.external_ports, waves=result.wavelength_um;
  const [f,setF]=useState(Math.floor(waves.length/2)),[inc,setInc]=useState(0),[out,setOut]=useState(ports.length>1?1:0);
  const [metric,setMetric]=useState<'power'|'phase'>('power');
  const values=waves.map((_,i)=>coefficient(result,i,out,inc)?.[metric]??null);
  const visible=values.filter((v):v is number=>v!==null);
  const lo=metric==='phase'?-Math.PI:0;
  const hi=metric==='phase'?Math.PI:Math.max(1,...visible);
  const start=Math.min(...waves), end=Math.max(...waves);
  const x=(i:number)=>end===start ? 335 : 52+(waves[i]-start)/(end-start)*560;
  const y=(n:number)=>16+145*(hi-n)/(hi-lo);
  let open=false;
  const path=values.map((value,i)=>{if(value===null){open=false;return '';}const next=(open?'L':'M')+x(i)+' '+y(value);open=true;return next;}).join(' ');
  const row=result.rows[f];
  return <section className="circuit-results" aria-label="Calculated circuit response">
    <h3>Circuit response</h3>
    <p>{result.valid_bin.filter(Boolean).length} / {waves.length} qualified frequency samples · {ports.length} external ports</p>
    <div className="circuit-fields"><label>Excited port<select value={inc} onChange={e=>setInc(Number(e.target.value))}>{ports.map((p,i)=><option key={p} value={i}>{p}</option>)}</select></label>
      <label>Outgoing port<select value={out} onChange={e=>setOut(Number(e.target.value))}>{ports.map((p,i)=><option key={p} value={i}>{p}</option>)}</select></label>
      <label>Plot quantity<select value={metric} onChange={e=>setMetric(e.target.value as typeof metric)}><option value="power">Modal power |S|²</option><option value="phase">Principal phase (rad)</option></select></label></div>
    <svg className="circuit-spectrum" viewBox="0 0 640 196" role="img" aria-label={'Calculated '+metric+' from '+ports[inc]+' to '+ports[out]}>
      {[0,.5,1].map(t=><g key={t}><path d={'M52 '+y(lo+t*(hi-lo))+'H612'}/><text x="46" y={y(lo+t*(hi-lo))+4} textAnchor="end">{number(lo+t*(hi-lo))}</text></g>)}
      {metric==='power'&&<path className="circuit-line" d={path}/>}
      {values.map((v,i)=>v===null?null:<circle key={i} data-bin={i} data-value={v} cx={x(i)} cy={y(v)} r={i===f?4.5:3}/>)}
      <text x="52" y="183">{number(start)}</text><text x="335" y="188" textAnchor="middle">Wavelength (µm)</text><text x="612" y="183" textAnchor="end">{number(end)}</text>
    </svg>
    <label>Inspect wavelength<select value={f} onChange={e=>setF(Number(e.target.value))}>{waves.map((w,i)=><option key={i} value={i}>{number(w)} µm · {result.rows[i].status}</option>)}</select></label>
    <p className="circuit-status" role="status">{row.status}{row.reason ? ' · '+row.reason : ''}</p>
    {row.status==='ill-conditioned'&&<p>Inspect the internal return paths and their reflection phases near this frequency. Choose another wavelength to inspect qualified bins.</p>}
    {row.status==='masked'&&<p>Check the connected models for missing samples or incompatible port indices at this wavelength.</p>}
    <dl className="study-summary"><div><dt>Closure condition number</dt><dd>{number(row.condition_number)}</dd></div>
      <div><dt>Smallest closure singular value</dt><dd>{number(row.min_singular_value)}</dd></div>
      <div><dt>Maximum singular value of S</dt><dd>{number(row.maximum_singular_value)}</dd></div>
      <div><dt>Reciprocity residual</dt><dd>{number(row.reciprocity_max_abs)}</dd></div>
      <div><dt>Passivity diagnostic</dt><dd>{row.passive==null?'Unavailable':row.passive?'Within tolerance':'Exceeds tolerance'}</dd></div>
      <div><dt>Reciprocity diagnostic</dt><dd>{row.reciprocal==null?'Unavailable':row.reciprocal?'Within tolerance':'Exceeds tolerance'}</dd></div></dl>
    <p className="studio-muted">Diagnostic tolerance {result.diagnostic_tolerance}. Qualification indicates a usable solve at this frequency.</p>
    <div className="circuit-table" tabIndex={0} role="region" aria-label="Complex scattering matrix">
      <table><caption>Complex response at {number(waves[f])} µm</caption><thead><tr><th>Outgoing</th><th>Excited</th><th>Real</th><th>Imaginary</th><th>|S|²</th><th>Phase (rad)</th></tr></thead>
        <tbody>{ports.flatMap((o,i)=>ports.map((p,j)=>{const v=coefficient(result,f,i,j);return <tr key={i+'-'+j} data-matrix={i+'-'+j}><th>{o}</th><td>{p}</td><td>{number(v?.re)}</td><td>{number(v?.im)}</td><td>{number(v?.power)}</td><td>{v?.phase==null?'Unresolved':number(v.phase)}</td></tr>;}))}</tbody></table></div>
    <p className="studio-muted">Phase is shown at the declared port planes when the solver qualifies it. Amplitude floor {result.phase_floor}. Gaps mark unavailable samples.</p>
  </section>;
}
