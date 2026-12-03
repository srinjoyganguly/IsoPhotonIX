import {useState} from 'react';
import {request} from './api';

export type DiffractionJob={id:string;status:string;config?:{study_type:string};project?:{study_id:string}};
type Native={power:number;real:number;imag:number};
type Value={status:string;fourier:Native|null;fdfd:Native|null;power_delta:number|null;
  amplitude_delta:{real:number;imag:number;abs:number}|null;magnitude_ratio:number|null;phase_delta_rad:number|null};
type NativeBin={status:string;R?:number;T?:number;lossless_balance_residual?:number;reason?:string};
type Sample={wavelength_um:number;status:string;fourier:NativeBin;fdfd:NativeBin;orders:{order:number;r:Value;t:Value}[]};
type Report={samples:Sample[];cell:{period_um:number;front_depth_um:number;rear_depth_um:number;incidence_deg:number};
  fourier:{actual_device:string;half_orders:number};fdfd:{actual_device:string;cells_per_period:number}};
const fmt=(x:number|null|undefined)=>x==null?'—':String(Number(x.toPrecision(8)));
const descriptions:Record<string,string>={
  resolved:'Both propagating powers exceed 0.01. The signed phase uses FDFD relative to Fourier.',
  weak:'At least one normal power is at or below 0.01. Phase and relative amplitude are unresolved.',
  evanescent:'This exterior channel is evanescent. Its field may be nonzero while its normal power vanishes.',
  grazing:'This order lies at grazing cutoff. The signed phase and relative amplitude are unresolved.',
  'missing-order':'Only one run retained this signed order. A two-method residual is unavailable.'
};
function download(data:Report){
  const link=document.createElement('a'),url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)+'\n'],{type:'application/json'}));
  link.href=url;link.download='periodic-te-comparison.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
function PairMeasurements({data}:{data:Report}){
  const [wi,setWi]=useState(()=>Math.max(0,data.samples.findIndex(s=>s.status==='matched')));
  const [order,setOrder]=useState(0),[side,setSide]=useState<'r'|'t'>('t');
  const wave=data.samples[wi],entry=wave.orders.find(o=>o.order===order)??wave.orders[0],value=entry?.[side];
  return <section aria-label="Paired signed diffraction measurements">
    <p>Same periodic dielectric profile · period {fmt(data.cell.period_um)} µm · incidence {fmt(data.cell.incidence_deg)}° · front and rear depths {fmt(data.cell.front_depth_um)} and {fmt(data.cell.rear_depth_um)} µm.</p>
    <p>Fourier {data.fourier.actual_device} · {data.fourier.half_orders} orders either side of zero. FDFD {data.fdfd.actual_device} · {data.fdfd.cells_per_period} lateral cells. Differences are FDFD minus Fourier.</p>
    <label>Comparison wavelength<select value={wi} onChange={e=>setWi(+e.target.value)}>{data.samples.map((s,j)=><option key={s.wavelength_um} value={j}>{fmt(s.wavelength_um)} µm · {s.status}</option>)}</select></label>
    {wave.status!=='matched'?<p role="status">{[wave.fourier.reason&&'Fourier: '+wave.fourier.reason,wave.fdfd.reason&&'FDFD: '+wave.fdfd.reason].filter(Boolean).join(' · ')}</p>:<>
      <div className="diffraction-controls">
        <label>Compared order<select value={entry?.order??0} onChange={e=>setOrder(+e.target.value)}>{wave.orders.map(o=><option key={o.order} value={o.order}>{o.order}</option>)}</select></label>
        <label>Compared output<select value={side} onChange={e=>setSide(e.target.value as 'r'|'t')}><option value="t">Transmitted · rear face</option><option value="r">Reflected · front face</option></select></label>
      </div>
      {value&&<><p role="status">{descriptions[value.status]}</p>
        <div className="diffraction-table"><table><caption>Order {entry.order} · {side==='t'?'transmitted':'reflected'} Ey at {fmt(wave.wavelength_um)} µm</caption>
          <thead><tr><th>Method</th><th>Power</th><th>Real Ey</th><th>Imaginary Ey</th></tr></thead>
          <tbody>{(['fourier','fdfd'] as const).map(k=><tr key={k}><th>{k==='fourier'?'Fourier':'FDFD'}</th><td>{fmt(value[k]?.power)}</td><td>{fmt(value[k]?.real)}</td><td>{fmt(value[k]?.imag)}</td></tr>)}</tbody></table></div>
        <dl className="study-summary"><div><dt>Power difference</dt><dd data-pair-number="power">{fmt(value.power_delta)}</dd></div>
          <div><dt>Magnitude of complex amplitude difference</dt><dd>{fmt(value.amplitude_delta?.abs)}</dd></div>
          <div><dt>Amplitude magnitude ratio</dt><dd>{fmt(value.magnitude_ratio)}</dd></div>
          <div><dt>Signed phase difference (rad)</dt><dd data-pair-number="phase">{fmt(value.phase_delta_rad)}</dd></div>
          <div><dt>Fourier energy-balance residual</dt><dd>{fmt(wave.fourier.lossless_balance_residual)}</dd></div>
          <div><dt>FDFD energy-balance residual</dt><dd>{fmt(wave.fdfd.lossless_balance_residual)}</dd></div></dl>
      </>}
    </>}
    <p>Each method retains its native flux normalization. A single comparison measures the difference at these resolutions. Check mesh and Fourier-order convergence before assigning an accuracy limit.</p>
    <button type="button" className="studio-action" onClick={()=>download(data)}>Export comparison JSON</button>
  </section>;
}
export function DiffractionPair({id,finiteDifference,jobs}:{id:string;finiteDifference:boolean;jobs:DiffractionJob[]}){
  const [choice,setChoice]=useState(''),[manual,setManual]=useState(''),[busy,setBusy]=useState(false);
  const [result,setResult]=useState<{id:string;report?:Report;error?:string}>();
  const other=choice==='manual'?manual.trim():choice,kind=finiteDifference?'periodic-te':'periodic-fdfd';
  const available=jobs.filter(j=>j.status==='completed'&&j.id!==id&&j.config?.study_type===kind);
  const active=result?.id===other?result:undefined;
  async function compare(){
    setResult(undefined);setBusy(true);
    const query=new URLSearchParams({fourier_id:finiteDifference?other:id,fdfd_id:finiteDifference?id:other});
    try{setResult({id:other,report:await request<Report>('/api/analysis/diffraction-pair?'+query)});}
    catch(e){setResult({id:other,error:(e as Error).message});}
    finally{setBusy(false);}
  }
  return <details className="studio-queue"><summary>Compare saved diffraction runs</summary>
    <p>Choose a completed {finiteDifference?'Fourier TE':'finite-difference TE'} run of the same cell. The comparison checks the physical material profile, angle, exterior media and reference planes, then matches exact wavelengths and signed orders.</p>
    <label>Companion diffraction run<select value={choice} onChange={e=>setChoice(e.target.value)} disabled={busy}>
      <option value="">Choose a saved run…</option>
      {available.map(j=><option key={j.id} value={j.id}>{j.project?.study_id??kind} · {j.id.slice(0,12)}</option>)}
      <option value="manual">Enter a completed run ID…</option></select></label>
    {choice==='manual'&&<label>Companion run ID<input value={manual} maxLength={32} onChange={e=>setManual(e.target.value)} disabled={busy}/></label>}
    <button type="button" className="studio-action" disabled={busy||!/^[0-9a-f]{32}$/.test(other)||other===id} onClick={()=>void compare()}>{busy?'Reading saved runs…':'Compare signed orders'}</button>
    {active?.error&&<p className="studio-error" role="alert">{active.error}</p>}
    {active?.report&&<PairMeasurements key={other} data={active.report}/>}
  </details>;
}
