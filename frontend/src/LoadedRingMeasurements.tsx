import {useEffect,useState} from 'react';
import {request} from './api';
import {RingSpectra} from './RingSpectra';

type Peak={wavelength_nm:number;drop_power:number;stable:boolean;window_power_span:number};
type Row={id:string;label:string;peaks:Peak[];source_url:string;central_error_nm:number;central_drop_error:number;
  vendor_selected_bin_nm:number;vendor_selected_bin_native_power:number[];structural_gate:boolean|null;duration_holdout:boolean|null;
  independent_refinement?:{local_r24_to_r28:boolean;extrapolation:boolean;central_wavelength_change_nm:number;central_power_change:number};
  clock:{device_kind:string;cells:number;steps:number;cuda_event_elapsed_seconds:number;compile_seconds:number};
  field_and_two_references_cuda_seconds:number;commercial_phase:Record<string,{eligible:number;within_0p10:number}>};
type Catalog={rows:Row[];channel_order:string[];common_planes_x_um:number[];note:string;
  lumerical:{wavelength_nm:number;drop_power:number};tidy3d:{source_url:string;central_difference_nm:number;stable_bins:number;total_bins:number}};
const units=(n:number)=>n.toLocaleString('en-GB');
const signed=(n:number,digits:number)=>(n>=0?'+':'')+n.toFixed(digits);
const portNames:Record<string,string>={reflection:'Return',through:'Through',drop:'Drop',add_side:'Add'};

export function LoadedRingMeasurements(){
  const [catalog,setCatalog]=useState<Catalog|null>(null),[error,setError]=useState(''),[id,setId]=useState('');
  useEffect(()=>{
    let live=true;
    request<Catalog>('/api/calibrations/ring-refinement').then(v=>{if(live){setCatalog(v);setId(v.rows[v.rows.length-1].id);}})
      .catch(e=>{if(live)setError(e.message);});
    return ()=>{live=false;};
  },[]);
  if(error)return <p role="alert">{error}</p>;
  if(!catalog)return <p>Loading ring measurements…</p>;
  const data=catalog.rows.find(r=>r.id===id);
  if(!data)return null;
  return <section aria-label="Finite-height ring mesh comparison">
    <h3>Finite-height ring mesh comparison</h3>
    <p>The published Lumerical central drop peak is {catalog.lumerical.drop_power.toFixed(5)} at {catalog.lumerical.wavelength_nm.toFixed(3)} nm.</p>
    <label>Measured GPU run <select value={id} onChange={e=>setId(e.target.value)}>
      {catalog.rows.map(r=><option key={r.id} value={r.id}>{r.label}</option>)}</select></label>
    <table><thead><tr><th>Resonance</th><th>Measured wavelength</th><th>Drop power</th><th>Time-window power span</th><th>Time check</th></tr></thead>
      <tbody>{data.peaks.map((p,i)=><tr key={i}><th>{['Blue','Central','Red'][i]}</th><td>{p.wavelength_nm.toFixed(2)} nm</td>
        <td>{p.drop_power.toFixed(5)}</td><td>{p.window_power_span.toFixed(5)}</td><td>{p.stable?'Passed':'Open'}</td></tr>)}</tbody></table>
    <p>Central wavelength difference {signed(data.central_error_nm,3)} nm. Own-peak drop-power difference {signed(data.central_drop_error,5)}.
      {' '}At the filed wavelength, measured drop power is {data.vendor_selected_bin_native_power[2].toFixed(5)}.</p>
    <p>{data.structural_gate!==null&&<>Curved-wall remedy at this mesh <strong>{data.structural_gate?'passed':'failed'}</strong>.</>}
      {data.independent_refinement&&<>Independent 24-to-28 mesh check <strong>{data.independent_refinement.local_r24_to_r28?'passed':'failed'}</strong>.
        {' '}Central wavelength changed by {signed(data.independent_refinement.central_wavelength_change_nm,3)} nm and drop power by {signed(data.independent_refinement.central_power_change,5)}.
        {' '}Three-mesh extrapolation <strong>{data.independent_refinement.extrapolation?'passed':'failed'}</strong>.</>}
      {data.duration_holdout!==null&&<> Double-duration check <strong>{data.duration_holdout?'passed':'failed'}</strong>.</>}</p>
    <details><summary>Commercial phase comparison and GPU time</summary>
      <p>Native spectra share X reference planes at {catalog.common_planes_x_um.join(', ')} µm. The commercial phase checks use the filed port planes and the fixed modal basis.</p>
      <table><thead><tr><th>Port</th><th>Eligible phase samples</th><th>Within 0.10 rad</th></tr></thead>
        <tbody>{catalog.channel_order.map(ch=><tr key={ch}><th>{portNames[ch]}</th><td>{data.commercial_phase[ch].eligible}</td>
          <td>{data.commercial_phase[ch].within_0p10}</td></tr>)}</tbody></table>
      <p>{data.clock.device_kind} · {units(data.clock.cells)} cells · {units(data.clock.steps)} Maxwell steps.
        {' '}Device CUDA elapsed {data.clock.cuda_event_elapsed_seconds.toFixed(2)} s. Compile time {data.clock.compile_seconds.toFixed(2)} s.
        {' '}Device and both reference runs used {data.field_and_two_references_cuda_seconds.toFixed(2)} CUDA seconds.</p>
      <a href={data.source_url} target="_blank" rel="noreferrer">Full native measurement receipt</a>
    </details>
    <RingSpectra selected={id} filedNm={catalog.lumerical.wavelength_nm} filedPower={catalog.lumerical.drop_power}/>
    <p>{catalog.note} Its central wavelength difference was {signed(catalog.tidy3d.central_difference_nm,2)} nm,
      with {catalog.tidy3d.stable_bins}/{catalog.tidy3d.total_bins} stable bins. <a href={catalog.tidy3d.source_url} target="_blank" rel="noreferrer">Tidy3D reference</a></p>
  </section>;
}
