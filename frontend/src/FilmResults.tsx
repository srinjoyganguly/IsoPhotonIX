import {useEffect,useState} from 'react';
import {request} from './api';
import './filmResults.css';
import {FilmHeatResults,type HeatResult} from './FilmHeatResults';

type Key='R'|'T'|'A'|'r_real'|'r_imag'|'t_real'|'t_imag';
type Observable=Key|'r_phase'|'t_phase';
type Values=Record<Key,(number|null)[]>;
type Profile={z_um:number[];ex:number[];time_fs:number};
type Spectrum={wavelength_um:number[];valid_bin:boolean[];measured:Values;analytic:Values;phase_valid:{r:boolean[];t:boolean[]};
  phase_floor:number;dft_drift:number[];thresholds:{max_dft_change:number;min_reference_power_fraction:number};phase_convention:string;
  metadata:{face_z_um:number[];source_z_um:number;monitors_z_um:number[];actual_device:string};field_profile?:Profile;heat_flow?:HeatResult};
const choices:[Observable,string][]=[['R','Reflectance R'],['T','Transmittance T'],['A','Absorptance A'],['r_real','Re(r)'],['r_imag','Im(r)'],['t_real','Re(t)'],['t_imag','Im(t)'],['r_phase','Reflection phase (rad)'],['t_phase','Transmission phase (rad)']];
const fmt=(v:number|null|undefined)=>v==null?'—':String(Number(v.toPrecision(7)));
function sample(data:Spectrum,kind:'measured'|'analytic',metric:Observable,i:number) {
  if(kind==='measured'&&!data.valid_bin[i])return null;
  if(metric==='r_phase'||metric==='t_phase'){
    const v=metric==='r_phase'?'r':'t';
    if(!data.phase_valid[v][i])return null;
    const re=data[kind][v+'_real' as Key][i],im=data[kind][v+'_imag' as Key][i];
    return re==null||im==null?null:Math.atan2(im,re);
  }
  return data[kind][metric][i];
}
function path(values:(number|null)[],x:(i:number)=>number,y:(v:number)=>number) {
  let open=false;
  return values.map((v,i)=>{if(v===null){open=false;return '';}const p=(open?'L':'M')+x(i)+' '+y(v);open=true;return p;}).join(' ');
}
function ProfilePlot({field}:{field:Profile}) {
  const [i,setI]=useState(Math.floor(field.z_um.length/2));
  const z=field.z_um,ex=field.ex;
  const peak=Math.max(...ex.map(Math.abs))||1;
  const x=(j:number)=>45+557*(z[j]-z[0])/(z[z.length-1]-z[0]),y=(v:number)=>80-62*v/peak;
  return <details><summary>Stored final Ex field along z</summary>
    <p>Final native electric field at {fmt(field.time_fs)} fs · arbitrary source units</p>
    <svg viewBox="0 0 625 170" className="film-measured-plot" role="img" aria-label="Stored electrical field profile on the native z grid">
      <path className="axis" d="M45 80H602"/><path className="measured" d={path(ex,x,y)}/><circle cx={x(i)} cy={y(ex[i])} r="3.5"/>
      <text x="45" y="159">{fmt(z[0])}</text><text x="325" y="159" textAnchor="middle">z (µm)</text><text x="602" y="159" textAnchor="end">{fmt(z.at(-1))}</text>
    </svg>
    <label>Field sample<input type="range" aria-label="Final field sample" min="0" max={z.length-1} value={i} onChange={e=>setI(Number(e.target.value))}/></label>
    <p>z = {fmt(z[i])} µm · Ex = {fmt(ex[i])}</p>
  </details>;
}
export function FilmResults({id}:{id:string}) {
  const [data,setData]=useState<Spectrum>(),[error,setError]=useState(''),[retry,setRetry]=useState(0);
  const [metric,setMetric]=useState<Observable>('R'),[index,setIndex]=useState(0);
  useEffect(()=>{let active=true;setData(undefined);setError('');
    request<Spectrum>('/api/jobs/'+id+'/causal-film').then(r=>{if(active){setIndex(Math.floor(r.wavelength_um.length/2));setData(r);}}).catch(e=>{if(active)setError(e.message);});
    return()=>{active=false;};
  },[id,retry]);
  if(error)return <p className="studio-error" role="alert">{error} <button onClick={()=>setRetry(n=>n+1)}>Retry spectrum</button></p>;
  if(!data)return <p role="status">Reading measured film fields and the analytic reference…</p>;
  const wave=data.wavelength_um,measured=wave.map((_,i)=>sample(data,'measured',metric,i)),reference=wave.map((_,i)=>sample(data,'analytic',metric,i));
  const phase=metric.endsWith('_phase');
  const values=[...measured,...reference].filter((v):v is number=>v!==null);
  const lo=phase?-Math.PI:Math.min(0,...values),hi=phase?Math.PI:Math.max(.001,...values);
  const x=(i:number)=>55+540*(wave[i]-wave[0])/(wave.at(-1)!-wave[0]), y=(v:number)=>15+135*(hi-v)/(hi-lo);
  const m=sample(data,'measured',metric,index),a=sample(data,'analytic',metric,index);
  function residual(m:number|null,a:number|null) {
    if(m===null||a===null)return null;
    return phase?Math.atan2(Math.sin(m-a),Math.cos(m-a)):m-a;
  }
  const difference=residual(m,a);
  const residuals=measured.map((v,i)=>residual(v,reference[i])).filter((v):v is number=>v!==null);
  const worst=residuals.length?Math.max(...residuals.map(Math.abs)):null;
  return <section className="film-measured-result" aria-label="Measured and analytic film response"><h3>Film spectrum</h3>
    <p>{data.valid_bin.filter(Boolean).length} / {wave.length} time-stable samples · {data.metadata.actual_device} · normal incidence in vacuum</p>
    <p>Source z = {data.metadata.source_z_um} µm · probe planes z = {data.metadata.monitors_z_um.join(', ')} µm · film faces z = {data.metadata.face_z_um.join(', ')} µm</p>
    <div className="circuit-fields"><label>Film observable<select value={metric} onChange={e=>setMetric(e.target.value as Observable)}>{choices.map(([k,l])=><option key={k} value={k}>{l}</option>)}</select></label>
      <label>Film wavelength<select value={index} onChange={e=>setIndex(Number(e.target.value))}>{wave.map((w,i)=><option key={i} value={i}>{fmt(w)} µm · {data.valid_bin[i]?'time-stable':'masked'}</option>)}</select></label></div>
    <svg viewBox="0 0 620 188" className="film-measured-plot" role="img" aria-label="Measured Meep samples and analytic uniform-film solution">
      {[0,.5,1].map(t=><g key={t}><path className="axis" d={'M55 '+y(lo+t*(hi-lo))+'H595'}/><text x="51" y={y(lo+t*(hi-lo))+4} textAnchor="end">{fmt(lo+t*(hi-lo))}</text></g>)}
      {!phase&&<path className="reference" d={path(reference,x,y)}/>}
      {reference.map((v,i)=>v===null?null:<path className="ref-point" key={i} data-bin={i} data-value={v} d={'M'+(x(i)-3)+' '+y(v)+'h6'}/>)}
      {measured.map((v,i)=>v===null?null:<circle key={i} data-bin={i} data-value={v} cx={x(i)} cy={y(v)} r={index===i?4.5:2.8}/>)}
      <text x="55" y="177">{fmt(wave[0])}</text><text x="325" y="179" textAnchor="middle">Vacuum wavelength (µm)</text><text x="595" y="177" textAnchor="end">{fmt(wave.at(-1))}</text>
    </svg>
    <div className="film-measured-legend"><span>● Meep acquisition</span><span>┄ Analytic slab</span></div>
    <dl className="study-summary"><div><dt>Selected measured value</dt><dd>{fmt(m)}</dd></div><div><dt>Analytic value</dt><dd>{fmt(a)}</dd></div>
      <div><dt>{phase?'Circular phase residual':'Measured minus analytic'}</dt><dd>{fmt(difference)}</dd></div><div><dt>Largest absolute residual in band</dt><dd>{fmt(worst)}</dd></div><div><dt>Relative DFT drift</dt><dd>{fmt(data.dft_drift[index])}</dd></div></dl>
    <div className="film-values"><table><caption>Face-referenced amplitudes at {fmt(wave[index])} µm</caption><thead><tr><th>Observable</th><th>Meep</th><th>Analytic</th></tr></thead>
      <tbody>{choices.map(([k,l])=><tr key={k} data-observable={k}><th>{l}</th>
        {(['measured','analytic'] as const).map(which=>{const v=sample(data,which,k,index);return <td key={which}>{v===null&&k.endsWith('_phase')?'Unresolved':fmt(v)}</td>;})}</tr>)}</tbody></table></div>
    <p className="studio-muted">{data.phase_convention}. The phase comparison is masked below amplitude {data.phase_floor}. A measured bin requires positive reference flux, reference power above {data.thresholds.min_reference_power_fraction} of peak and relative DFT drift ≤ {data.thresholds.max_dft_change}. The residual reports agreement with the analytic solution.</p>
    {data.heat_flow&&<FilmHeatResults data={data.heat_flow}/>}
    {data.field_profile&&<ProfilePlot field={data.field_profile}/>}
    <button className="studio-action" onClick={()=>{const a=document.createElement('a'),url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)+'\n'],{type:'application/json'}));
      a.href=url;a.download='film-spectrum-'+id.slice(0,8)+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}}>Export film spectrum JSON</button>
  </section>;
}
