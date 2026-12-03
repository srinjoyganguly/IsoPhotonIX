import {useState} from 'react';
import {request} from './api';

type Ellipse={normalized_stokes:number[];poincare_radius:number;signed_minor_major:number;ellipticity_angle_deg:number;
  major_axis_azimuth_deg:number|null;phasor_real:number[];phasor_imag:number[]};
type Report={status:'qualified'|'inconclusive';plane:string;normal:string;axes:string[];failed_gates:string[];
  convention:string;ellipse:Ellipse|null;diagnostics:Record<string,number>;sample_count:number;sampled_window_fs:number[]|null};
const descriptions:Record<string,string>={time_window_too_short:'Fewer than four measured cycles',undersampled_waveform:'Fewer than eight samples per cycle',
  unresolved_harmonic_basis:'Unresolved harmonic fit',unresolved_projected_harmonic:'Weak projected harmonic',nonharmonic_residual:'Field contains unresolved transient or other frequencies',phasor_drift:'Amplitude or phase changed between the two halves'};
const fmt=(v:number)=>String(Number(v.toPrecision(6)));

export function ProbePolarization({job,times,wavelength}:{job:string;times:number[];wavelength:number}){
  const [plane,setPlane]=useState('xy');
  const [start,setStart]=useState(String(Math.max(times[0],times[times.length-1]-5*wavelength/.299792458)));
  const [stop,setStop]=useState(String(times[times.length-1]));
  const [data,setData]=useState<Report>(),[error,setError]=useState(''),[busy,setBusy]=useState(false);
  const params=new URLSearchParams({plane,start_fs:start,stop_fs:stop}).toString();
  const url='/api/jobs/'+job+'/layout-probe/polarization';
  function change(setter:(v:string)=>void,value:string){setter(value);setData(undefined);setError('');}
  async function calculate(){
    setBusy(true);setError('');setData(undefined);
    try{setData(await request<Report>(url+'?'+params));}catch(e){setError((e as Error).message);}
    finally{setBusy(false);}
  }
  const e=data?.ellipse;
  const plot=e?Array.from({length:97},(_,i)=>{
    const phi=2*Math.PI*i/96;
    return e.phasor_real.map((v,j)=>v*Math.cos(phi)+e.phasor_imag[j]*Math.sin(phi));
  }):[];
  const scale=Math.max(1e-50,...plot.map(v=>Math.hypot(...v)));
  const xy=(v:number[])=>[150+86*v[0]/scale,100-86*v[1]/scale];
  const path=plot.map((v,i)=>(i?'L':'M')+xy(v).join(',')).join(' ');
  function exportJson(){
    if(!data)return;
    const href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)+'\n'],{type:'application/json'}));
    const a=document.createElement('a');a.href=href;a.download='point-polarization-'+job.slice(0,8)+'.json';a.click();
    setTimeout(()=>URL.revokeObjectURL(href),1000);
  }
  return <section aria-label="Local polarization ellipse" className="probe-polarization">
    <h3>Local polarization ellipse</h3>
    <p>Fit the coherent field at the source frequency over a measured time window. The result describes this point and projection.</p>
    <div className="field-grid">
      <label>Projection plane<select value={plane} disabled={busy} onChange={event=>change(setPlane,event.target.value)}>
        <option value="xy">Ex, Ey · normal +z</option><option value="xz">Ex, Ez · normal −y</option><option value="yz">Ey, Ez · normal +x</option>
      </select></label>
      <label>Window start (fs)<input type="number" step="any" disabled={busy} value={start} onChange={event=>change(setStart,event.target.value)}/></label>
      <label>Window stop (fs)<input type="number" step="any" disabled={busy} value={stop} onChange={event=>change(setStop,event.target.value)}/></label>
    </div>
    <button type="button" className="studio-action" disabled={busy||!start.trim()||!stop.trim()} onClick={calculate}>{busy?'Fitting measured fields…':'Fit polarization ellipse'}</button>
    {error&&<p role="alert">{error}</p>}
    {data&&<div aria-live="polite"><h4>{data.status==='qualified'?'Qualified harmonic ellipse':'Inconclusive harmonic fit'}</h4>
      <p>{data.sample_count} measured samples{data.sampled_window_fs?' from '+data.sampled_window_fs.map(fmt).join(' to ')+' fs':''}.
        {data.failed_gates.length>0?' '+data.failed_gates.map(g=>descriptions[g]||g).join('. ')+'.':''}</p>
      {data.diagnostics.relative_fit_residual!==undefined&&<p>Relative residual {fmt(100*data.diagnostics.relative_fit_residual)}% · half-window phasor drift {fmt(100*data.diagnostics.relative_half_window_phasor_drift)}%. Each limit is 5%.</p>}
      {e&&<><svg viewBox="0 0 300 208" role="img" aria-label="Coherent projected electric-field ellipse">
        <path className="axis" d="M52 100H248M150 7V193"/><path className="trace" d={path}/>
        <circle cx={xy(plot[0])[0]} cy={xy(plot[0])[1]} r="2.8"/><text x="248" y="115">{data.axes[0]}</text><text x="157" y="15">{data.axes[1]}</text>
      </svg><p>The dot marks the first sampled time. Positive S₃ rotates from {data.axes[0]} toward {data.axes[1]} when viewed from {data.normal}.</p>
      <dl className="study-summary"><div><dt>Normalized Stokes (S₁, S₂, S₃)</dt><dd data-normalized-stokes={e.normalized_stokes.join(',')}>{e.normalized_stokes.map(fmt).join(', ')}</dd></div>
        <div><dt>Signed minor / major</dt><dd data-signed-ellipticity={e.signed_minor_major}>{fmt(e.signed_minor_major)}</dd></div>
        <div><dt>Major-axis azimuth</dt><dd>{e.major_axis_azimuth_deg===null?'Unresolved near circularity':fmt(e.major_axis_azimuth_deg)+'°'}</dd></div></dl></>}
      <div className="studio-actions"><button type="button" className="studio-action" onClick={exportJson}>Export polarization JSON</button>
        <a className="studio-action" href={url+'/export?'+params} download>Download polarization Python + notebook</a></div>
    </div>}
  </section>;
}
