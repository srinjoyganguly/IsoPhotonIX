import {useEffect,useId,useState} from 'react';
import {request} from './api';

type Run={id:string; label:string; steps:number; simulated_time_fs:number; accepted:number; values:(number|null)[]};
type Spectrum={port:string; observable:string; wavelength_nm:number[]; runs:Run[]};
const colors=['#355fa1','#ab641c','#7c5294','#007b74'];
const label:Record<string,string>={drop:'Drop',through:'Through',reflection:'Return',add_side:'Add'};

function nearest(wavelengths:number[],target:number){
  return wavelengths.reduce((index,wave,i)=>Math.abs(wave-target)<Math.abs(wavelengths[index]-target)?i:index,0);
}

export function RingSpectra({selected,filedNm,filedPower}:{selected:string;filedNm:number;filedPower:number}){
  const [port,setPort]=useState('drop'),[observable,setObservable]=useState('power'),[central,setCentral]=useState(true);
  const [wavelength,setWavelength]=useState(filedNm),[data,setData]=useState<Spectrum|null>(null),[error,setError]=useState('');
  const clip=useId();
  useEffect(()=>{
    let live=true;
    setError('');
    request<Spectrum>('/api/calibrations/ring-refinement/spectrum?port='+port+'&observable='+observable)
      .then(r=>{if(live)setData(r);}).catch(e=>{if(live)setError(e.message);});
    return ()=>{live=false;};
  },[port,observable]);
  const current=data?.port===port&&data.observable===observable?data:null;
  const waves=current?.wavelength_nm??[];
  const min=central?1538:1500,max=central?1560:1600;
  const first=nearest(waves,min),last=nearest(waves,max),index=nearest(waves,Math.max(min,Math.min(max,wavelength)));
  const power=observable==='power',vendor=power&&port==='drop';
  const values=current?.runs.flatMap(r=>r.values.slice(first,last+1).filter((v):v is number=>v!==null))??[];
  const low=power?0:-Math.PI,high=power?Math.max(.001,vendor?filedPower:0,...values)*1.09:Math.PI;
  const x=(nm:number)=>48+566*(nm-min)/(max-min),y=(v:number)=>175-155*(v-low)/(high-low);
  function line(run:Run){
    let previous:number|null=null;
    return run.values.slice(first,last+1).map((value,j)=>{
      if(value===null){previous=null;return '';}
      const start=previous===null||(!power&&Math.abs(value-previous)>Math.PI);
      previous=value;
      return (start?'M':'L')+x(waves[first+j]).toFixed(2)+' '+y(value).toFixed(2)+(start?'l.01 0':'');
    }).join(' ');
  }
  return <section aria-label="Native four-port ring spectra">
    <h4>Native four-port spectra</h4>
    <div className="field-grid">
      <label>Spectral port<select value={port} onChange={e=>setPort(e.target.value)}>{Object.entries(label).map(([k,n])=><option key={k} value={k}>{n}</option>)}</select></label>
      <label>Quantity<select value={observable} onChange={e=>setObservable(e.target.value)}><option value="power">Power fraction</option><option value="phase">Common-plane phase (rad)</option></select></label>
      <label>Wavelength range<select value={central?'central':'full'} onChange={e=>setCentral(e.target.value==='central')}><option value="central">Central resonance</option><option value="full">Full spectrum</option></select></label>
    </div>
    {error?<p role="alert">{error}</p>:!current?<p>Loading measured curves…</p>:<>
      <svg viewBox="0 0 640 211" style={{display:'block',width:'100%',background:'#fff',borderRadius:4}}
        role="img" aria-label={label[port]+' '+(power?'power fraction':'phase in radians')+' measured across four ring runs'}>
        <defs><clipPath id={clip}><rect x="47" y="19" width="568" height="157"/></clipPath></defs>
        {[0,.5,1].map(f=>{const value=low+f*(high-low);return <g key={f}><path d={'M48 '+y(value)+' H614'} stroke="#d8e1e6"/>
          <text x="43" y={y(value)+4} textAnchor="end" fill="#334859" fontSize="11">{value.toFixed(power?2:1)}</text></g>;})}
        {[min,(min+max)/2,max].map(n=><text key={n} x={x(n)} y="192" fill="#334859" textAnchor="middle" fontSize="11">{n}</text>)}
        <text x="332" y="207" textAnchor="middle" fill="#263c48" fontSize="11">Vacuum wavelength (nm)</text>
        <g clipPath={'url(#'+clip+')'}>
          {current.runs.map((r,i)=><path key={r.id} data-run={r.id} d={line(r)} fill="none" stroke={colors[i]} strokeWidth={r.id===selected?2.4:1.35}
            strokeDasharray={r.id==='r24-long'?'5 2':undefined} strokeLinecap="round"/>)}
          <line x1={x(waves[index])} x2={x(waves[index])} y1="20" y2="175" stroke="#54636a" strokeDasharray="2 3"/>
          {vendor&&<path d={'M'+(x(filedNm)-4)+' '+y(filedPower)+'l4 -4 4 4 -4 4z'} fill="#161d22" data-vendor="filed"/>}
        </g>
      </svg>
      {vendor&&<p>◆ Published Lumerical drop power {filedPower.toFixed(5)} at {filedNm.toFixed(6)} nm.</p>}
      <label>Inspect wavelength<input type="range" min={first} max={last} step="1" value={index}
        onChange={e=>setWavelength(waves[Number(e.target.value)])}/></label>
      <button type="button" className="studio-action" onClick={()=>setWavelength(filedNm)}>Inspect filed wavelength</button>
      <table aria-label="Measured values at the inspected wavelength"><caption>{waves[index].toFixed(6)} nm · {power?'Power fraction':'Phase (rad)'}</caption>
        <thead><tr><th>Run</th><th>Duration (ps)</th><th>Measured</th><th>Accepted bins</th></tr></thead>
        <tbody>{current.runs.map((r,i)=><tr key={r.id}><th><span style={{color:colors[i]}} aria-hidden="true">● </span>{r.label}</th>
          <td>{(r.simulated_time_fs/1000).toFixed(3)}</td><td>{r.values[index]===null?'Masked':r.values[index]!.toPrecision(6)}</td><td>{r.accepted}/{waves.length}</td></tr>)}</tbody>
      </table>
      <p>Gaps follow the recorded {power?'power-stability':'phase and signal-floor'} mask. Phases use the common ±3.85 µm port planes.</p>
    </>}
  </section>;
}
