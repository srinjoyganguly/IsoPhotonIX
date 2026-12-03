import {useEffect,useRef,useState} from 'react';
import {request} from './api';
import type {PowerTrace} from './ResonanceAction';
import {ResonancePlot,type Feature} from './ResonancePlot';
import './resonance.css';

type Option={id:string;label:string;channels:string[];sample_count:number};
type Job={id:string;status:string;config?:{study_type?:string;solver?:string;device?:string}};
type Report={kind:'peak'|'dip';sample_count:number;valid_samples:number;rejected_samples:number;unverified_samples:number;native_spacing_nm:number[];features:Feature[]};
type Loaded={spectrum:PowerTrace;inspection:Report;input:PowerTrace};
const api='/api/analysis/resonances';
const explain:Record<string,string>={
  edge:'The band or a rejected bin cuts off one side.', coarse:'Too few native wavelength spacings across the line.',
  weak:'Prominence is below 0.01 in normalized power.', plateau:'Several samples share the extremum.',
  'mask-boundary':'A rejected bin truncates the baseline.', 'unverified-bins':'The source did not qualify every sample between the two baselines.',
  'asymmetric-baseline':'The side baselines differ by more than 25% of the prominence.',
  overlap:'Nearby features overlap or have a shallow separating valley.', 'numerical-resolution':'The input precision cannot separate the two crossings.',
};
const num=(v:number,n=5)=>Number(v.toPrecision(n)).toString();
function save(blob:Blob,name:string){
  const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1200);
}
function json(value:unknown,name:string){save(new Blob([JSON.stringify(value,null,2)+'\n'],{type:'application/json'}),name);}

export function ResonanceInspector({trace,jobId,onClose}:{trace?:PowerTrace;jobId?:string;onClose:()=>void}){
  const dialog=useRef<HTMLDialogElement>(null);
  const [source,setSource]=useState(trace?'current':jobId?'job':'recorded'),[kind,setKind]=useState<'peak'|'dip'>('peak');
  const [catalog,setCatalog]=useState<Option[]>([]),[catalogError,setCatalogError]=useState(''),[caseId,setCase]=useState('ansys-r20-dense');
  const [channel,setChannel]=useState(jobId?'S21':'drop'),[jobs,setJobs]=useState<Job[]>([]),[jobsError,setJobsError]=useState('');
  const [job,setJob]=useState(jobId??''),[file,setFile]=useState<File>(),[loaded,setLoaded]=useState<Loaded>(),[i,setI]=useState(0);
  const [busy,setBusy]=useState(false),[error,setError]=useState('');
  const chosen=catalog.find(c=>c.id===caseId);
  const channels=source==='recorded'?(chosen?.channels??[]):['S21','S11','S12','S22'];
  const clear=()=>{setLoaded(undefined);setError('');};
  useEffect(()=>{
    const d=dialog.current;d?.showModal();let live=true;
    request<Option[]>(api+'/recorded').then(rows=>{if(live)setCatalog(rows);}).catch(e=>{if(live)setCatalogError(e.message);});
    request<Job[]>('/api/jobs').then(rows=>{if(live)setJobs(rows.filter(r=>r.status==='completed'&&r.config?.study_type==='waveguide-ports-3d'));}).catch(e=>{if(live)setJobsError(e.message);});
    return ()=>{live=false;d?.close();};
  },[]);
  const allowed=source==='current'?!!trace:source==='file'?!!file:source==='job'?!!job:!!chosen;
  async function inspect(){
    clear();setBusy(true);
    try{
      let input:PowerTrace;
      if(source==='file'){
        if(!file||file.size>4*1024*1024)throw Error('Select a spectrum JSON under 4 MiB.');
        input=JSON.parse(await file.text());
      }else if(source==='current'&&trace)input=trace;
      else input=await request<PowerTrace>(api+(source==='job'?'/jobs/'+encodeURIComponent(job):'/recorded/'+encodeURIComponent(caseId))+'?channel='+encodeURIComponent(channel));
      const r=await request<Omit<Loaded,'input'>>(api+'/inspect?kind='+kind,input);
      const strong=r.inspection.features.reduce((best,item,idx,items)=>{
        const score=(f:Feature)=> f.prominence??-1;
        return score(item)>score(items[best]) ? idx:best;
      },0);
      setI(strong);setLoaded({...r,input});
    }catch(e){setError((e as Error).message);}finally{setBusy(false);}
  }
  async function exportCode(){
    if(!loaded)return;
    setBusy(true);setError('');
    try{
      const response=await fetch(api+'/export?kind='+kind,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(loaded.input)});
      if(!response.ok)throw Error((await response.json()).detail??'Export failed.');
      save(await response.blob(),'spectral-inspection.zip');
    }catch(e){setError((e as Error).message);}finally{setBusy(false);}
  }
  const report=loaded?.inspection, f=report?.features[i], width=f?.width;
  return <dialog className="resonance-dialog" ref={dialog} aria-labelledby="resonance-title" onCancel={e=>{e.preventDefault();onClose();}}>
    <header><h2 id="resonance-title">Inspect spectral resonances</h2><button className="studio-action" onClick={onClose}>Close</button></header>
    <fieldset disabled={busy}><legend>Measured power</legend>
      <label>Source<select value={source} onChange={e=>{const next=e.target.value;setSource(next);setChannel(next==='job'?'S21':chosen?.channels[0]??'drop');clear();}}>
        {trace&&<option value="current">Current measured channel</option>}<option value="recorded">Recorded ring simulation</option><option value="job">Saved two-port simulation</option><option value="file">Spectrum JSON file</option>
      </select></label>
      {source==='recorded'&&<label>Ring measurement<select value={caseId} onChange={e=>{setCase(e.target.value);setChannel(catalog.find(c=>c.id===e.target.value)?.channels[0]??'drop');clear();}}>{catalog.map(r=><option key={r.id} value={r.id}>{r.label}</option>)}</select></label>}
      {source==='recorded'&&catalogError&&<p role="alert">{catalogError}</p>}
      {source==='job'&&<label>Completed modal run<select value={job} onChange={e=>{setJob(e.target.value);clear();}}><option value="">Choose a saved run…</option>{jobId&&!jobs.some(j=>j.id===jobId)&&<option value={jobId}>{jobId}</option>}{jobs.map(r=><option value={r.id} key={r.id}>{r.id.slice(0,12)} · {r.config?.solver}/{r.config?.device}</option>)}</select></label>}
      {source==='job'&&jobsError&&<p role="alert">{jobsError}</p>}
      {source==='file'&&<label>Spectrum file<input type="file" accept="application/json,.json" onChange={e=>{setFile(e.target.files?.[0]);clear();}}/></label>}
      {(source==='recorded'||source==='job')&&<label>Power channel<select value={channel} onChange={e=>{setChannel(e.target.value);clear();}}>{channels.map(c=><option key={c}>{c}</option>)}</select></label>}
      <label>Extremum<select value={kind} onChange={e=>{setKind(e.target.value as 'peak'|'dip');clear();}}><option value="peak">Peak</option><option value="dip">Dip</option></select></label>
      <button className="studio-action primary" disabled={!allowed} onClick={()=>void inspect()}>Inspect measured samples</button>
    </fieldset>
    {busy&&<p role="status">Reading measured samples…</p>}{error&&<p className="studio-error" role="alert">{error}</p>}
    {loaded&&report&&<section aria-label="Resonance measurement"><h3>{loaded.spectrum.source.label}</h3>
      <p>{loaded.spectrum.source.channel} · {report.sample_count} native samples · {report.valid_samples} qualified · {report.unverified_samples} unverified · {report.rejected_samples} rejected.</p>
      <p>Native wavelength spacing {num(report.native_spacing_nm[0])}–{num(report.native_spacing_nm[2])} nm.</p>
      {report.features.length>0?<label>Measured feature<select value={i} onChange={e=>setI(Number(e.target.value))}>{report.features.map((a,j)=><option key={a.index} value={j}>{(a.wavelength_um*1000).toFixed(4)} nm · {a.qualified_q===null?'unresolved':'qualified'}</option>)}</select></label>:<p>No sampled {kind} in the available contiguous intervals.</p>}
      <ResonancePlot trace={loaded.spectrum} feature={f}/>
      {f&&<><dl><dt>Sampled {kind}</dt><dd>{num(f.wavelength_um*1000,8)} nm · power {num(f.power,7)}</dd>
        <dt>Prominence</dt><dd>{f.prominence!==null?num(f.prominence,7):'One-sided'}</dd>
        <dt>Half-prominence width</dt><dd>{width?num(width.wavelength_nm)+' nm · '+num(width.frequency_thz)+' THz':'No two-sided bracket'}</dd>
        <dt>Sampling-qualified spectral Q</dt><dd data-testid="qualified-q">{f.qualified_q!==null?num(f.qualified_q,7):'Withheld'}</dd></dl>
        {f.flags.length>0&&<ul className="resonance-flags">{f.flags.map(reason=><li key={reason}>{explain[reason]??reason}</li>)}</ul>}
        {width&&<details><summary>Measured crossing brackets</summary><p>At normalized power {num(width.level)}, the left crossing is bracketed by {width.left.bracket_um.map(v=>num(v*1000,9)).join('–')} nm and the right by {width.right.bracket_um.map(v=>num(v*1000,9)).join('–')} nm.</p><p>Native brackets allow a width of {width.bracket_width_nm.map(v=>num(v,6)).join('–')} nm. The estimated width spans {num(width.spacings,4)} maximum local sample spacings.</p></details>}</>}
      <details><summary>Measurement method and source</summary><p>The center is a recorded sample. Only the two half-prominence crossings use linear interpolation between neighboring wavelengths. Spectral Q divides sampled center frequency by frequency width. It characterizes an isolated, sufficiently sampled power line against its measured background. Frequency samples evaluated from one finite observation window can be much closer than its Fourier resolution. Time-domain poles, lifetime and loss require separate evidence.</p>
        <p>Eligibility requires prominence ≥0.01, at least four maximum local spacings across the width and 1.5 on each side, comparable side baselines, isolated extrema and source-qualified samples between both bases. Features wholly hidden between samples cannot be detected.</p>
        <dl>{Object.entries(loaded.spectrum.source).filter(([key])=>key!=='label').map(([key,v])=><div key={key}><dt>{key}</dt><dd>{v}</dd></div>)}</dl></details>
      <div className="resonance-actions"><button className="studio-action" onClick={()=>json(loaded.input,'measured-power.json')}>Save measured samples</button><button className="studio-action" onClick={()=>json(report,'resonance-measurement.json')}>Save inspection</button><button className="studio-action" disabled={busy} onClick={()=>void exportCode()}>Export Python + notebook</button></div>
    </section>}
  </dialog>;
}
