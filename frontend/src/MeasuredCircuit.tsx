import {HierarchicalCircuit} from './HierarchicalCircuit';
import {useEffect,useRef,useState} from 'react';
import {request} from './api';
import {CircuitResults} from './CircuitResults';
import {downloadCircuit,jsonFile,saveCircuitJson,type Circuit,type CircuitResult,type CompactModel} from './circuitModel';
import './measuredCircuit.css';

type Job={id:string;status:string;config?:{study_type?:string;solver?:string;device?:string}};
type Loaded={model:CompactModel;label:string};
type ModelProps={position:'A'|'B';jobs:Job[];value?:Loaded;onChange:(v?:Loaded)=>void;disabled:boolean};

function readableModel(raw:unknown):CompactModel {
  const m=raw as CompactModel;
  if(m?.schema!=='isophotonix-compact-model' || m.schema_version!==1 || typeof m.name!=='string'
    || !Array.isArray(m.ports) || m.ports.length!==2 || !m.ports.every(p=>typeof p.name==='string'&&typeof p.outward==='string'&&Number.isFinite(p.reference_plane_um))
    || !Array.isArray(m.wavelength_um) || !m.wavelength_um.length || !m.wavelength_um.every(Number.isFinite)
    || !Array.isArray(m.valid_bin) || m.valid_bin.length!==m.wavelength_um.length || typeof m.basis_id!=='string') {
    throw Error('Choose a portable finite-height two-port compact model. The solver checks its measured matrix and port basis before solving.');
  }
  return m;
}
function ModelSource({position,jobs,value,onChange,disabled}:ModelProps) {
  const [id,setId]=useState(''),[error,setError]=useState(''),[busy,setBusy]=useState(false);
  async function load(get:()=>Promise<unknown>,label:string) {
    setError('');setBusy(true);onChange(undefined);
    try {onChange({model:readableModel(await get()),label});} catch(e){setError((e as Error).message);} finally{setBusy(false);}
  }
  return <fieldset className="circuit-source" disabled={busy||disabled}><legend>Component {position}</legend>
    <label>Saved modal run {position}<select value={jobs.some(j=>j.id===id)?id:''} onChange={e=>{setId(e.target.value);setError('');onChange(undefined);}}>
      <option value="">Choose a completed run…</option>{jobs.map(j=><option key={j.id} value={j.id}>{j.id.slice(0,12)} · {j.config?.solver} · {j.config?.device}</option>)}</select></label>
    <label>Run ID {position}<input value={id} onChange={e=>{setId(e.target.value);setError('');onChange(undefined);}} maxLength={64}/></label>
    <button className="studio-action" disabled={!id.trim()} onClick={()=>void load(()=>request('/api/jobs/'+encodeURIComponent(id.trim())+'/compact-model'),'Saved run '+id.trim())}>Use run {position}</button>
    <label>Compact model file {position}<input type="file" accept=".json,application/json" onChange={e=>{
      const file=e.target.files?.[0];e.target.value='';if(file)void load(()=>jsonFile(file),file.name);
    }}/></label>
    {error&&<p className="studio-error" role="alert">{error}</p>}
    {value&&<div className="circuit-source-info"><strong>{value.model.name}</strong><small>{value.label}</small>
      <small>{value.model.valid_bin.filter(Boolean).length} / {value.model.wavelength_um.length} qualified samples</small>
      <details><summary>Modal basis and physical planes</summary><p>{value.model.normalization} · {value.model.phase_convention}</p>
        <p>Basis <code>{value.model.basis_id}</code></p>{value.model.ports.map(p=><p key={p.name}>{p.name} · outward {p.outward} · x = {p.reference_plane_um} µm<br/>Profile <code>{p.profile_id}</code></p>)}</details>
      <button className="studio-action" onClick={()=>saveCircuitJson(value.model,'component-'+position+'.json')}>Save model {position}</button>
    </div>}
  </fieldset>;
}

export function MeasuredCircuit({onClose}:{onClose:()=>void}) {
  const dialog=useRef<HTMLDialogElement>(null);
  const [hierarchy,setHierarchy]=useState(false);
  const [jobs,setJobs]=useState<Job[]>([]),[jobsError,setJobsError]=useState('');
  const [a,setA]=useState<Loaded>(),[b,setB]=useState<Loaded>();
  const [name,setName]=useState('Two-component circuit'),[length,setLength]=useState('0');
  const [aPort,setAPort]=useState('p2'),[bPort,setBPort]=useState('p1');
  const [error,setError]=useState(''),[busy,setBusy]=useState(false);
  const [result,setResult]=useState<{input:Circuit;report:CircuitResult;file?:string}>();
  const basename=name.trim().replace(/[^a-zA-Z0-9_-]+/g,'-').slice(0,65)||'circuit';
  const invalidate=()=>{setError('');setResult(undefined);};
  useEffect(()=>{
    const node=dialog.current;node?.showModal();let live=true;
    request<Job[]>('/api/jobs').then(all=>{if(live)setJobs(all.filter(j=>j.status==='completed'&&j.config?.study_type==='waveguide-ports-3d'));})
      .catch(e=>{if(live)setJobsError(e.message);});
    return()=>{live=false;node?.close();};
  },[]);
  async function solve(input:Circuit,file?:string) {
    setBusy(true);setError('');setResult(undefined);
    try {const report=await request<CircuitResult>('/api/circuits/solve',input);setResult({input,report,file});}
    catch(e){setError((e as Error).message);}finally{setBusy(false);}
  }
  async function importCircuit(file:File) {
    invalidate();setBusy(true);
    try {const input=await jsonFile(file);
      if(input?.schema!=='isophotonix-circuit')throw Error('Choose a saved IsoPhotonIX circuit input JSON.');
      await solve(input,file.name);
    } catch(e){setError((e as Error).message);setBusy(false);}
  }
  const output=a?.model.ports.find(p=>p.name===aPort),input=b?.model.ports.find(p=>p.name===bPort);
  const incompatible=!!(output&&input&&a&&b&&(a.model.basis_id!==b.model.basis_id || output.profile_id!==input.profile_id
    || output.outward===input.outward || a.model.normalization!==b.model.normalization || a.model.phase_convention!==b.model.phase_convention));
  const lengthUm=Number(length);
  function run() {
    if(!a||!b||!output||!input||!length.trim()||!Number.isFinite(lengthUm)||lengthUm<0||incompatible)return;
    const freeA=a.model.ports.find(p=>p.name!==aPort)!,freeB=b.model.ports.find(p=>p.name!==bPort)!;
    void solve({schema:'isophotonix-circuit',schema_version:1,models:{first:a.model,second:b.model},instances:[{id:'A',model:'first'},{id:'B',model:'second'}],
      connections:[{a:['A',aPort],b:['B',bPort],length_um:lengthUm}],external_ports:[{name:'input',endpoint:['A',freeA.name]},{name:'output',endpoint:['B',freeB.name]}]});
  }
  async function exportCode() {
    if(!result)return;
    setBusy(true);setError('');
    try {
      const response=await fetch('/api/circuits/export',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(result.input)});
      if(!response.ok){const body=await response.json();throw Error(typeof body.detail==='string'?body.detail:JSON.stringify(body.detail));}
      downloadCircuit(await response.blob(),basename+'-python-notebook.zip');
    }catch(e){setError((e as Error).message);}finally{setBusy(false);}
  }
  return <dialog ref={dialog} className="storage-dialog circuit-dialog" aria-labelledby="circuit-title" onCancel={onClose}>
    <div className="studio-row"><h2 id="circuit-title">Measured optical circuit</h2><button className="studio-action" onClick={onClose}>Close</button></div>
    <div className="studio-tools" aria-label="Circuit workspace"><button className="studio-action" aria-pressed={!hierarchy} disabled={busy} onClick={()=>setHierarchy(false)}>Two-component circuit</button>
      <button className="studio-action" aria-pressed={hierarchy} disabled={busy} onClick={()=>setHierarchy(true)}>Hierarchical circuit</button></div>
    {hierarchy?<HierarchicalCircuit/>:<>
    <p>Connect measured scattering matrices at their physical port planes. The circuit solver accounts for repeated internal reflections.</p>
    {jobsError&&<p className="studio-error" role="alert">Saved run list unavailable · {jobsError}</p>}
    <div className="circuit-fields"><label>Circuit file name<input maxLength={80} value={name} onChange={e=>setName(e.target.value)}/></label>
      <label>Open saved circuit<input type="file" accept=".json,application/json" disabled={busy} onChange={e=>{const f=e.target.files?.[0];e.target.value='';if(f)void importCircuit(f);}}/></label></div>
    <div className="circuit-sources"><ModelSource position="A" jobs={jobs} value={a} disabled={busy} onChange={m=>{setA(m);invalidate();}}/>
      <ModelSource position="B" jobs={jobs} value={b} disabled={busy} onChange={m=>{setB(m);invalidate();}}/></div>
    <fieldset className="circuit-junction" disabled={busy}><legend>Internal connection</legend>
      <div className="circuit-fields"><label>Component A terminal<select value={aPort} onChange={e=>{setAPort(e.target.value);invalidate();}}>
        {(a?.model.ports??[{name:'p1'},{name:'p2'}]).map(p=><option key={p.name}>{p.name}</option>)}</select></label>
        <label>Component B terminal<select value={bPort} onChange={e=>{setBPort(e.target.value);invalidate();}}>
          {(b?.model.ports??[{name:'p1'},{name:'p2'}]).map(p=><option key={p.name}>{p.name}</option>)}</select></label>
        <label>Added guide length (µm)<input type="number" min="0" step="any" value={length} onChange={e=>{setLength(e.target.value);invalidate();}}/></label></div>
      <p className="studio-muted">Zero length joins the planes directly. A positive length adds propagation through the matched port mode. Access waveguides inside the measured components retain their phase.</p>
      {incompatible&&<p className="studio-error" role="alert">These terminals have incompatible facing directions, modal profiles or phase conventions. Select a matched pair.</p>}
      <button className="studio-action primary" disabled={!a||!b||!output||!input||incompatible||!length.trim()||!Number.isFinite(lengthUm)||lengthUm<0} onClick={run}>Solve cascade</button>
    </fieldset>
    {error&&<p className="studio-error" role="alert">{error}</p>}{busy&&<p role="status">Checking circuit…</p>}
    {result&&<>{result.file&&<p>Opened {result.file}</p>}<p className="studio-muted">Input provenance · {Array.from(new Set(Object.values(result.input.models).map(m=>String(m.source.kind)))).join(', ')}</p>
      <details><summary>Input models and connections</summary><ul>{result.input.instances.map(instance=>{
        const m=result.input.models[instance.model];return <li key={instance.id}>{instance.id} · {m.name} · {String(m.source.label||m.source.kind)}
          {typeof m.source.job_id==='string'&&<small> · run {m.source.job_id}</small>}</li>;
      })}</ul><ul>{result.input.connections.map((l,i)=><li key={i}>{l.a.join('/')} ↔ {l.b.join('/')} · {l.length_um} µm</li>)}</ul></details>
      <CircuitResults key={JSON.stringify(result.input.connections)+(result.file??'local')} result={result.report}/>
      <div className="studio-tools"><button className="studio-action" disabled={busy} onClick={()=>saveCircuitJson(result.input,basename+'.json')}>Save circuit input</button>
        <button className="studio-action" disabled={busy} onClick={()=>saveCircuitJson(result.report,basename+'-response.json')}>Export circuit response</button>
        <button className="studio-action" disabled={busy} onClick={()=>void exportCode()}>Export circuit Python + notebook</button></div></>}
    </>}
  </dialog>;
}
