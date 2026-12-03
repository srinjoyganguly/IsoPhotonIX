import {useMemo,useRef,useState} from 'react';
import {request} from './api';
import type {ModalStudy,Project} from './projectStore';
import './modalMesh.css';

type SavedRun={id:string;status:string;config?:{study_type:string;resolution?:number};project?:{study_id:string}};
type Case={resolution:number;config_sha256:string;estimate:{grid:number[];cells:number;stage_count:number;maximum_steps_per_stage:number;planning_memory_mib:number}};
type Plan={solver:string;device:string;cases:Case[];maximum_total_cell_updates:number};
type Queue={request_id:string;jobs:{resolution:number;id:string;status:string}[];complete:boolean;error:string|null};
type Counts={pass:number;fail:number;unresolved:number};
type Entry={power_fine_minus_coarse:(number|null)[];phase_fine_minus_coarse_rad:(number|null)[];phase_pass:(boolean|null)[];power_pass:(boolean|null)[]};
type Pair={resolutions:number[];matched_planes:boolean;differing_physical_controls:string[];outcome:string;power:Counts;phase:Counts;entries:Record<string,Entry>};
type Report={wavelength_um:number[];runs:{resolution:number;actual_device:string;native_wall_s:number;job_id:string}[];pairs:Pair[];
  thresholds:{absolute_power:number;absolute_phase_rad:number;minimum_power_for_phase:number}};
type RequestRecord={signature:string;requestId:string;response?:Queue};
const fmt=(v:number|null)=>v===null?'Unresolved':String(Number(v.toPrecision(7)));
const decision=(pass:boolean|null)=>pass===null?'Unresolved':pass?'Pass':'Fail';
const split=(raw:string)=>raw.split(/[\s,]+/).filter(Boolean);
const query=(key:string,list:string[])=>new URLSearchParams(list.map(v=>[key,v])).toString();

export function ModalMesh({project,study,jobs,canQueue,onQueued}:{project:Project;study:ModalStudy;jobs:SavedRun[];canQueue:boolean;onQueued:(jobs:Queue['jobs'])=>void}) {
  const [res,setRes]=useState('14, 16'),[ids,setIds]=useState('');
  const [plan,setPlan]=useState<{source:string;fingerprint:string;value:Plan}>(),[queue,setQueue]=useState<Queue>();
  const [result,setResult]=useState<Report>(),[pairIndex,setPairIndex]=useState(0),[bin,setBin]=useState(0);
  const [planning,setPlanning]=useState(false),[queuing,setQueuing]=useState(false),[comparing,setComparing]=useState(false);
  const [planError,setPlanError]=useState(''),[compareError,setCompareError]=useState('');
  const session=useRef<RequestRecord|undefined>(undefined);
  const identity=useMemo(()=>JSON.stringify([project,study.id,split(res)]),[project,study.id,res]);
  const active=plan?.source===identity?plan.value:undefined;
  const prefix='/api/projects/'+encodeURIComponent(study.id)+'/mesh/';
  const key='isophotonix-mesh-request-'+project.id+'-'+study.id;
  const candidates=jobs.filter(j=>j.project?.study_id===study.id&&j.status==='completed'&&j.config?.study_type==='waveguide-ports-3d');
  function persist(record:RequestRecord) {session.current=record;try{sessionStorage.setItem(key,JSON.stringify(record));}catch{/* Retain request identity in this open view. */}}
  function restore(signature:string) {
    if(session.current?.signature===signature)return session.current;
    try{const r=JSON.parse(sessionStorage.getItem(key)??'null');if(r?.signature===signature&&typeof r.requestId==='string')return r as RequestRecord;}catch{/* Browser storage can be unavailable. */}
    return undefined;
  }
  async function preview(){
    setPlanError('');setPlan(undefined);setQueue(undefined);setPlanning(true);
    try{
      const list=split(res);
      if(list.length<2||list.length>8||list.some(v=>!/^\d+$/.test(v)))throw Error('Choose two to eight distinct increasing integer resolutions.');
      const planned=await request<Plan>(prefix+'plan?'+query('resolution',list),project);
      const digest=await crypto.subtle.digest('SHA-256',new TextEncoder().encode(identity));
      const fingerprint=Array.from(new Uint8Array(digest),v=>v.toString(16).padStart(2,'0')).join('');
      setPlan({source:identity,fingerprint,value:planned});
      const previous=restore(fingerprint);
      if(previous){session.current=previous;setQueue(previous.response);}
    }catch(e){setPlanError((e as Error).message);}finally{setPlanning(false);}
  }
  async function enqueue(){
    if(!active||!plan||!canQueue||queuing)return;
    const signature=plan.fingerprint;
    const record=restore(signature)??{signature,requestId:crypto.randomUUID()};
    persist(record);setQueuing(true);setPlanError('');
    try{
      const params=query('resolution',active.cases.map(v=>String(v.resolution)))+'&request_id='+encodeURIComponent(record.requestId);
      const response=await request<Queue>(prefix+'queue?'+params,project);
      persist({...record,response});setQueue(response);onQueued(response.jobs);
      if(response.error)setPlanError(typeof response.error==='string'?response.error:JSON.stringify(response.error));
    }catch(e){setPlanError((e as Error).message);}finally{setQueuing(false);}
  }
  async function compare(){
    setResult(undefined);setCompareError('');setComparing(true);
    try{
      const values=split(ids);
      if(values.length<2||values.length>8||new Set(values).size!==values.length||values.some(v=>!(/^[0-9a-f]{32}$/i).test(v)))throw Error('Enter two to eight distinct local job IDs.');
      const report=await request<Report>('/api/analysis/modal-mesh?'+query('job_id',values));
      setPairIndex(0);setBin(Math.floor(report.wavelength_um.length/2));setResult(report);
    }catch(e){setCompareError((e as Error).message);}finally{setComparing(false);}
  }
  const pair=result?.pairs[pairIndex],busy=planning||queuing;
  return <details className="modal-mesh"><summary>Mesh convergence</summary>
    <p>Run the same two-port geometry at multiple resolutions and compare each adjacent pair at its recorded reference planes.</p>
    <label>Mesh resolutions (cells/µm)<input value={res} disabled={busy} onChange={e=>{setRes(e.target.value);setQueue(undefined);setPlanError('');}}/></label>
    <button className="studio-action" disabled={busy} onClick={()=>void preview()}>Preview mesh series</button>
    {active&&<section aria-label="Mesh series estimate"><p>{active.solver} · {active.device.toUpperCase()} · up to {active.maximum_total_cell_updates.toLocaleString()} cell updates</p>
      <div className="mesh-scroll"><table><caption>Planned solver cost</caption><thead><tr><th>Cells/µm</th><th>Grid</th><th>Cells</th><th>Stages</th><th>Steps/stage ≤</th><th>Memory (MiB)</th></tr></thead>
        <tbody>{active.cases.map(c=><tr key={c.resolution}><th>{c.resolution}</th><td>{c.estimate.grid.join(' × ')}</td><td>{c.estimate.cells.toLocaleString()}</td><td>{c.estimate.stage_count}</td><td>{c.estimate.maximum_steps_per_stage.toLocaleString()}</td><td>{c.estimate.planning_memory_mib}</td></tr>)}</tbody></table></div>
      <button className="studio-action" disabled={!canQueue||busy||queue?.complete} onClick={()=>void enqueue()}>{queuing?'Queuing…':queue?.complete?'Series submitted':queue?'Retry remaining cases':'Queue this mesh series'}</button>
      {queue&&<ul>{queue.jobs.map(j=><li key={j.id}>{j.resolution} cells/µm · <code>{j.id}</code> · {j.status}</li>)}</ul>}
    </section>}
    {planError&&<p role="alert" className="studio-error">{planError}</p>}
    <h3>Compare saved runs</h3>
    {candidates.length>0&&<label>Add a completed two-port run<select value="" disabled={comparing} onChange={e=>{const v=e.target.value;if(v&&!split(ids).includes(v)){setIds([...split(ids),v].join('\n'));setResult(undefined);}}}>
      <option value="">Choose a saved run…</option>{candidates.map(j=><option value={j.id} key={j.id} disabled={split(ids).includes(j.id)}>{j.config?.resolution??'?'} cells/µm · {j.id}</option>)}</select></label>}
    <label>Completed mesh job IDs<textarea aria-label="Completed mesh job IDs" rows={3} value={ids} disabled={comparing} onChange={e=>{setIds(e.target.value);setResult(undefined);setCompareError('');}}/></label>
    <button className="studio-action" disabled={comparing} onClick={()=>void compare()}>Compare mesh results</button>
    {compareError&&<p role="alert" className="studio-error">{compareError}</p>}
    {result&&pair&&<section className="mesh-report" aria-label="Measured mesh comparison">
      <h3>Measured convergence</h3><p>Absolute power tolerance {result.thresholds.absolute_power} · wrapped phase tolerance {result.thresholds.absolute_phase_rad} rad · phase requires power above {result.thresholds.minimum_power_for_phase} on both meshes.</p>
      <label>Mesh pair<select value={pairIndex} onChange={e=>setPairIndex(Number(e.target.value))}>{result.pairs.map((p,i)=><option key={i} value={i}>{p.resolutions.join(' → ')} cells/µm · {p.outcome}</option>)}</select></label>
      <p><strong>{pair.outcome}</strong> · {pair.matched_planes?'Physical reference controls match':'Differing controls: '+pair.differing_physical_controls.join(', ')}</p>
      <div className="mesh-scroll"><table><caption>Across all four entries and native wavelengths</caption><thead><tr><th>Quantity</th><th>Pass</th><th>Fail</th><th>Unresolved</th></tr></thead>
        <tbody>{(['power','phase'] as const).map(k=><tr data-mesh-count={k} key={k}><th>{k==='power'?'Power':'Phase'}</th>{(['pass','fail','unresolved'] as const).map(key=><td key={key}>{pair[k][key]}</td>)}</tr>)}</tbody></table></div>
      <label>Mesh wavelength<select value={bin} onChange={e=>setBin(Number(e.target.value))}>{result.wavelength_um.map((v,i)=><option key={i} value={i}>{fmt(v)} µm</option>)}</select></label>
      <div className="mesh-scroll"><table><caption>Fine minus coarse at the selected wavelength</caption><thead><tr><th>Entry</th><th>Power change</th><th>Decision</th><th>Phase change (rad)</th><th>Decision</th></tr></thead>
        <tbody>{Object.entries(pair.entries).map(([name,d])=><tr key={name} data-mesh-entry={name}><th>{name}</th><td>{fmt(d.power_fine_minus_coarse[bin])}</td><td>{decision(d.power_pass[bin])}</td><td>{fmt(d.phase_fine_minus_coarse_rad[bin])}</td><td>{decision(d.phase_pass[bin])}</td></tr>)}</tbody></table></div>
      <details><summary>Measured solver times</summary><ul>{result.runs.map(r=><li key={r.job_id}>{r.resolution} cells/µm · {r.actual_device} · {fmt(r.native_wall_s)} s native wall time</li>)}</ul></details>
      <button className="studio-action" onClick={()=>{const a=document.createElement('a'),u=URL.createObjectURL(new Blob([JSON.stringify(result,null,2)+'\n'],{type:'application/json'}));a.href=u;a.download='modal-mesh-comparison.json';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000);}}>Export mesh comparison JSON</button>
    </section>}
  </details>;
}
