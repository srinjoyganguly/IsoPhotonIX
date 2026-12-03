import { useEffect, useRef, useState } from 'react';
import { request } from './api';
import './storageGroups.css';

type Usage = { state_path: string; groups: { name: string; allocated_bytes: number; apparent_bytes:number; skipped_entries:number }[];
  managed: { eligible_bytes: number; entries: { path: string; kind: string; status: string; allocated_bytes: number }[] } };
function sizes(bytes:number){
  const units=['B','KiB','MiB','GiB','TiB'];
  let value=bytes,unit=0;
  while(value>=1024&&unit<units.length-1){value/=1024;unit++;}
  return (unit?value.toFixed(1):String(value))+' '+units[unit];
}
type Reference={id:string;bytes:number;sha256:string;revision:string;url:string;checkout_file_present:boolean;cache_file_present:boolean};
function CalibrationArchives(){
  const [files,setFiles]=useState<Reference[]>(),[error,setError]=useState(''),[filter,setFilter]=useState(''),[id,setId]=useState(''),[retry,setRetry]=useState(0);
  useEffect(()=>{let active=true;setError('');
    request<{files:Reference[]}>('/api/datasets/calibration').then(r=>{if(active)setFiles(r.files);}).catch(e=>{if(active)setError(e.message);});
    return()=>{active=false;};},[retry]);
  if(error)return <p role="alert">{error} <button onClick={()=>setRetry(n=>n+1)}>Retry catalog</button></p>;
  if(!files)return <p role="status">Reading the local catalog…</p>;
  const matches=files.filter(f=>f.id.includes(filter.trim().toLowerCase()));
  const row=matches.find(f=>f.id===id)??matches[0];
  return <section aria-label="Historical numerical archives"><p>{files.length} historical calibration archives · {sizes(files.reduce((n,r)=>n+r.bytes,0))} in total.</p>
    <label>Search archive names<input value={filter} onChange={e=>setFilter(e.target.value)} placeholder="Ring, grating, mesh or solver"/></label>
    {row?<><label>Numerical archive<select value={row.id} onChange={e=>setId(e.target.value)}>{matches.map(f=><option key={f.id} value={f.id}>{f.id.split('/').pop()}</option>)}</select></label>
      <p>{sizes(row.bytes)} · {row.checkout_file_present?'Present at its source path':row.cache_file_present?'Available in the local reference cache':'Available from the pinned source'}</p>
      <p className="archive-digest">SHA-256 <code>{row.sha256}</code></p>
      <p>From a source checkout, restore the file for offline analysis.</p><pre className="archive-command">{'isophotonix datasets restore --id '+row.id+' --checkout .'}</pre>
      <p>Add <code>--download</code> to retrieve it if local history is unavailable. <a href={row.url} target="_blank" rel="noreferrer">Download this pinned archive</a></p></>:<p role="status">No archive name matches this search.</p>}
  </section>;
}
export function ProjectStorage({ onClose }: { onClose: () => void }) {
  const [showArchives,setShowArchives]=useState(false);
  const dialog = useRef<HTMLDialogElement>(null);
  const [usage,setUsage] = useState<Usage | null>(null);
  const [error,setError] = useState('');
  useEffect(() => {
    const popup=dialog.current;
    popup?.showModal();
    let active = true;
    request<Usage>('/api/storage').then(value => { if (active) setUsage(value); }).catch(e => { if (active) setError(e.message); });
    return () => { active = false; popup?.close(); };
  }, []);
  return <dialog ref={dialog} className="storage-dialog" aria-labelledby="storage-title" onCancel={onClose}>
    <div className="studio-row"><h2 id="storage-title">Local storage</h2><button className="studio-action" onClick={onClose}>Close</button></div>
    {error && <p className="studio-error" role="alert">{error}</p>}{!usage && !error && <p role="status">Measuring allocated space…</p>}
    {usage && <><p className="storage-path">{usage.state_path}</p><dl className="storage-groups">{usage.groups.map(g => <div key={g.name}><dt>{g.name}</dt><dd>{g.skipped_entries>0&&g.allocated_bytes===0&&g.apparent_bytes===0?'Size unavailable':sizes(g.allocated_bytes)+' allocated · '+sizes(g.apparent_bytes)+' apparent'}{g.skipped_entries>0&&<strong className="storage-partial">Partial measurement · {g.skipped_entries} {g.skipped_entries===1?'entry':'entries'} skipped</strong>}</dd></div>)}</dl>
      <h3>Cleanup preview</h3><p>{sizes(usage.managed.eligible_bytes)} eligible. Saved solver results are protected.</p>
      {usage.managed.entries.length > 0 && <ul>{usage.managed.entries.map(e => <li key={e.path}>{e.path} · {e.status==='protected'?'size not measured':sizes(e.allocated_bytes)} · {e.status}</li>)}</ul>}
      <p>Inspect managed scratch at the command line with <code>isophotonix clean --dry-run</code>.</p></>}
    <details onToggle={e=>setShowArchives(e.currentTarget.open)}><summary>Historical calibration archives</summary>{showArchives&&<CalibrationArchives/>}</details>
  </dialog>;
}
