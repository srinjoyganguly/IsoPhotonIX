import {useEffect,useRef,useState} from 'react';
import type {Project} from './projectStore';
import {request} from './api';

type Download={url:string;bytes:number;sha256:string};
type Guide={id:string;title:string;method:string;component:string;level:string;objective:string;scope:string;steps:string[];document:Download;project:Download|null};
type OpenProject=(p:Project)=>Promise<void>;
function searchable(s:string){return s.normalize('NFKD').toLowerCase().replace(/[^\p{L}\p{N}]+/gu,' ').trim();}
function size(n:number){return n<1024?n+' B':(n/1024).toFixed(n<10240?1:0)+' KiB';}
async function checkedProject(resource:Download){
  const url=new URL(resource.url,window.location.origin);
  if(url.origin!==window.location.origin||!url.pathname.startsWith('/api/guides/'))throw Error('Invalid local project address.');
  const response=await fetch(url);
  if(!response.ok)throw Error('The installed guide project could not be opened.');
  const bytes=await response.arrayBuffer();
  const digest=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),v=>v.toString(16).padStart(2,'0')).join('');
  if(bytes.byteLength!==resource.bytes||digest!==resource.sha256)throw Error('The project file differs from its installed guide. Reopen Help and try again.');
  return request<Project>('/api/projects/validate',JSON.parse(new TextDecoder().decode(bytes)));
}
export function LocalGuides({openProject}:{openProject?:OpenProject}){
  const [guides,setGuides]=useState<Guide[]>(),[failure,setFailure]=useState(''),[retry,setRetry]=useState(0);
  const [query,setQuery]=useState(''),[method,setMethod]=useState(''),[level,setLevel]=useState('');
  const active = useRef(false);
  useEffect(()=>{active.current=true;return ()=>{active.current=false;};},[]);
  const [opening,setOpening]=useState(''),[openError,setOpenError]=useState('');
  useEffect(()=>{let live=true;setFailure('');request<{guides:Guide[]}>('/api/guides').then(d=>{
    if(live)setGuides(d.guides);}).catch(e=>{if(live)setFailure(e.message);});return()=>{live=false;};},[retry]);
  if(failure)return <div role="alert">{failure} <button className="studio-action" onClick={()=>setRetry(x=>x+1)}>Retry</button></div>;
  if(!guides)return <p role="status">Reading the installed guides…</p>;
  const terms=searchable(query).split(/\s+/).filter(Boolean);
  const rows=guides.filter(g=>{const text=searchable([g.title,g.method,g.component,g.objective,g.scope].join(' '));
    return (!method||method===g.method)&&(!level||level===g.level)&&terms.every(t=>text.includes(t));});
  async function open(g:Guide){
    if(!g.project||!openProject)return;setOpening(g.id);setOpenError('');
    try{
      const project=await checkedProject(g.project);
      if(active.current)await openProject(project);
    }
    catch(e){setOpenError(e instanceof Error?e.message:String(e));}
    finally{setOpening('');}
  }
  return <section aria-label="Installed engineering guides" className="local-guides">
    <label>Search guides<input type="search" placeholder="Method, component or application" value={query} onChange={e=>setQuery(e.target.value)}/></label>
    <div className="field-grid">{([['Method',method,setMethod,'method'],['Level',level,setLevel,'level']] as const).map(([label,value,set,key])=>
      <label key={key}>{label}<select value={value} onChange={e=>set(e.target.value)}><option value="">All</option>
        {[...new Set(guides.map(g=>g[key]))].sort().map(v=><option key={v}>{v}</option>)}</select></label>)}</div>
    <p role="status">{rows.length} of {guides.length} guides
      {(query||method||level)&&<> · <button className="guide-reset" onClick={()=>{setQuery('');setMethod('');setLevel('');}}>Clear filters</button></>}</p>
    {openError&&<p role="alert">{openError}</p>}
    {rows.map(g=><details key={g.id} data-guide={g.id}><summary><strong>{g.title}</strong><small>{g.method} · {g.component} · {g.level}</small></summary>
      <p>{g.objective}</p><ol>{g.steps.map(step=><li key={step}>{step}</li>)}</ol><p>{g.scope}</p>
      <div className="studio-tools">{openProject&&g.project&&<button className="studio-action primary" disabled={!!opening} onClick={()=>void open(g)}>{opening===g.id?'Opening…':'Open as new project'}</button>}
        {g.project&&<a className="studio-action" href={g.project.url} download>Project JSON · {size(g.project.bytes)}</a>}
        <a className="studio-action" href={g.document.url} download>Guide Markdown · {size(g.document.bytes)}</a></div>
    </details>)}
  </section>;
}
