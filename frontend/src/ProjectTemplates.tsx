import { useEffect, useRef, useState } from 'react';
import './projectTemplates.css';

const groups = ['All','Layout','Fields','Modes','Materials','Gratings'] as const;
type Group = (typeof groups)[number];
type Entry = [id:string, group:Exclude<Group,'All'>, title:string, label:string, keywords:string];
// Keep the compact keyboard selector and the catalogue on one source of truth.
export const templates:Entry[] = [
  ['empty','Layout','Blank scene','Empty 3D layout','draw sketch cad'],
  ['guide','Fields','3D waveguide','3D waveguide fields · Meep or FDTDX','CUDA NVIDIA GPU CPU FDTD propagation'],
  ['vector','Modes','Strip modes','Full-vector mode of a rectangular strip','polarization eigenmode'],
  ['film','Materials','Planar film','Dispersive planar film','reflectance transmission thin coating'],
  ['straight-tooth','Gratings','Grating tooth','Straight grating tooth · TE diffraction','periodic'],
  ['dbr','Fields','DBR cavity','DBR laser cavity','bragg reflector mirrors'],
  ['strip','Layout','Strip waveguide','Strip waveguide','finite core'],
  ['gap','Layout','Guide gap','Two-port waveguide gap','transmission'],
  ['route','Layout','Route guides','Offset waveguides to route','bend ports'],
  ['etched','Layout','Etch profile','Etched strip or rib','Meep'],
  ['fit','Materials','Measured material','Measured material · film or 3D ridge','index loss data fit'],
  ['wave','Fields','Beam and pupil','Scalar wave optics · beam and pupil','diffraction'],
  ['electrostatic','Fields','Electrodes','Dielectric-loaded electrodes · capacitance','electrostatics'],
  ['vectorCell','Gratings','Periodic post','Doubly periodic post · polarization conversion','unit cell'],
  ['vectorEme','Modes','Vector step','Finite-height step · full-vector eigenmode expansion','EME junction'],
  ['vectorLossy','Modes','Lossy strip','Lossy finite-height strip · full-vector modes','absorption'],
  ['eme','Modes','Dielectric step','Dielectric step · eigenmode expansion','EME junction'],
  ['emeTaper','Modes','Segmented taper','Segmented taper · eigenmode expansion','EME'],
  ['beamz','Fields','Planar pulse','Planar waveguide pulse and gap','BeamZ FDTD'],
  ['beamzWide','Fields','125 nm gap','Wide planar waveguide with a 125 nm gap','BeamZ FDTD'],
  ['beamzWeak','Fields','Weak index step','Wide planar waveguide with a weak index step','BeamZ FDTD'],
  ['modes','Modes','Slab modes','Guided modes of a dielectric slab','eigenmode'],
  ['causal','Materials','Dispersive guide','Patterned 3D dispersive guide','causal Lorentz'],
  ['uniaxial','Materials','Anisotropic guide','Patterned anisotropic guide','uniaxial'],
  ['periodic','Gratings','Diffraction cell','Periodic diffraction cell','TE grating'],
  ['blazed','Gratings','Blazed grating','Multilevel blazed diffraction grating','TM'],
  ['slanted','Gratings','Slanted grating','Slanted surface-relief grating','periodic']
];

function Drawing({id}:{id:string}) {
  const repeat = (n:number,draw:(i:number)=>React.ReactNode)=>Array.from({length:n},(_,i)=><g key={i}>{draw(i)}</g>);
  function motif(){
    switch(id){
      case 'empty': return <><path d="m20 19 25-13 25 13v17L45 49 20 36Zm0 0 25 13 25-13M45 32v17"/><path strokeDasharray="3 3" d="M45 6v17L20 36m25-13 25 13"/></>;
      case 'strip':
      case 'guide': return <>
        <path className="substrate" d="m5 32 48-25 31 16v7L36 55 5 39Zm0 0 31 16 48-25M36 48v7"/>
        <path className="core" d="M16 30 64 5l10 5v6L26 41l-10-5Zm0 0 10 5 48-25M26 35v6"/>
        {id==='guide'&&<path className="signal" d="M8 37 82 0m-9-1 9 1-5 7"/>}
      </>;
      case 'film': return <>{repeat(3,i=><path transform={'translate(0,'+i*10+')'} className={i===1?'core':'substrate'} d="m10 14 32-12 37 11-32 12Zm0 0v7l37 11 32-12v-7M47 25v7"/>)}</>;
      case 'dbr': return <><path d="M3 28H87"/>{repeat(8,i=><rect x={9+7*i+(i>3?17:0)} y="9" width="4" height="38" className="core"/>)}<path className="signal" d="M33 28q3-17 6 0t6 0t6 0t6 0"/></>;
      case 'modes':
      case 'vector':
      case 'vectorLossy': return <><rect className="core" x={id==='modes'?6:29} y="20" width={id==='modes'?78:32} height="16"/>
        {repeat(3,i=><ellipse cx="45" cy="28" rx={12+9*i} ry={6+i*7} strokeDasharray={id==='vectorLossy'?'4 3':''}/>)}</>;
      case 'electrostatic': return <><path className="substrate" d="M6 42H84v9H6Z"/><path className="core" d="M9 29H29V42H9Zm52 0H81V42H61Z"/>
        {repeat(4,i=><path d={`M${12+5*i} 28 Q45 ${-20+i*11} ${78-5*i} 28`}/>)}</>;
      case 'wave': return <><path d="M44 2V14M44 42V54"/>{repeat(3,i=><path d={`M${i*10+11} 6v44M${i*10+48} 8q17 20 0 40`}/>)}</>;
      case 'route': return <><path className="core" d="M3 10H28V20H3ZM62 36H87V46H62Z"/><path strokeDasharray="3 3" d="M28 15C54 15 36 41 62 41"/></>;
      case 'fit': return <><path d="M8 4V49H86"/><path className="signal" d="M10 45C41 44 26 11 49 12S57 40 86 28"/>
        {[[16,44],[29,37],[39,14],[49,11],[60,21],[67,29],[78,31]].map(([x,y])=><circle key={x} className="core" cx={x} cy={y} r="2.7"/>)}</>;
      case 'gap':case 'beamz':case 'beamzWide':case 'beamzWeak': return <><path className="core" d="M3 16H39V40H3ZM51 16H87V40H51Z"/>
        {id==='beamzWeak'&&<rect className="substrate" x="39" y="16" width="12" height="24"/>}
        {id!=='gap'&&<path className="signal" d="M2 28H14q3 0 5-7t5 7t5 0t5 0H86"/>}</>;
      case 'emeTaper':return <path className="core" d="M4 22H26V18H44V13H64V7H86V49H64V43H44V38H26V34H4Z"/>;
      case 'eme':case 'vectorEme': return <><path className="core" d="M4 21H44V12H86V44H44V35H4Z"/><path strokeDasharray="4 3" d="M44 4V52"/></>;
      case 'etched':return <path className="core" d="M5 33H29V12H61V33H85V44H5Z"/>;
      case 'causal':case 'uniaxial':return <><rect className="substrate" x="7" y="12" width="76" height="32"/>{repeat(6,i=><path d={`M${i*12+11} 37l6-18m-6 6 6-6 2 8`}/>)}</>;
      case 'vectorCell':return <>{repeat(3,i=>repeat(4,j=><rect className="core" x={9+j*20} y={4+i*18} width="13" height="11" rx="1"/>))}</>;
      case 'blazed':return <>{repeat(3,i=><path className="core" transform={'translate('+i*27+',0)'} d="M4 45V35H13V24H22V13H31V45Z"/>)}</>;
      default:return <><path className="substrate" d="M4 36H86V46H4Z"/>{repeat(4,i=><path className="core" transform={'translate('+i*20+',0)'} d={id==='slanted'?'M5 36 14 11H24L15 36Z':'M9 36V12H20V36Z'}/>)}</>;
    }
  }
  return <svg viewBox="0 0 90 56" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round" strokeLinecap="round">{motif()}</svg>;
}

type Props = {selected:string; choose:(id:string)=>void; busy:boolean};
export function TemplateLibrary({selected,choose,busy}:Props) {
  const [group,setGroup] = useState<Group>('All');
  const [query,setQuery] = useState('');
  const search = useRef<HTMLInputElement>(null);
  const [page,setPage] = useState(0);
  const batch=6;
  const words=query.trim().toLowerCase().split(/\s+/);
  const hits=templates.filter(t=>(group==='All'||group===t[1])&&words.every(w=>t.join(' ').toLowerCase().includes(w)));
  useEffect(()=>{
    function shortcut(e:KeyboardEvent){
      if(e.key==='/'&&!e.altKey&&!e.ctrlKey&&!e.metaKey&&!e.isComposing&&!document.querySelector('dialog[open]')
          &&!(e.target instanceof Element && e.target.closest('input,textarea,select,[contenteditable]'))){
        e.preventDefault();search.current?.focus();
      }
    }
    window.addEventListener('keydown',shortcut);
    return ()=>window.removeEventListener('keydown',shortcut);
  },[]);
  const offset = page*batch;
  const shown = hits.slice(offset,offset+batch);
  function pick(id:string){
    choose(id);
    document.getElementById('project-title')?.focus();
  }
  return <section className="template-library" aria-label="Template library">
    <div className="library-head">
      <h2>Templates <small role="status">{hits.length ? (offset+1)+'–'+(offset+shown.length)+' of ' : ''}{hits.length}</small></h2>
      <label><svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true">
        <circle cx="8" cy="8" r="6"/><path d="m12 12 6 6"/></svg>
        <input ref={search} type="search" aria-label="Search templates" placeholder="Search templates" value={query}
          onChange={e=>{setQuery(e.target.value);setPage(0)}} onKeyDown={e=>{
            if(e.key==='Enter'&&hits.length===1&&!busy&&!e.nativeEvent.isComposing)pick(hits[0][0]);
          }}/>
        {!query&&<kbd>/</kbd>}
      </label>
    </div>
    <div className="template-groups" role="group" aria-label="Filter templates">
      {groups.map(g=><button type="button" key={g} aria-pressed={group===g} onClick={()=>{setGroup(g);setPage(0)}}>{g}</button>)}
    </div>
    <div className="template-grid">
      {shown.map(([id,kind,title,label])=><button type="button" key={id} title={label} aria-label={label}
        aria-pressed={id===selected} onClick={()=>pick(id)} disabled={busy}>
        <div className="template-drawing"><Drawing id={id}/></div>
        <strong>{title}</strong><span>{kind}</span>
      </button>)}
      {!hits.length&&<p>No matching templates. <button className="studio-action" onClick={()=>{setQuery('');setGroup('All');setPage(0);search.current?.focus()}}>Clear filters</button></p>}
    </div>
    {hits.length>batch&&<nav className="template-nav" aria-label="Template pages">
      <button type="button" aria-label="Previous templates" disabled={!page} onClick={()=>setPage(page-1)}>‹</button>
      {Array.from({length:Math.ceil(hits.length/batch)},(_,i)=><button type="button"
        aria-label={'Template page '+(i+1)} key={i} aria-current={page===i?'page':undefined}
        onClick={()=>setPage(i)}>{i+1}</button>)}
      <button type="button" aria-label="Next templates" disabled={offset+batch>=hits.length} onClick={()=>setPage(page+1)}>›</button>
    </nav>}
  </section>;
}
