import {electrostaticStarter} from './projectStore';
import { lazy, Suspense, useCallback, useEffect, useRef, useState, type FormEvent } from 'react';
import { request } from './api';
import { SlantedGratingFields, type SlantedDesign } from './SlantedGratingFields';
import {MaterialFitFields} from './MaterialFitFields';
import {EtchedProfileFields} from './EtchedProfileFields';
import { StudioCommands } from './StudioCommands';
import {StudioHelp} from './StudioHelp';
import type {StudyChoice} from './StudyRecommendation';
const ToothTarget=lazy(()=>import('./ProjectDiffraction').then(m=>({default:m.ToothTarget})));
const GuideStarter=lazy(()=>import('./ProjectNativeGuide').then(m=>({default:m.GuideStarter})));
const StudyRecommendation=lazy(()=>import('./StudyRecommendation').then(m=>({default:m.StudyRecommendation})));
import { ProjectStorage } from './ProjectStorage';
import type { MaskContext } from './gdsModel';
import { scalarWaveStarter, vectorCellStarter, vectorEmeStarter, emeStarter, beamzPlanarStarter, stripModeStarter, slabModeStarter, finiteStripStarter, gapStarter, filmStarter, causalLayoutStarter, uniaxialLayoutStarter, dbrStarter, periodicStarter, routedStripStarter, isFieldStudy, downloadProject, recentProjects, writeProject, type Project, type StoredProject } from './projectStore';
import './studio.css';

const GeometryEditor = lazy(() => import('./GeometryEditor').then(module => ({default:module.GeometryEditor})));
const ProjectStudies = lazy(() => import('./ProjectStudies').then(module => ({default:module.ProjectStudies})));
type Theme = 'light' | 'dark';
const legacy = '?workspace=legacy';
const normalized = (obj: unknown) => JSON.stringify(obj, (_,v) => v && typeof v === 'object' && !Array.isArray(v) ? Object.fromEntries(Object.keys(v).sort().map(k=>[k,v[k]])) : v);
function Brand() {
  return <span className="studio-wordmark"><span className="studio-symbol" aria-hidden="true"><i/><i/><i/></span>IsoPhotonIX</span>;
}
function Session({ initial, theme, onLeave, onSelectFile, onUtility, onHelp }: {
  initial: StoredProject; theme: Theme; onLeave: () => void; onSelectFile: () => void; onUtility: () => void; onHelp:()=>void;
}) {
  const [project, setProject] = useState(initial.project);
  const current = useRef(project);
  const revision = useRef(initial.revision);
  const queue = useRef(Promise.resolve());
  const [saving, setSaving] = useState(false);
  const [persistError, setPersistError] = useState(initial.revision === 0 ? 'Recent project storage is unavailable. Download a project file to keep your edits.' : '');
  const [fileError, setFileError] = useState('');
  const waveBench=project.geometry.name==='Homogeneous scalar optical bench';
  const [page, setPage] = useState<'design'|'studies'|'recommend'>(waveBench?'studies':'design');
  const [choice,setChoice]=useState<{choice:StudyChoice;revision:number}>();
  const [visited, setVisited] = useState(waveBench);
  const [name, setName] = useState(project.name);
  const [commands, setCommands] = useState(false);
  const [sceneRequest, setSceneRequest] = useState(0);
  const findSolid = useCallback(() => {
    setPage('design');
    setSceneRequest(value => value + 1);
  }, []);
  const downloaded = useRef<Project | null>(null);
  const [, refresh] = useState(0);
  const [fileBusy, setFileBusy] = useState(false);
  function update(next: Project) {
    current.current = next; setProject(next); setSaving(true);
    queue.current = queue.current.then(async () => {
      try { revision.current = await writeProject(next, revision.current); setPersistError(''); }
      catch(e) { setPersistError((e as Error).message); }
      finally { if (current.current === next) setSaving(false); }
    });
  }
  function geometryUpdate(geometry:Project['geometry'],mask:MaskContext):Project {
    const {process: _process,gds_hierarchy: _hierarchy,...base}=current.current;
    return {...base,geometry,...mask,schema_version:mask.process?2:base.schema_version};
  }
  function rename() {
    const trimmed = name.trim();
    if (!trimmed || /[\u0000-\u001f\u007f]/.test(trimmed)) { setName(current.current.name); return; }
    setName(trimmed); if (trimmed !== current.current.name) update({...current.current, name: trimmed});
  }
  const save = useCallback(async () => {
    const snapshot = current.current;
    setFileError(''); setFileBusy(true);
    try {
      const valid = await request<Project>('/api/projects/validate', snapshot);
      downloadProject(valid); downloaded.current = snapshot; refresh(n => n + 1);
    } catch(e) { setFileError((e as Error).message); }
    finally { setFileBusy(false); }
  }, []);
  const canLeave = !saving && (!persistError || downloaded.current === project);
  useEffect(() => {
    function key(e: KeyboardEvent) {
      if (page==='design' && e.key==='/' && !e.ctrlKey && !e.metaKey && !e.altKey &&
          !e.defaultPrevented && !e.isComposing && !e.repeat && !document.querySelector('dialog[open]') &&
          e.target instanceof HTMLElement && !e.target.isContentEditable &&
          !e.target.closest('input, textarea, select, [role="textbox"]')) {
        e.preventDefault();
        findSolid();
        return;
      }
      if (!(e.ctrlKey || e.metaKey) || e.altKey) return;
      const key = e.key.toLowerCase();
      const modal=document.querySelector('dialog[open]');
      if(modal&&(!modal.classList.contains('command-dialog')||key!=='k')){
        if(['o','s','k'].includes(key))e.preventDefault();
        return;
      }
      if (key === 'k') { e.preventDefault(); setCommands(v=>!v); }
      if (key === 's') { e.preventDefault(); if (document.activeElement instanceof HTMLElement) document.activeElement.blur(); requestAnimationFrame(() => void save()); }
      if (key === 'o') { e.preventDefault(); if (canLeave) onSelectFile(); }
    }
    function unload(e: BeforeUnloadEvent) { if (!canLeave) { e.preventDefault(); e.returnValue=''; } }
    window.addEventListener('keydown', key); window.addEventListener('beforeunload',unload);
    return () => { window.removeEventListener('keydown',key); window.removeEventListener('beforeunload',unload); };
  }, [canLeave, save, onSelectFile, page, findSolid]);
  function studies() { setVisited(true); setPage('studies'); }
  return <>
    {commands && <StudioCommands close={()=>setCommands(false)} commands={[
      {label:'Open design',run:()=>setPage('design')}, {label:'Configure studies and inspect results',run:studies}, {label:'Find a study by measurement',run:()=>setPage('recommend')},
      {label:'Find a solid',shortcut:'/',run:findSolid},
      {label:'Save project file',shortcut:'Ctrl/⌘ S',run:save}, {label:'Open project file',shortcut:'Ctrl/⌘ O',run:onSelectFile,disabled:!canLeave},
      {label:'Studio help',run:onHelp}, {label:'Inspect local storage',run:onUtility}, {label:'Return to recent projects',run:onLeave,disabled:!canLeave},
    ]}/>}
    <header className="studio-head"><Brand/><button className="studio-action back" disabled={!canLeave} onClick={onLeave}>‹ Projects</button>
      <input className="studio-project-name" aria-label="Project name" maxLength={120} value={name} onChange={e => setName(e.target.value)} onBlur={rename} onKeyDown={e => { if(e.key==='Enter') e.currentTarget.blur(); }}/>
      <div className="head-actions"><button className="studio-action" aria-keyshortcuts="Control+K Meta+K" title="Search commands (Ctrl/⌘+K)" onClick={()=>setCommands(true)}>Commands</button><button className="studio-action" onClick={onUtility}>Storage</button><button className="studio-action" data-studio-help onClick={onHelp}>Help</button><button className="studio-action" disabled={!canLeave} onClick={onSelectFile}>Open file</button>
      <button className="studio-action primary" onClick={save} disabled={fileBusy}>Save project file</button></div></header>
    <main className="studio-main"><div className="studio-tabs"><nav aria-label="Project workspace"><button aria-pressed={page==='design'} onClick={() => setPage('design')}>Design</button>
      <button aria-pressed={page==='studies'} onClick={studies}>Studies &amp; results</button>
      <button aria-pressed={page==='recommend'} onClick={()=>setPage('recommend')}>Find a study</button></nav><span role="status">{saving ? 'Saving in this browser…' : persistError ? 'Download to preserve edits' : 'Saved in this browser'}</span></div>
    {(persistError || fileError) && <p className="studio-error" role="alert">{persistError || fileError}</p>}
    <div hidden={page!=='design'}><Suspense fallback={<p role="status">Opening geometry editor…</p>}><GeometryEditor project={{ id:project.id,geometry:project.geometry,theme,mask:{process:project.process,gds_hierarchy:project.gds_hierarchy},
        sceneRequest,materialLibrary:[...(project.material_fit?[project.material_fit]:[]),...(project.material_library??[])],
        onImportFit:async(geometry,mask,inputs,solids,exploratory)=>{
          const before=current.current;
          const next=await request<Project>('/api/materials/fit/assign',{project:geometryUpdate(geometry,mask),inputs,object_ids:solids,allow_failed_fit:exploratory});
          if(current.current!==before)throw Error('The design changed while the fit was being checked. Review the selected solid and try again.');
          update(next);return next.geometry;
        },
        onCheckMask:async(geometry,mask)=>{await request<Project>('/api/projects/validate',geometryUpdate(geometry,mask));},
        onChange:(geometry,mask)=>update(geometryUpdate(geometry,mask)),onStudy:studies }}
      slabConfig={{length_um:8,height_um:4,core_width_um:.5,core_index:3.48}} onSimulation={studies}/></Suspense></div>
    {page==='recommend'&&<Suspense fallback={<p role="status">Opening measurement choices…</p>}><StudyRecommendation project={project}
      onDesign={()=>setPage('design')} onChoose={value=>{setChoice(old=>({choice:value,revision:(old?.revision??0)+1}));studies();}}/></Suspense>}
    {visited && <div hidden={page!=='studies'}><Suspense fallback={<p role="status">Opening studies…</p>}><ProjectStudies key={choice?.revision??0} initialChoice={choice?.choice} project={project} onChange={list=>update({...current.current,schema_version:list.some(s=>!isFieldStudy(s))?2:current.current.schema_version,studies:list})}/></Suspense></div>}
    <footer className="studio-foot"><span>Length unit · µm</span><a href={legacy}>Reference studies &amp; earlier tools ↗</a></footer></main>
  </>;
}

export default function ProjectStudio() {
  const [opened,setOpened] = useState<StoredProject | null>(null);
  const [recents,setRecents] = useState<StoredProject[]>([]);
  const [name,setName] = useState('');
  const [template,setTemplate] = useState('empty');
  const [guideTarget,setGuideTarget]=useState('');
  const [fitted,setFitted]=useState<Project|null>(null);
  const [etched,setEtched]=useState<Project|null>(null);
  const [toothTarget,setToothTarget]=useState<'cpu'|'gpu'|''>('');
  const [slanted,setSlanted]=useState<SlantedDesign|null>(null);
  const [frontPairs,setFrontPairs]=useState(3),[rearPairs,setRearPairs]=useState(3);
  const [busy,setBusy] = useState(false);
  const [error,setError] = useState('');
  const [warning,setWarning] = useState('');
  const [storage,setStorage] = useState(false);
  const [help,setHelp] = useState(false);
  const helpSource=useRef<HTMLElement|null>(null);
  function openHelp(){
    helpSource.current=document.activeElement instanceof HTMLElement?document.activeElement:null;
    setHelp(true);
  }
  function closeHelp(){
    setHelp(false);
    requestAnimationFrame(()=>{
      const source=helpSource.current;
      if(source?.isConnected&&source!==document.body)source.focus();
      else document.querySelector<HTMLButtonElement>('[data-studio-help]')?.focus();
    });
  }
  const [theme,setTheme] = useState<Theme>(() => { try {return localStorage.getItem('isophotonix.theme') === 'dark' ? 'dark' : 'light';} catch {return 'light';} });
  const file = useRef<HTMLInputElement>(null);
  useEffect(() => {
    let active = true;
    if (!opened) recentProjects().then(r=>{ if(active) setRecents(r); }).catch(e=>{if(active) setWarning('Recent projects unavailable: ' + e.message);});
    return () => { active=false; };
  },[opened]);
  const selectFile = useCallback(()=>file.current?.click(),[]);
  useEffect(() => {
    if(opened) return;
    function key(e: KeyboardEvent) { if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase()==='o') {e.preventDefault();if(!document.querySelector('dialog[open]'))selectFile();} }
    window.addEventListener('keydown',key); return ()=>window.removeEventListener('keydown',key);
  },[opened,selectFile]);
  async function enter(project: Project) {
    let revision=0;
    try {
      const old=(await recentProjects()).find(r=>r.project.id===project.id);
      if(old && normalized(old.project)===normalized(project)) {setWarning('');setOpened(old);return;}
      if(old) {project={...project,id:crypto.randomUUID()};setWarning('Opened a separate copy. The existing recent project is preserved.');}
      revision=await writeProject(project,0);
    } catch(e) {setWarning('This project is open in memory. Download a file to keep it. ' + (e as Error).message);}
    setOpened({project,revision,savedAt:Date.now()});
  }
  async function create(e: FormEvent) {
    e.preventDefault(); if(!name.trim()) return;
    setBusy(true);setError('');setWarning('');
    try {
      if(template==='guide'){
        if(!guideTarget)throw Error('Choose an available waveguide target.');
        const [solver,device]=guideTarget.split('/');
        const config=await request<Record<string,unknown>>('/api/example3d');
        const project=await request<Project>('/api/projects/validate',{...config,solver,device});
        const settings=project.studies[0]?.settings;
        if(settings?.study_type!=='waveguide-3d'||settings.device!==device||settings.solver!==solver)
          throw Error('The current waveguide project does not preserve your execution target.');
        await enter({...project,name:name.trim(),id:crypto.randomUUID()});
        return;
      }
      if(template==='fit'){
        if(!fitted) throw Error('Evaluate the material and prepare its study first.');
        await enter({...fitted,name:name.trim(),id:crypto.randomUUID()});return;
      }
      if(template==='etched'){
        if(!etched) throw Error('Preview the etch and select Meep CPU first.');
        await enter({...etched,name:name.trim(),id:crypto.randomUUID()});return;
      }
      if(template==='straight-tooth'){
        if(!toothTarget)throw Error('Choose an available local diffraction target.');
        const example=await request<Project>('/api/periodic/example?benchmark=straight-tooth&device='+toothTarget);
        await enter({...example,name:name.trim(),id:crypto.randomUUID()});
        return;
      }
      if(template==='slanted'){
        if(!slanted) throw Error('Choose the geometry parameters and an execution target.');
        const example=await request<Project>('/api/periodic/slanted/project',slanted);
        await enter({...example,name:name.trim(),id:crypto.randomUUID()});
        return;
      }
      const starters: Record<string, typeof finiteStripStarter> = {electrostatic:electrostaticStarter, wave:scalarWaveStarter, vectorCell:vectorCellStarter, vectorEme:()=>vectorEmeStarter('step'), vectorLossy:()=>vectorEmeStarter('lossy'), eme:()=>emeStarter('step'), emeTaper:()=>emeStarter('taper'), beamz:beamzPlanarStarter, beamzWide:()=>beamzPlanarStarter('wide-gap'), beamzWeak:()=>beamzPlanarStarter('weak-insert'), vector:stripModeStarter, modes: slabModeStarter, strip: finiteStripStarter, gap: gapStarter, route: routedStripStarter, film: filmStarter, causal:causalLayoutStarter,uniaxial:uniaxialLayoutStarter, periodic:()=>periodicStarter('te'),blazed:()=>periodicStarter('tm'), dbr:()=>dbrStarter(frontPairs,rearPairs)};
      const starter = starters[template];
      const geometry = starter ? await starter() : undefined;
      await enter(await request<Project>('/api/projects/new',{name:name.trim(),geometry}));
    }
    catch(e) {setError((e as Error).message);}
    finally {setBusy(false);}
  }
  async function openFile(f?: File) {
    if(!f) return;
    setBusy(true);setError('');setWarning('');
    try {
      if(f.size>4*1024*1024) throw new Error('Project files must fit within 4 MiB.');
      const response=await fetch('/api/projects/validate',{method:'POST',headers:{'Content-Type':'application/json'},body:f});
      const result=await response.json();
      if(!response.ok) throw new Error(typeof result.detail==='string' ? result.detail : JSON.stringify(result.detail));
      await enter(result as Project);
    } catch(e) {setError('Could not open project. ' + (e as Error).message);}
    finally {setBusy(false);if(file.current) file.current.value='';}
  }
  function home() {setOpened(null);setName('');setError('');setWarning('');}
  function toggle() {const next=theme==='light'?'dark':'light';setTheme(next);try {localStorage.setItem('isophotonix.theme',next);}catch {/* Theme remains active for this session. */}}
  return <div className="studio" data-theme={theme}>
    <input hidden ref={file} type="file" accept=".json,application/json" aria-label="Open project file" onChange={e=>void openFile(e.target.files?.[0])}/>
    {(warning || error) && <div className={error?'studio-error':'studio-warning'} role={error?'alert':'status'}>{error || warning}<button onClick={()=>{setWarning('');setError('');}} aria-label="Dismiss project message">×</button></div>}
    {opened ? <Session key={opened.project.id} initial={opened} theme={theme} onLeave={home} onSelectFile={selectFile} onUtility={()=>setStorage(true)} onHelp={openHelp}/> : <>
      <header className="studio-head"><Brand/><div className="head-actions"><button className="studio-action" data-studio-help onClick={openHelp}>Help</button><button className="studio-action" onClick={()=>setStorage(true)}>Local storage</button><button className="studio-action" onClick={toggle}>{theme==='light'?'Dark':'Light'} appearance</button></div></header>
      <main className="studio-home"><h1>Projects</h1>
      <div className="project-actions"><section className="studio-card"><h2>New project</h2><form className="studio-form" onSubmit={create}>
        <label>Project name<input placeholder="Untitled photonic circuit" required maxLength={120} value={name} onChange={e=>setName(e.target.value)}/></label>
        <label>Starting geometry<select value={template} onChange={e=>{setToothTarget('');setGuideTarget('');setTemplate(e.target.value);}}><option value="empty">Empty 3D layout</option><option value="strip">Strip waveguide</option><option value="guide">3D waveguide fields · Meep or FDTDX</option><option value="gap">Two-port waveguide gap</option><option value="route">Offset waveguides to route</option><option value="fit">Measured material · film or 3D ridge</option><option value="film">Dispersive planar film</option><option value="electrostatic">Dielectric-loaded electrodes · capacitance</option><option value="wave">Scalar wave optics · beam and pupil</option><option value="vectorCell">Doubly periodic post · polarization conversion</option><option value="vectorEme">Finite-height step · full-vector eigenmode expansion</option><option value="vectorLossy">Lossy finite-height strip · full-vector modes</option><option value="eme">Dielectric step · eigenmode expansion</option><option value="emeTaper">Segmented taper · eigenmode expansion</option><option value="beamz">Planar waveguide pulse and gap</option><option value="beamzWide">Wide planar waveguide with a 125 nm gap</option><option value="beamzWeak">Wide planar waveguide with a weak index step</option><option value="vector">Full-vector mode of a rectangular strip</option><option value="modes">Guided modes of a dielectric slab</option><option value="dbr">DBR laser cavity</option><option value="causal">Patterned 3D dispersive guide</option><option value="uniaxial">Patterned anisotropic guide</option><option value="periodic">Periodic diffraction cell</option><option value="blazed">Multilevel blazed diffraction grating</option><option value="etched">Etched strip or rib</option><option value="slanted">Slanted surface-relief grating</option><option value="straight-tooth">Straight grating tooth · TE diffraction</option></select></label>
        {template==='straight-tooth'&&<Suspense fallback={null}><ToothTarget onChange={setToothTarget}/></Suspense>}
        {template==='fit'&&<MaterialFitFields change={setFitted}/>}
        {template==='guide'&&<Suspense fallback={<p role="status">Opening waveguide settings…</p>}><GuideStarter ready={setGuideTarget}/></Suspense>}
        {template==='etched'&&<EtchedProfileFields change={setEtched}/>}
        {template==='slanted'&&<SlantedGratingFields change={setSlanted}/>}
        {template==='dbr'&&<div className="field-grid"><label>Front mirror pairs<select value={frontPairs} onChange={e=>setFrontPairs(Number(e.target.value))}><option>2</option><option>3</option></select></label>
          <label>Rear mirror pairs<select value={rearPairs} onChange={e=>setRearPairs(Number(e.target.value))}><option>2</option><option>3</option></select></label></div>}
        <button className="studio-action primary" disabled={busy || !name.trim() || (template==='guide'&&!guideTarget) || (template==='straight-tooth'&&!toothTarget) || (template==='etched'&&!etched) || (template==='fit'&&!fitted)}>Create project</button></form></section>
        <section className="studio-card open-card"><h2>Open project</h2><p>Open a local project file, geometry document, finite-layout field study or two-port study.</p>
        <button className="studio-action" onClick={selectFile} disabled={busy}>Choose file…</button></section></div>
        <section className="studio-recent"><h2>Recent projects</h2><p className="studio-muted">Saved in this browser on this device.</p>
        {recents.length ? <ul>{recents.map(r=><li key={r.project.id}><button onClick={()=>{setOpened(r);setWarning('');setError('');}}><strong>{r.project.name}</strong><span>{r.project.geometry.objects.length} solids · {r.project.studies.length} studies</span><time dateTime={new Date(r.savedAt).toISOString()}>{new Date(r.savedAt).toLocaleString()}</time></button></li>)}</ul> : <p className="recent-empty">Your projects will appear here after you create or open one.</p>}</section>
        <footer className="studio-foot"><span>IsoPhotonIX · Local photonics studio</span><a href={legacy}>Reference studies &amp; earlier tools ↗</a></footer></main></>}
    {help&&<StudioHelp close={closeHelp} openProject={opened?undefined:async project=>{
      await enter({...project,id:crypto.randomUUID()});setHelp(false);
    }} startExample={opened?undefined:()=>{
      setTemplate('eme');setName(old=>old.trim()?old:'Dielectric step');setHelp(false);
      requestAnimationFrame(()=>document.querySelector<HTMLInputElement>('.studio-home input[placeholder]')?.focus());
    }}/>}
    {storage && <ProjectStorage onClose={()=>setStorage(false)}/>}
  </div>;
}
