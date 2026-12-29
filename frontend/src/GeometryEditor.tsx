import { useEffect, useLayoutEffect, useMemo, useRef, useState, type CSSProperties } from 'react';
import { GeometryViewport } from './GeometryViewport';
import { StudioScene } from './StudioScene';
import { GeometryStage } from './PlanSketch';
import { Study3DPanel } from './Study3DPanel';
import { PublicBenchmarks } from './PublicBenchmarks';
import { ModalPorts } from './ModalPorts';
import { finiteStripStarter } from './projectStore';
import { CodeExport } from './CodeExport';
import { ComponentLibrary } from './ComponentLibrary';
import { PortAlignment } from './PortAlignment';
import {ImportMeasuredMaterial} from './ImportMeasuredMaterial';
import type {MaterialOrigin} from './projectStore';
import { MaterialEditor } from './MaterialEditor';
import { MaskExchange } from './MaskExchange';
import type { MaskContext } from './gdsModel';
import { PolygonEditor } from './PolygonEditor';
import { createGeometryObject, createGeometryTemplate, createSlabPreview, parseGeometryDocument, detachComponent, upgradeToV2, GEOMETRY_LIMITS,
  serializeGeometryDocument, validateGeometryDocument, type GeometryDocument, type GeometryObject, type Vec3 } from './geometryModel';
import { commitDesign, deleteSelection, initialHistory, initialSelection, redoDesign, selectObject, undoDesign } from './designHistory';
import { DRAFT_KEY, LEGACY_DRAFT_KEY, HISTORY_KEY, LEGACY_HISTORY_KEY, packHistory, unpackHistory } from './designRecovery';
import './geometryEditor.css';

function savedDraft() {
  return localStorage.getItem(DRAFT_KEY) ?? localStorage.getItem(LEGACY_DRAFT_KEY);
}
type SlabConfig = { length_um: number; height_um: number; core_width_um: number; core_index: number };
function initialDraft() {
  let stored: string | null = null;
  try {
    stored = savedDraft();
    const draft: GeometryDocument = stored ? { ...parseGeometryDocument(stored), mode: 'draft-3d' } : createGeometryTemplate('ring');
    let history = initialHistory(draft);
    try {
      const navigation = performance.getEntriesByType('navigation')[0] as PerformanceNavigationTiming | undefined;
      // A new tab may receive a copy of its opener's sessionStorage. Only resume this tab on reload.
      if (navigation?.type === 'reload' && stored) history = unpackHistory(sessionStorage.getItem(HISTORY_KEY) ?? sessionStorage.getItem(LEGACY_HISTORY_KEY), stored, draft);
      else sessionStorage.removeItem(HISTORY_KEY);
    } catch { /* The validated draft remains usable if the tab has no session storage. */ }
    return { history, warning: '', stored };
  } catch {
    return { history: initialHistory(createGeometryTemplate('ring')), warning: 'The saved browser draft could not be loaded. It has not been overwritten. Edit or import a valid design to start a new draft.', stored };
  }
}

function NumericInput({ label, value, onCommit, unit = 'µm', step = .1 }: {
  label: string; value: number; onCommit: (value: number) => void; unit?: string; step?: number;
}) {
  const [text, setText] = useState(String(value));
  const cancelled = useRef(false);
  useEffect(() => setText(String(value)), [value]);
  function commit() {
    if (!cancelled.current && text !== String(value)) onCommit(text.trim() ? Number(text) : NaN);
    cancelled.current = false;
    setText(String(value));
  }
  return <label className="parameter"><span>{label}</span><div className="input-wrap">
    <input aria-label={label} type="number" step={step} value={text} onChange={e => setText(e.target.value)}
      onBlur={commit} onKeyDown={e => { if (e.key === 'Enter') e.currentTarget.blur(); if (e.key === 'Escape') { cancelled.current = true; e.currentTarget.blur(); } }}/>
    <span>{unit}</span></div></label>;
}

function TextInput({ label, value, onCommit }: { label: string; value: string; onCommit: (value: string) => void }) {
  const [text, setText] = useState(value);
  const cancelled = useRef(false);
  useEffect(() => setText(value), [value]);
  return <input className="geo-text-input" aria-label={label} maxLength={80} value={text} onChange={e => setText(e.target.value)}
    onBlur={() => { if (!cancelled.current && text !== value) onCommit(text); cancelled.current = false; setText(value); }}
    onKeyDown={e => { if (e.key === 'Enter') e.currentTarget.blur(); if (e.key === 'Escape') { cancelled.current = true; e.currentTarget.blur(); } }}/>
}

type ProjectGeometry = {
  id: string; geometry: GeometryDocument; mask: MaskContext;
  sceneRequest: number;
  onChange: (geometry: GeometryDocument, mask: MaskContext) => void;
  materialLibrary?:MaterialOrigin[];
  onImportFit?:(geometry:GeometryDocument,mask:MaskContext,inputs:unknown,solids:string[],exploratory:boolean)=>Promise<GeometryDocument>;
  onCheckMask: (geometry: GeometryDocument, mask: MaskContext) => Promise<void>;
  theme: 'light' | 'dark'; onStudy: () => void;
};
export function GeometryEditor({ slabConfig, onSimulation, project }: { slabConfig: SlabConfig; onSimulation: () => void; project?: ProjectGeometry }) {
  const [initial] = useState(() => {
    if (!project) return initialDraft();
    let history = initialHistory(project.geometry);
    try {
      history = unpackHistory(sessionStorage.getItem('isophotonix.history.' + project.id),
        serializeGeometryDocument(project.geometry), project.geometry);
    } catch { /* The saved geometry remains available without tab history. */ }
    return { history, warning: '', stored: null };
  });
  const [history, setHistory] = useState(initial.history);
  const { document: scene, selectedId } = history.present;
  const editorRef = useRef<HTMLDivElement>(null);
  function setSelectedId(id: string | null) { setHistory(old => selectObject(old, id)); }
  const [message, setMessage] = useState(initial.warning);
  const [error, setError] = useState('');
  const [saveState, setSaveState] = useState('Browser draft · export JSON to keep a portable copy');
  const [autosavePaused, setAutosavePaused] = useState(false);
  const [resetKey, setResetKey] = useState(0);
  const [studyMode,setStudyMode] = useState<'fields'|'modal'>('fields');
  const [libraryEdit,setLibraryEdit] = useState(0);
  const [familyNames,setFamilyNames] = useState<Record<string,string>>({});
  const [sceneOpen, setSceneOpen] = useState(true);
  const [inspectorOpen, setInspectorOpen] = useState(true);
  const [sceneWidth, setSceneWidth] = useState(230);
  const [inspectorWidth, setInspectorWidth] = useState(250);
  const [addKind, setAddKind] = useState<GeometryObject['kind']>('box');
  const importRef = useRef<HTMLInputElement>(null);
  const changed = useRef(false);
  const paused = useRef(false);
  const lastStored = useRef(initial.stored);
  const selected = scene.objects.find(object => object.id === selectedId);
  const component = scene.components?.find(instance => instance.id === selected?.component_id);
  const selectionName = component ? familyNames[component.family] ?? component.family : selected?.name;
  const searchRef = useRef<HTMLInputElement>(null);
  const [isolation,setIsolation] = useState<'solid'|'component'>();
  const previewIds = useMemo(() => {
    if (!selected || !isolation) return;
    return new Set(isolation==='component' && component ? component.object_ids : [selected.id]);
  },[isolation,selected,component]);
  // This projection is for rendering only. Keep edits, exports and undo on the complete scene.
  const viewport = useMemo(() => !previewIds ? scene : {
    ...scene, objects:scene.objects.map(o=>({...o,visible:previewIds.has(o.id)})),
  },[previewIds,scene]);
  useEffect(() => { setIsolation(undefined); },[resetKey]);
  useEffect(() => {
    if (!selected) setIsolation(undefined);
    else if (!component && isolation==='component') setIsolation('solid');
  },[selected,component,isolation]);
  const handledRequest = useRef(0);
  useLayoutEffect(() => {
    if (!project?.sceneRequest || handledRequest.current===project.sceneRequest) return;
    if (!sceneOpen) { setSceneOpen(true); return; }
    handledRequest.current = project.sceneRequest;
    searchRef.current?.focus();
    searchRef.current?.select();
  },[project?.sceneRequest,sceneOpen]);

  function inspectFieldStudy() {
    if (project) { project.onStudy(); return; }
    setStudyMode('fields');
    requestAnimationFrame(() => document.getElementById('geometry-studies')?.scrollIntoView({ behavior: 'smooth' }));
  }

  function pauseAutosave() {
    // Pause synchronously as well as visually, before any pending scene effect can save.
    paused.current = true;
    setAutosavePaused(true);
    setSaveState('Autosave paused · another tab changed the saved draft');
  }

  useEffect(() => {
    if (project) return;
    const onStorage = (event: StorageEvent) => {
      if (event.key !== DRAFT_KEY && event.key !== LEGACY_DRAFT_KEY && event.key !== null) return;
      try {
        if (event.storageArea && event.storageArea !== localStorage) return;
        // Ignore stale events after an explicit save, and unrelated localStorage clears.
        if (savedDraft() === lastStored.current) return;
      } catch { /* Conservatively preserve the open design if storage cannot be checked. */ }
      pauseAutosave();
    };
    window.addEventListener('storage', onStorage);
    return () => window.removeEventListener('storage', onStorage);
  }, []);

  function saveCheckpoint() {
    try {
      const checkpoint = packHistory(history);
      if (!checkpoint) throw new Error('Current design exceeds the tab history budget.');
      sessionStorage.setItem(HISTORY_KEY, checkpoint.text);
      setSaveState(checkpoint.trimmed ? 'Draft saved · recent edits recoverable on reload' : 'Draft and undo history saved in this tab');
    } catch {
      try { sessionStorage.removeItem(HISTORY_KEY); } catch { /* Storage may be disabled. */ }
      setSaveState('Draft saved · undo available until reload');
    }
  }

  useEffect(() => {
    if (project || !changed.current || paused.current) return;
    try {
      // Check before writing too: the other tab's storage event may still be queued.
      const current = savedDraft();
      if (current !== lastStored.current) { pauseAutosave(); return; }
      const serialized = serializeGeometryDocument(scene);
      if (serialized !== localStorage.getItem(DRAFT_KEY)) localStorage.setItem(DRAFT_KEY, serialized);
      lastStored.current = serialized;
    } catch {
      setSaveState('Browser storage unavailable · export JSON to save this design');
      return;
    }
    saveCheckpoint();
  }, [history]);

  const [maskContext,setMaskContext] = useState<MaskContext>(()=>project?.mask??{});
  const maskByDocument = useRef(new WeakMap<GeometryDocument,MaskContext>());
  const maskRef = useRef(maskContext);
  const published = useRef(scene);
  useLayoutEffect(() => {
    if (published.current === scene) return;
    maskByDocument.current.set(published.current,maskRef.current);
    published.current = scene;
    const next=maskByDocument.current.get(scene)??{process:maskRef.current.process};
    maskRef.current=next;setMaskContext(next);
    project?.onChange(scene,next);
  }, [scene, project]);

  useEffect(() => {
    if (!project || !changed.current) return;
    try {
      const key = 'isophotonix.history.' + project.id;
      const checkpoint = packHistory(history);
      if (checkpoint) sessionStorage.setItem(key, checkpoint.text);
      else sessionStorage.removeItem(key);
    } catch { /* The project store saves geometry independently of tab history. */ }
  }, [history, project?.id]);

  function resumeSaving() {
    try {
      const serialized = serializeGeometryDocument(scene);
      localStorage.setItem(DRAFT_KEY, serialized);
      lastStored.current = serialized;
      changed.current = true;
      paused.current = false;
      setAutosavePaused(false);
      saveCheckpoint();
      setMessage('This design is now the saved browser draft. Autosave resumed.');
    } catch {
      setSaveState('Browser storage unavailable · export JSON to save this design');
      setError('The browser draft could not be saved. Export geometry to keep a portable copy.');
    }
  }

  function apply(candidate: GeometryDocument, text = '', selection?: string | null) {
    try {
      const document = validateGeometryDocument(candidate);
      changed.current = true;
      setHistory(old => commitDesign(old, document, selection));
      setError(''); setMessage(text);
      return true;
    } catch (reason) { setError((reason as Error).message); return false; }
  }
  async function applyMask(next:MaskContext, imported?:GeometryDocument) {
    const candidate=imported ? validateGeometryDocument(imported) : scene;
    await project?.onCheckMask(candidate,next);
    if(published.current!==scene || maskRef.current!==maskContext) throw Error('The design or layer map changed while checking the file.');
    if(!imported || serializeGeometryDocument(scene)===serializeGeometryDocument(candidate)) {
      maskByDocument.current.set(scene,next);maskRef.current=next;setMaskContext(next);project?.onChange(scene,next);
    } else {
      maskByDocument.current.set(candidate,next);changed.current=true;
      setHistory(old=>commitDesign(old,candidate,initialSelection(candidate)));
      setResetKey(key=>key+1);
    }
    setMessage(imported?'GDS import applied to this design.':'Reviewed process layer map applied.');
  }
  function applyLayout(document: GeometryDocument, text: string, selection: string | null, fit: boolean) {
    if (!apply(document, text, selection)) return false;
    if (fit) setResetKey(key => key + 1);
    return true;
  }
  function editObject(patch: Partial<GeometryObject>) {
    if (!selected) return false;
    const detached = detachComponent(scene, selected.id);
    return apply({ ...detached, mode: 'draft-3d', objects: detached.objects.map(object => {
      if(object.id !== selectedId)return object;
      const next = { ...object, ...patch };
      // Direct scalar editing explicitly leaves the shared material model.
      if('refractive_index' in patch)delete next.material_id;
      return next;
    }) }, selected.component_id ? 'Component converted to editable solids before the manual change. Undo restores its recipe.' : '');
  }
  function undo() {
    changed.current = true;
    setHistory(undoDesign);
    setError(''); setMessage('Previous design restored.');
  }
  function redo() {
    changed.current = true;
    setHistory(redoDesign);
    setError(''); setMessage('Design change reapplied.');
  }
  function replace(document: GeometryDocument, text: string) {
    if (apply(document, text, initialSelection(document))) setResetKey(key => key + 1);
  }
  async function openStrip() {
    const expected = scene;
    try {
      const strip = project ? await finiteStripStarter() : createGeometryTemplate('strip');
      if (project && published.current !== expected) return;
      replace(strip, 'Strip template opened. Undo restores your previous design.');
    } catch (reason) { setError((reason as Error).message); }
  }
  function addObject() {
    const object = createGeometryObject(addKind);
    const target = addKind === 'polygon' ? upgradeToV2(scene) : scene;
    apply({ ...target, mode: 'draft-3d', objects: [...target.objects, object] }, `${object.name} added at the origin.`, object.id);
  }
  function duplicate() {
    if (!selected) return;
    const detached = detachComponent(scene,selected.id);
    const object = { ...detached.objects.find(item=>item.id===selected.id)!, id: createGeometryObject(selected.kind).id, name: `${selected.name.slice(0, 70)} copy` };
    apply({ ...detached, mode: 'draft-3d', objects: [...detached.objects, object] }, 'Solid duplicated in place. Change its position to separate it; component recipes are detached before manual duplication.', object.id);
  }
  function remove() {
    if (!selected) return;
    apply(deleteSelection(scene, selected.id), `${selectionName} deleted. Undo restores the ${component ? 'component, ports and saved connections' : 'object'}.`, null);
  }
  useEffect(() => {
    function onKey(event: KeyboardEvent) {
      const editor = editorRef.current;
      const target = event.target;
      if (!editor || editor.closest('[hidden]') || event.defaultPrevented || event.isComposing || event.repeat || event.altKey) return;
      if (!(target instanceof Element)) return;
      if (event.key==='Escape' && isolation && !event.ctrlKey && !event.metaKey &&
          !document.querySelector('dialog[open]') &&
          (target===document.body || editor.contains(target) && target.closest('.geo-workspace') &&
           (!target.closest('input, textarea, select, [contenteditable], [data-sketch-history="active"]') || target===searchRef.current))) {
        event.preventDefault();
        setIsolation(undefined);
        return;
      }
      if (target.closest('input, textarea, select, [contenteditable]:not([contenteditable="false"]), [role="textbox"], .polygon-editor, .material-editor, [data-sketch-history="active"]')) return;
      if (target !== window.document.body && (!editor.contains(target) || !target.closest('.geo-workspace, .geo-document-bar, .port-alignment'))) return;
      const mod = event.ctrlKey || event.metaKey;
      const key = event.key.toLowerCase();
      if (mod && key === 'z' && !event.shiftKey && history.past.length) {
        event.preventDefault(); undo();
      } else if (mod && ((key === 'z' && event.shiftKey) || (key === 'y' && !event.shiftKey)) && history.future.length) {
        event.preventDefault(); redo();
      } else if (!mod && !event.shiftKey && (key === 'delete' || key === 'backspace') && selected) {
        if (target.closest('.studio-scene') && !target.closest('.geo-object-select')) return;
        event.preventDefault(); remove();
      }
    }
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  });
  function exportDesign() {
    const url = URL.createObjectURL(new Blob([serializeGeometryDocument(scene)], { type: 'application/json' }));
    const link = document.createElement('a'); link.href = url; link.download = 'isophotonix-geometry.json'; link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    setMessage('Geometry exported. This file contains a design, not a simulated result.');
  }
  async function importDesign(file?: File) {
    if (!file) return;
    try {
      if (file.size > GEOMETRY_LIMITS.maxJsonBytes) throw new Error('Geometry files must be smaller than 1 MB.');
      replace({ ...parseGeometryDocument(await file.text()), mode: 'draft-3d' }, 'Geometry imported as a design draft. Undo restores your previous design.');
    } catch (reason) { setError(`Import failed: ${(reason as Error).message}`); }
    if (importRef.current) importRef.current.value = '';
  }
  function vectorInputs(label: string, vector: Vec3, onCommit: (vector: Vec3) => void) {
    return <div className="geo-vector">{(['x', 'y', 'z'] as const).map(axis => <NumericInput key={axis} label={`${label} ${axis.toUpperCase()}`} value={vector[axis]} onCommit={value => onCommit({ ...vector, [axis]: value })}/>)}</div>;
  }
  return <div className="geometry-editor" ref={editorRef}>
    {!project && <div className="geo-intro"><div><span className="eyebrow">YOUR LOCAL PHOTONICS STUDIO</span><h1>Design in three dimensions.</h1><p>Build, inspect, and keep your geometry. Every dimension is in micrometres.</p></div><span className="geo-stage">GEOMETRY WORKSPACE · PREVIEW</span></div>}
    <ComponentLibrary document={scene} selectedId={selectedId} editRequest={libraryEdit} onFamilies={setFamilyNames} onStudy={inspectFieldStudy} onApply={applyLayout}/>
    <div className="geo-document-bar">
      <label className="geo-document-name"><span>DESIGN</span><TextInput label="Design name" value={scene.name} onCommit={name => apply({ ...scene, name })}/></label>
      <div className="geo-file-actions"><button className="button secondary compact" onClick={() => importRef.current?.click()}>Import geometry</button><button className="button primary compact" onClick={exportDesign}>Export geometry</button><CodeExport value={scene} kind="geometry"/>{!project && <button className="button secondary compact" onClick={()=>{setStudyMode('modal');setTimeout(()=>document.getElementById('geometry-studies')?.scrollIntoView({behavior:'smooth'}),0);}}>3D ports &amp; S-matrix</button>}<input ref={importRef} type="file" hidden aria-label="Import geometry file" accept=".json,application/json" onChange={e => importDesign(e.target.files?.[0])}/></div>
    </div>
    {autosavePaused && <div className="geo-message error-banner" role="alert"><span>Another tab changed the saved draft. Your current design is still open. Export it or choose Save this draft to resume saving.</span><button className="button secondary compact" onClick={resumeSaving}>Save this draft</button></div>}
    {error && <div className="geo-message error-banner" role="alert"><span>{error} The last valid geometry is retained.</span><button aria-label="Dismiss geometry error" onClick={() => setError('')}>×</button></div>}
    <PortAlignment scene={scene} selected={component} selectedId={selectedId} names={familyNames} onApply={applyLayout}/>
    <MaskExchange scene={scene} context={maskContext} apply={applyMask}/>
    {project && <details className="panel-controls"><summary>Workspace panels</summary><div>
      <label><input type="checkbox" checked={sceneOpen} onChange={e=>setSceneOpen(e.target.checked)}/> Scene</label>
      <label>Scene width <input type="range" min={170} max={340} step={10} value={sceneWidth} onChange={e=>setSceneWidth(Number(e.target.value))} disabled={!sceneOpen}/></label>
      <label><input type="checkbox" checked={inspectorOpen} onChange={e=>setInspectorOpen(e.target.checked)}/> Inspector</label>
      <label>Inspector width <input type="range" min={190} max={360} step={10} value={inspectorWidth} onChange={e=>setInspectorWidth(Number(e.target.value))} disabled={!inspectorOpen}/></label>
    </div></details>}
    <div className="geo-workspace" data-scene={sceneOpen} data-inspector={inspectorOpen} style={project ? {'--scene-width':sceneWidth+'px','--inspector-width':inspectorWidth+'px'} as CSSProperties : undefined}>
      <aside className="panel geo-tree-panel" hidden={!!project && !sceneOpen}>
        <div className="panel-heading"><h2>Scene</h2><span className="tag">{scene.objects.length} objects</span></div>
        <div className="geo-template-list"><h3>{project ? 'Geometry templates' : 'START FROM A DESIGN'}</h3>
          <button onClick={openStrip}><span aria-hidden="true">━</span><div>Strip waveguide<small>A finite dielectric guide</small></div></button>
          <button onClick={() => replace(createGeometryTemplate('coupler'), 'Coupler template opened. Undo restores your previous design.')}><span aria-hidden="true">═</span><div>Directional coupler<small>Two guides with an editable gap</small></div></button>
          <button onClick={() => replace(createGeometryTemplate('ring'), 'Ring template opened. Undo restores your previous design.')}><span aria-hidden="true">◎</span><div>Ring & bus<small>An annulus beside a straight guide</small></div></button>
        </div>
        {!!scene.components?.length && <label className="geo-component-picker">Select component
          <select aria-label="Select component" value={component?.id ?? ''} onChange={event => {
            const instance = scene.components?.find(item => item.id === event.target.value);
            setSelectedId(instance?.object_ids[0] ?? null);
          }}>
            <option value="">Choose a component</option>
            {scene.components.map((item, index) => <option key={item.id} value={item.id}>{index + 1}. {familyNames[item.family] ?? item.family} ({item.placement.x}, {item.placement.y} µm)</option>)}
          </select>
        </label>}
        {project ? <StudioScene key={resetKey} scene={scene} selectedId={selectedId} families={familyNames}
          searchRef={searchRef} previewIds={previewIds} onSelect={setSelectedId}
          onVisibility={object=>apply({...scene,objects:scene.objects.map(o=>o.id===object.id?{...o,visible:!o.visible}:o)})}/>
        : <div className="geo-object-list" role="list" aria-label="Geometry objects">{scene.objects.map(object => <div role="listitem" className={`geo-object-row ${selectedId === object.id ? 'selected' : ''}`} key={object.id}>
          <button className="geo-object-select" aria-pressed={selectedId === object.id} onClick={() => setSelectedId(object.id)}><span className="geo-shape-symbol">{object.kind === 'box' ? '▱' : object.kind === 'ring' ? '◎' : object.kind === 'polygon' ? '⬡' : '◉'}</span><span>{object.name}<small>{object.kind} · n = {object.refractive_index}{object.component_id?' · component':''}</small></span></button>
          <button className="geo-visibility" aria-label={`${object.visible ? 'Hide' : 'Show'} ${object.name}`} title={`${object.visible ? 'Hide' : 'Show'} in viewport`} onClick={() => apply({ ...scene, objects: scene.objects.map(item => item.id === object.id ? { ...item, visible: !item.visible } : item) })}>{object.visible ? '◉' : '○'}</button>
        </div>)}{!scene.objects.length && <p className="geo-empty">Your scene is empty. Add a shape below.</p>}</div>}
        <div className="geo-add"><select aria-label="New shape" value={addKind} onChange={e => setAddKind(e.target.value as GeometryObject['kind'])}><option value="box">Box</option><option value="cylinder">Cylinder</option><option value="ring">Ring</option><option value="polygon">Polygon prism</option></select><button className="button secondary compact" onClick={addObject} disabled={scene.objects.length >= (scene.schema_version===2?GEOMETRY_LIMITS.maxV2Objects:GEOMETRY_LIMITS.maxObjects)}>+ Add</button></div>
        <div className="geo-tree-note">Select a solid in the list or viewport. Deleting a component removes its solids, ports and incident connections. Visibility affects the preview only.</div>
      </aside>
      <div className="geo-stage-column">
        <div className="geo-edit-tools" role="group" aria-label="Design editing">
          <div className="geo-edit-selection"><strong>{selectionName ?? 'No selection'}</strong>
            {component && <span>{component.object_ids.length} {component.object_ids.length === 1 ? 'solid' : 'solids'} · {component.ports.length} {component.ports.length === 1 ? 'port' : 'ports'}</span>}
          </div>
          <div className="geo-edit-buttons">
            {project && <button type="button" className="button secondary compact scene-isolate" disabled={!selected}
              data-active={!!previewIds} title={previewIds?'Restore saved visibility (Esc)':'Preview just the selected solid in 3D and XY'}
              onClick={()=>setIsolation(previewIds?undefined:'solid')}>{previewIds?'Restore view':'Isolate selection'}</button>}
            <button className="button secondary compact" onClick={undo} disabled={!history.past.length} title="Undo design edit (Ctrl/⌘+Z). This tab keeps up to 50 edits; recent history can survive a reload." aria-keyshortcuts="Control+Z Meta+Z">Undo</button>
            <button className="button secondary compact" onClick={redo} disabled={!history.future.length} title="Redo design edit (Ctrl/⌘+Shift+Z or Ctrl+Y)" aria-keyshortcuts="Control+Shift+Z Meta+Shift+Z Control+Y">Redo</button>
            <button className="button secondary compact geo-delete-selection" onClick={remove} disabled={!selected} title={component ? 'Delete this component, all its solids and ports (Delete)' : 'Delete the selected object (Delete)'} aria-keyshortcuts="Delete Backspace">Delete {component ? 'component' : 'object'}</button>
          </div>
        </div>
    {message && <div className="geo-message geo-notice" role="status"><span>{message}</span><button aria-label="Dismiss geometry notice" onClick={() => setMessage('')}>×</button></div>}
        {previewIds && <div className="scene-isolation">
          <span role="status">Isolated preview · {previewIds.size} of {scene.objects.length} solids. Saved visibility is unchanged.</span>
          {component && component.object_ids.length>1 && <label><input type="checkbox" checked={isolation==='component'}
            onChange={e=>setIsolation(e.target.checked?'component':'solid')}/> Include component</label>}
        </div>}
        <GeometryStage scene={scene} previewIds={previewIds} selectedId={selectedId} onSelect={setSelectedId} onApply={apply}>
          <GeometryViewport theme={project?.theme} document={viewport} selectedId={selectedId} onSelect={setSelectedId} resetKey={resetKey}/>
        </GeometryStage>
        {!project && <div className="geo-science-boundary"><div><strong>{scene.mode === 'slab-preview' ? 'Extruded view of the 2D slab' : '3D geometry'}</strong><p>{scene.mode === 'slab-preview' ? 'The slab solver is invariant along z. The displayed thickness is illustrative and does not change its physics.' : 'The field study checks the geometry and mesh before each run. A single taper uses matched access guides. A passive layout uses the finite geometry you drew.'}</p></div><button onClick={onSimulation}>Open tested 2D simulation →</button></div>}
        <div className="geo-status" role="status"><span>{project ? 'Dimensions in µm' : saveState}</span><span>X propagation · Y lateral · Z vertical</span></div>
      </div>
      <aside className="panel geo-inspector" hidden={!!project && !inspectorOpen}>
        <div className="panel-heading"><h2>Inspector</h2><span className="tag">{selected?.kind || 'DOMAIN'}</span></div>
        {selected ? <div className="geo-properties" key={selected.id}>
          <label className="parameter"><span>Object name</span><TextInput label="Object name" value={selected.name} onCommit={name => editObject({ name })}/></label>
          <h3>POSITION</h3>{vectorInputs('Position', selected.position, position => editObject({ position }))}
          {selected.component_id&&<div className="geo-component-membership"><strong>Parametric component</strong><button onClick={()=>setLibraryEdit(value=>value+1)}>Edit component parameters</button><p>Use Edit selected component in the library to regenerate its full recipe. Manual solid edits detach that recipe.</p><button onClick={()=>apply(detachComponent(scene,selected.id),'Component recipe detached. Its solids are editable and its port connections have been removed.')}>Convert component to editable solids</button></div>}
          <h3>DIMENSIONS</h3>{selected.kind === 'box' ? vectorInputs('Size', selected.size, size => editObject({ size })) : selected.kind === 'polygon' ? <NumericInput label="Thickness Z" value={selected.size.z} onCommit={z => editObject({ size: { ...selected.size, z } })}/> : <><NumericInput label="Outer radius" value={selected.radius} onCommit={radius => editObject({ radius })}/>{selected.kind === 'ring' && <NumericInput label="Inner radius" value={selected.inner_radius} onCommit={inner_radius => editObject({ inner_radius })}/>}<NumericInput label="Thickness Z" value={selected.size.z} onCommit={z => editObject({ size: { ...selected.size, z } })}/></>}
          <NumericInput label="Rotation Z" unit="deg" step={5} value={selected.rotation_deg} onCommit={rotation_deg => editObject({ rotation_deg })}/>
          <NumericInput label="Refractive index" unit="n" step={.05} value={selected.refractive_index} onCommit={refractive_index => editObject({ refractive_index })}/>
          <MaterialEditor document={scene} object={selected} onApply={apply}/>
          {project?.onImportFit&&<ImportMeasuredMaterial objectId={selected.id} component={!!selected.component_id} library={project.materialLibrary??[]} assign={async(inputs,exploratory)=>{
            const component=scene.components?.find(c=>c.id===selected.component_id);
            const next=await project.onImportFit!(scene,maskContext,inputs,component?.object_ids??[selected.id],exploratory);
            const document=validateGeometryDocument(next);
            maskByDocument.current.set(document,maskContext);changed.current=true;
            setHistory(old=>commitDesign(old,document,selected.id));setError('');setMessage('Assigned the measured material to '+selected.name+'.');
          }}/>}
          {selected.kind==='polygon'&&<PolygonEditor object={selected} onCommit={editObject}/>}
          <div className="geo-object-actions"><button onClick={duplicate} disabled={scene.objects.length >= (scene.schema_version===2?GEOMETRY_LIMITS.maxV2Objects:GEOMETRY_LIMITS.maxObjects)}>Duplicate</button></div>
        </div> : <p className="geo-empty">Select a shape to edit its dimensions, position, and material.</p>}
        <details className="geo-domain"><summary>Design domain</summary>{vectorInputs('Domain', scene.domain, domain => apply({ ...scene, mode: 'draft-3d', domain }))}<p>Objects must fit inside this centred box. Arbitrary overlaps remain drafts. A validated waveguide uses a centred core and optional substrate meeting its lower surface; its adapters define the material placement.</p></details>
        {!project && <button className="geo-slab-preview" onClick={() => replace(createSlabPreview(slabConfig), 'Current validated 2D slab opened as an illustrative extrusion.')}>Preview current 2D slab</button>}
      </aside>
    </div>
    {!project && <><nav className="geo-study-tabs" id="geometry-studies" aria-label="3D study type"><button aria-pressed={studyMode==='fields'} onClick={()=>setStudyMode('fields')}>3D field study</button><button aria-pressed={studyMode==='modal'} onClick={()=>setStudyMode('modal')}>3D modal S-parameters</button></nav>
    <div hidden={studyMode!=='fields'}><Study3DPanel geometry={scene} familyNames={familyNames} onOpenGeometry={document => replace(document, 'Field example opened. Select a CPU or GPU target in the study below.')} onEditGeometry={document => apply(document, 'Substrate fitted to the core. Review the geometry and study validation before running.')}/></div>
    <div hidden={studyMode!=='modal'}><ModalPorts geometry={scene} active={studyMode==='modal'} onOpenGeometry={document=>replace(document,'Finite-height modal study opened. Inspect the geometry and explicitly select its execution target.')}/></div>
    <PublicBenchmarks/></>}
  </div>;
}
