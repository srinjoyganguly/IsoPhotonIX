import { lazy, Suspense, useEffect, useRef, useState, type FormEvent } from 'react';
import { request } from './api';
import { RunPassport } from './RunPassport';
import { VolumeSlices } from './Study3DPanel';
import { PropagationComparison } from './PropagationComparison';
import { CodeExport } from './CodeExport';
import { isModalStudy, type FieldStudy, type Project, type ProjectStudy, type StudyTarget as Target } from './projectStore';
import { ProjectModalForm, ModalAdmission, useModalAdmission } from './ProjectModalStudy';

const MeasuredCircuit = lazy(()=>import('./MeasuredCircuit').then(m=>({default:m.MeasuredCircuit})));
const MatrixResults = lazy(()=>import('./ModalPorts').then(m=>({default:m.MatrixResults})));

type Job = { id: string; status: string; waiting_for?: string; error?: string; logs?: string; result?: Record<string, unknown>; config?: {study_type:string}; project?: { id: string; study_id: string } };
const targetKey = (t: Pick<Target, 'solver' | 'device'>) => t.solver + '/' + t.device;
const targetsLabel = (t: Pick<Target, 'solver' | 'device'>) => (t.solver === 'meep' ? 'Meep' : 'FDTDX') + ' · ' + t.device.toUpperCase();
const controls = [
  ['wavelength_um', 'Wavelength (µm)', .5, 3, 'any'],
  ['resolution', 'Resolution (cells/µm)', 10, 40, '1'],
  ['duration_fs', 'Duration (fs)', 5, 120, 'any'],
  ['pml_um', 'PML thickness (µm)', .5, 1.5, 'any'],
  ['cladding_index', 'Cladding index', 1, 2.5, 'any'],
] as const;

function StudyForm({ study, targets, onApply }: {
  study?: FieldStudy; targets: Target[]; onApply: (study: ProjectStudy) => void;
}) {
  const s = study?.settings;
  const [route, setRoute] = useState(s ? targetKey(s) : '');
  const selected = targets.find(t => targetKey(t) === route);
  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!selected?.available) return;
    const f = new FormData(event.currentTarget);
    const n = (key: string) => Number(f.get(key));
    const name = String(f.get('name')).trim();
    if (!name) return;
    onApply({ id: study?.id ?? crypto.randomUUID(), name, settings: {
      ...s, interface_sampling: f.get('sampling') === 'yee-average' ? 'yee-average' : undefined, schema_version: 6, study_type: 'layout-3d', solver: selected.solver, device: selected.device,
      wavelength_um: n('wavelength_um'), resolution: n('resolution'), duration_fs: n('duration_fs'),
      pml_um: n('pml_um'), cladding_index: n('cladding_index'),
      source_um: { x: n('x'), y: n('y'), z: n('z') },
    } });
  }
  const defaults = { wavelength_um: 1.55, resolution: 16, duration_fs: 35, pml_um: .75, cladding_index: 1 };
  return <form className="studio-form" onSubmit={submit}>
    <label>Study name<input name="name" defaultValue={study?.name ?? 'Finite layout fields'} maxLength={120} pattern=".*\S.*" required /></label>
    <label>Execution target<select required value={route} onChange={e => setRoute(e.target.value)}>
      <option value="">Choose a local target…</option>
      {targets.map(t => <option value={targetKey(t)} key={targetKey(t)} disabled={!t.available}>{targetsLabel(t)}{t.available ? t.device_name ? ' · ' + t.device_name : '' : ' · unavailable'}</option>)}
    </select></label>
    <div className="field-grid">{controls.map(([key, label, min, max, step]) =>
      <label key={key}>{label}<input type="number" required name={key} min={min} max={max} step={step} defaultValue={s?.[key] ?? defaults[key]} /></label>)}</div>
    <label>Dielectric interface sampling<select name="sampling" defaultValue={s ? s.interface_sampling ?? 'cell-center' : 'yee-average'}><option value="cell-center">Cell centre</option><option value="yee-average">Yee-component average</option></select><small>Yee averaging improved mirror symmetry in a centred strip test. Check convergence for your layout.</small></label>
    <fieldset><legend>Ey dipole position (µm)</legend><div className="source-grid">{(['x','y','z'] as const).map(axis =>
      <label key={axis}>{axis.toUpperCase()}<input type="number" step="any" required name={axis} defaultValue={s?.source_um[axis] ?? 0} /></label>)}</div></fieldset>
    <button className="studio-action primary" disabled={!selected?.available}>{study ? 'Apply settings' : 'Add study'}</button>
  </form>;
}

export function ProjectStudies({ project, onChange }: { project: Project; onChange: (studies: ProjectStudy[]) => void }) {
  const [id, setId] = useState(project.studies[0]?.id ?? '');
  const study = project.studies.find(s => s.id === id);
  const [editing, setEditing] = useState(!study);
  const [newKind,setNewKind]=useState<'field'|'modal'>(()=>project.geometry.objects.some(o=>o.id==='core-right')?'modal':'field');
  const modal=study ? isModalStudy(study) : newKind==='modal';
  const modalStudy=study && isModalStudy(study)?study:undefined;
  const validation=useModalAdmission(project,editing ? undefined : modalStudy);
  const [compareOpen, setCompareOpen] = useState(false);
  const [circuitOpen,setCircuitOpen]=useState(false);
  const circuitButton=useRef<HTMLButtonElement>(null);
  const compareButton = useRef<HTMLButtonElement>(null);
  const endpoint=modal?'/api/ports3d/capabilities':'/api/capabilities';
  const [capability,setCapability]=useState<{endpoint:string;targets:Target[]}>();
  const targets=capability?.endpoint===endpoint?capability.targets:[];
  const [error, setError] = useState('');
  const [targetError, setTargetError] = useState('');
  const [jobs, setJobs] = useState<Job[]>([]);
  const [jobId, setJobId] = useState('');
  const [busy, setBusy] = useState(false);
  const [priority, setPriority] = useState('normal');
  const [prerequisite, setPrerequisite] = useState('');
  const [retry, setRetry] = useState(0);
  const [pageSize, setPageSize] = useState(0);
  const job = jobs.find(j => j.id === jobId && j.project?.study_id === id);
  useEffect(() => {
    let active = true;
    setTargetError('');
    request<{ targets: Target[] }>(endpoint + (retry ? '?refresh=true' : '')).then(r => { if (active) setCapability({endpoint,targets:r.targets}); })
      .catch(e => { if (active) setTargetError(e.message); });
    return () => { active = false; };
  }, [retry,endpoint]);
  useEffect(() => {
    let active = true;
    function refresh() {
      request<Job[]>('/api/projects/' + project.id + '/jobs').then(r => {
        if (active) {
          setJobs(old => [...old.filter(j=>!r.some(value=>value.id===j.id)), ...r]);
          setPageSize(r.length);
        }
      }).catch(e => { if (active) setError(e.message); });
    }
    refresh();
    return () => { active = false; };
  }, [project.id]);
  const running = jobs.filter(j => ['queued','running'].includes(j.status)).map(j => j.id).join(',');
  useEffect(() => {
    if (!running) return;
    let active = true;
    const timer = setInterval(async () => {
      try {
        const updates = await Promise.all(running.split(',').map(key => request<Job>('/api/jobs/' + key)));
        if (active) setJobs(old => old.map(j => updates.find(u => u.id === j.id) ?? j));
      } catch(e) { if (active) setError((e as Error).message); }
    }, 1200);
    return () => { active = false; clearInterval(timer); };
  }, [running]);
  function select(value: string) { setId(value); setEditing(!value); setError(''); setJobId(''); }
  function apply(value: ProjectStudy) {
    onChange(study ? project.studies.map(s => s.id === value.id ? value : s) : [...project.studies, value]);
    setId(value.id); setEditing(false); setError('');
  }
  async function run(enqueue = false) {
    if (!study || (modal && !validation.data?.valid)) return;
    setBusy(true); setError('');
    try {
      const query = new URLSearchParams({priority});
      if (prerequisite) query.append('after',prerequisite);
      const endpoint = enqueue ? '/queue?' + query : '/jobs';
      const value = await request<Job>('/api/projects/' + study.id + endpoint, project);
      setJobs(old => [value, ...old.filter(j => j.id !== value.id)]); setJobId(value.id);
    } catch(e) { setError((e as Error).message); }
    finally { setBusy(false); }
  }
  async function cancel(jobId: string) {
    setBusy(true); setError('');
    try {
      const updated = await request<Job>('/api/jobs/' + jobId + '/cancel', {});
      setJobs(old => old.map(j => j.id === jobId ? updated : j));
    } catch(e) { setError((e as Error).message); }
    finally { setBusy(false); }
  }
  async function loadOlder() {
    try {
      const older=await request<Job[]>('/api/projects/' + project.id + '/jobs?offset=' + jobs.length);
      setJobs(old=>[...old,...older.filter(j=>!old.some(prev=>prev.id===j.id))]);
      setPageSize(older.length);
    } catch(e) {setError((e as Error).message);}
  }
  async function selectJob(value: string) {
    setJobId(value);
    if (!value) return;
    try {
      const full=await request<Job>('/api/jobs/'+value);
      setJobs(old=>old.map(j=>j.id===value?full:j));
    } catch(e) {setError((e as Error).message);}
  }
  const available = !!study && targets.some(t => t.available && targetKey(t) === targetKey(study.settings));
  const previous = jobs.filter(j => j.project?.study_id === id);
  return <section className="study-workspace"><aside className="studio-card"><h2>Studies</h2>
    {project.studies.map(s => <button key={s.id} aria-pressed={id === s.id} className="study-link" onClick={() => select(s.id)}>{s.name}<small>{targetsLabel(s.settings)}</small></button>)}
    <button className="studio-action" disabled={(!id && newKind==='field') || busy || project.studies.length >= 64} onClick={() => {setNewKind('field');select('');}}>New field study</button>
    <button className="studio-action" disabled={(!id && newKind==='modal') || busy || project.studies.length >= 64} onClick={() => {setNewKind('modal');select('');}}>New two-port study</button>
    <div className="study-analysis"><h3>Analysis</h3><button className="studio-action" ref={compareButton} onClick={() => setCompareOpen(true)}>Compare propagation</button>
      <button className="studio-action" ref={circuitButton} onClick={()=>setCircuitOpen(true)}>Measured optical circuit</button></div>
    {circuitOpen&&<Suspense fallback={<p role="status">Opening circuit analysis…</p>}><MeasuredCircuit onClose={()=>{
      setCircuitOpen(false);requestAnimationFrame(()=>circuitButton.current?.focus());
    }}/></Suspense>}
    {compareOpen && <PropagationComparison onClose={() => { setCompareOpen(false); requestAnimationFrame(() => compareButton.current?.focus()); }}/>}
  </aside><article className="studio-card study-content">
    <h2>{study?.name ?? (modal?'New two-port study':'New field study')}</h2>
    <p className="studio-muted">{modal ? 'Measure the fundamental guided mode at two physical planes. Each port launches a reference and a device run to determine complex transmission and reflection.' : 'Excite the current 3D layout with a local Ey dipole. The solver checks the geometry, mesh, source position and resource limits before running.'}</p>
    {targetError && <p className="studio-error" role="alert">{targetError}</p>}
    {(targetError || !targets.some(t => t.available)) && <button className="studio-action" onClick={() => setRetry(n => n + 1)}>Refresh execution targets</button>}
    {editing || !study ? (modal
      ? <ProjectModalForm key={modalStudy?.id ?? 'new-modal'} project={project} study={modalStudy} targets={targets} onApply={apply}/>
      : <StudyForm key={study?.id ?? 'new-field'} study={study && !isModalStudy(study)?study:undefined} targets={targets} onApply={apply}/>) : <>
      <dl className="study-summary">{(isModalStudy(study)
        ? [['Execution target',targetsLabel(study.settings)],['Wavelengths',study.settings.wavelength_min_um+'–'+study.settings.wavelength_max_um+' µm'],['Resolution',study.settings.resolution+' cells/µm'],['Samples',String(study.settings.frequency_points)]]
        : [['Execution target',targetsLabel(study.settings)],['Wavelength',study.settings.wavelength_um + ' µm'],['Resolution',study.settings.resolution + ' cells/µm'],['Duration',study.settings.duration_fs + ' fs']]
      ).map(([k,v])=><div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
      {modal && <ModalAdmission value={validation}/>}
      <div className="studio-tools"><button className="studio-action primary" disabled={busy || !available || !!running || (modal && !validation.data?.valid)} onClick={()=>void run()}>{busy ? 'Submitting…' : modal ? 'Run two-port study' : 'Run field study'}</button>
        <button className="studio-action" onClick={() => setEditing(true)}>Edit study</button><CodeExport value={project} projectStudyId={study.id} disabled={modal && !validation.data?.valid} /></div>
      <details className="studio-queue"><summary>Schedule a study</summary>
        <label>Queue priority<select value={priority} onChange={e=>setPriority(e.target.value)}>
          <option value="normal">Normal</option><option value="high">High</option><option value="low">Low</option>
        </select></label>
        <label>Run after<select value={prerequisite} onChange={e=>setPrerequisite(e.target.value)}>
          <option value="">No prerequisite</option>
          {jobs.filter(j=>j.project?.id===project.id && ['running','queued','completed'].includes(j.status)).map(j=>
            <option key={j.id} value={j.id}>{j.id.slice(0,12)} · {j.status}</option>)}
        </select></label>
        <button className="studio-action" disabled={busy || !available || (modal && !validation.data?.valid)}
          onClick={()=>void run(true)}>Add to local queue</button>
      </details>
      {!available && <p className="studio-muted">The selected execution target must be available to run.</p>}
    </>}
    {error && <p className="studio-error" role="alert">{error}</p>}
    {previous.length > 0 && <label className="studio-run-list">Saved runs<select value={jobId} onChange={e => void selectJob(e.target.value)}><option value="">Inspect a run…</option>{previous.map(j=><option key={j.id} value={j.id}>{j.id.slice(0,12)} · {j.status}</option>)}</select></label>}
    {pageSize === 100 && <button className="studio-action" onClick={loadOlder}>Load older project runs</button>}
    {job && <section className="study-results"><h3>Run <code>{job.id.slice(0,12)}</code></h3><p role="status">Run status · {job.status}</p>
      {job.waiting_for && job.status==='queued' && <p>{job.waiting_for}</p>}
      {['queued','running'].includes(job.status) && <button className="studio-action" disabled={busy}
        onClick={()=>void cancel(job.id)}>Cancel run</button>}
      <details className="run-log"><summary>Worker log</summary><pre>{job.logs || 'No worker output recorded yet.'}</pre></details>
      {job.error && <p role="alert" className="studio-error">{job.error}</p>}{job.status === 'completed' && <>
        {job.config?.study_type==='waveguide-ports-3d' ? <>
          <Suspense fallback={<p role="status">Opening the measured matrix…</p>}><MatrixResults key={job.id} job={{id:job.id,config:{study_type:'waveguide-ports-3d'}}}/></Suspense>
          <details><summary>Inspect forward-device 3D fields</summary><VolumeSlices key={job.id} job={job}/></details>
        </> : <VolumeSlices key={job.id} job={job}/>}<div className="studio-tools"><a className="studio-action" href={'/api/jobs/' + job.id + '/export'}>Download results</a><a className="studio-action" href={'/api/jobs/' + job.id + '/reproduce'}>Download run Python + notebook</a></div><RunPassport key={job.id} jobId={job.id}/></>}
    </section>}
  </article></section>;
}
