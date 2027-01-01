import { lazy, Suspense, useEffect, useMemo, useRef, useState } from 'react';
import { request } from './api';
import type {StudyChoice,NewStudyKind} from './StudyRecommendation';
import {RunInputProvenance} from './RunInputProvenance';
import {ProjectVectorEme} from './ProjectVectorEme';
import {VectorCellForm,VectorCellResults} from './VectorPeriodicCell';
import {isVectorCellStudy,isVectorEmeStudy} from './projectStore';
const VectorEmeResults=lazy(()=>import('./VectorEmeResults').then(m=>({default:m.VectorEmeResults})));
import {isNativeGuideStudy} from './projectStore';
import {ProjectNativeGuide,guideDuration,nativeGuideTarget,GuidePlan,type GuideValidation} from './ProjectNativeGuide';
import './runInputProvenance.css';
import {isElectrostaticStudy} from './projectStore';
import {ElectrostaticAdmission,ProjectElectrostatic,useElectrostaticAdmission} from './ProjectElectrostatic';
const ElectrostaticResults=lazy(()=>import('./ElectrostaticResults').then(m=>({default:m.ElectrostaticResults})));
import { RunPassport } from './RunPassport';
import { VolumeSlices } from './Study3DPanel';
import { PropagationComparison } from './PropagationComparison';
import { CodeExport } from './CodeExport';
import { isScalarWaveStudy, isEmeStudy, isBeamzPlanarStudy, isSlabModeStudy, isFieldStudy, isDbrStudy, isFilmStudy, isModalStudy, isPeriodicStudy, type Project, type ProjectStudy, type StudyTarget as Target } from './projectStore';
import { ProjectModalForm, ModalAdmission, useModalAdmission, useStudyAdmission } from './ProjectModalStudy';
import {MaterialFitOrigin} from './MaterialFitOrigin';
import {FilmForm, FilmAdmission, useFilmAdmission} from './ProjectFilmStudy';
import {ProjectScalarWave,WaveAdmission,useWaveAdmission} from './ProjectScalarWave';
const ScalarWaveResults=lazy(()=>import('./ScalarWaveResults').then(m=>({default:m.ScalarWaveResults})));
import {ProjectEme, EmeAdmission, useEmeAdmission} from './ProjectEme';
const EmeResults=lazy(()=>import('./EmeResults').then(m=>({default:m.EmeResults})));
import {ProjectBeamzPlanar, BeamzAdmission, useBeamzAdmission} from './ProjectBeamzPlanar';
const BeamzPlanarResults=lazy(()=>import('./BeamzPlanarResults').then(m=>({default:m.BeamzPlanarResults})));
import {ProjectSlabModes, ModeAdmission, useModeAdmission, useModeTarget} from './ProjectSlabModes';
const SlabModeResults=lazy(()=>import('./SlabModeResults').then(m=>({default:m.SlabModeResults})));
import {ProjectDbrStudy} from './ProjectDbrStudy';
const DbrResults=lazy(()=>import('./DbrResults').then(m=>({default:m.DbrResults})));
import {ProjectFieldStudy,hasCausalSolid} from './ProjectFieldStudy';
import {ProjectDiffraction, DiffractionAdmission, useDiffractionAdmission, useDiffractionTarget} from './ProjectDiffraction';
import {AddFdfdStudy,FDFD_TARGET,FdfdAdmission,FdfdEdit,useFdfdAdmission} from './PeriodicFdfd';
import {isFdfdStudy,isStripModeStudy} from './projectStore';
import {StripAdmission,StripModeForm,StripModeResults,useStripAdmission} from './StripVectorModes';
const DiffractionResults=lazy(()=>import('./DiffractionResults').then(m=>({default:m.DiffractionResults})));
const LayoutProbe=lazy(()=>import('./LayoutProbe').then(m=>({default:m.LayoutProbe})));
const FilmResults=lazy(()=>import('./FilmResults').then(m=>({default:m.FilmResults})));

import {ResonanceAction} from './ResonanceAction';
const MeasuredCircuit = lazy(()=>import('./MeasuredCircuit').then(m=>({default:m.MeasuredCircuit})));
const ParameterSweep=lazy(()=>import('./ParameterSweep').then(m=>({default:m.ParameterSweep})));
const ModalMesh=lazy(()=>import('./ModalMesh').then(m=>({default:m.ModalMesh})));
const MatrixResults = lazy(()=>import('./ModalPorts').then(m=>({default:m.MatrixResults})));

type Job = { id: string; status: string; waiting_for?: string; error?: string; logs?: string; result?: Record<string, unknown>; config?: {study_type:string;distances_um?:number[];resolution?:number;field_probe_um?:{x:number;y:number;z:number}}; project?: { id: string; study_id: string } };
const targetKey = (t: {solver:string;device:string}) => t.solver + '/' + t.device;
const targetsLabel = (t: {solver:string;device:string}) => (t.solver==='vector-eme'?'Full-vector eigenmode expansion':t.solver==='fdfd'?'Finite-difference frequency domain':t.solver==='electrostatic-fvm'?'Electrostatic finite volume':t.solver==='angular-spectrum'?'Angular spectrum':t.solver==='eigenmode-expansion'?'Eigenmode expansion':t.solver === 'beamz' ? 'BeamZ' : t.solver === 'mpb' ? 'MPB' : t.solver === 'fourier-modal' ? 'Fourier modal' : t.solver === 'meep' ? 'Meep' : t.solver === 'fdtdx' ? 'FDTDX' : t.solver) + ' · ' + t.device.toUpperCase();
export function ProjectStudies({ project, onChange, initialChoice }: { initialChoice?:StudyChoice; project: Project; onChange: (studies: ProjectStudy[]) => void }) {
  const [id, setId] = useState(initialChoice?(initialChoice.studyId??''):(project.studies[0]?.id??''));
  const [hint,setHint]=useState(initialChoice);
  const study = project.studies.find(s => s.id === id);
  const [editing, setEditing] = useState(!study);
  const solid=project.geometry.objects.length===1?project.geometry.objects[0]:undefined;
  const causal=hasCausalSolid(project);
  const planar=causal&&solid?.kind==='box'&&solid.size.x===project.geometry.domain.x&&solid.size.y===project.geometry.domain.y;
  const [newKind,setNewKind]=useState<NewStudyKind>(()=>initialChoice?.form??(
    project.geometry.name==='500 × 220 nm rectangular silicon strip'?'vector':project.geometry.name==='Dielectric-loaded electrodes'?'electrostatic':project.geometry.name==='Homogeneous scalar optical bench'?'wave':project.geometry.name==='Doubly periodic dielectric post'?'vector-cell':project.geometry.name.startsWith('Finite-height vector ')?'vector-eme':project.geometry.name.startsWith('Finite-wall dielectric ')?'eme':project.geometry.name==='Planar pulse circuit'?'beamz':project.geometry.name==='Symmetric dielectric slab modes'?'modes':project.geometry.name==='Passive DBR cavity'?'dbr':['Periodic diffraction cell','Multilevel blazed diffraction cell'].includes(project.geometry.name)?'periodic':planar?'film':project.geometry.objects.some(o=>o.id==='core-right')?'modal':'field'));
  const vector=study?isStripModeStudy(study):newKind==='vector';
  const vectorStudy=study&&isStripModeStudy(study)?study:undefined;
  const vectorCheck=useStripAdmission(project,editing?undefined:vectorStudy);
  const fdfdStudy=study&&isFdfdStudy(study)?study:undefined;
  const fdfdValidation=useFdfdAdmission(project,editing?undefined:fdfdStudy);
  const electrostatic=study?isElectrostaticStudy(study):newKind==='electrostatic';
  const electroStudy=study&&isElectrostaticStudy(study)?study:undefined;
  const electroValidation=useElectrostaticAdmission(project,editing?undefined:electroStudy);
  const wave=study?isScalarWaveStudy(study):newKind==='wave';
  const waveStudy=study&&isScalarWaveStudy(study)?study:undefined;
  const waveValidation=useWaveAdmission(project,editing?undefined:waveStudy);
  const cell=study?isVectorCellStudy(study):newKind==='vector-cell';
  const cellStudy=study&&isVectorCellStudy(study)?study:undefined;
  const cellCheck=useStudyAdmission<unknown>(project,editing?undefined:cellStudy);
  const veme=study?isVectorEmeStudy(study):newKind==='vector-eme';
  const vemeStudy=study&&isVectorEmeStudy(study)?study:undefined;
  const vemeCheck=useStudyAdmission<unknown>(project,editing?undefined:vemeStudy);
  const eme=study?isEmeStudy(study):newKind==='eme';
  const emeStudy=study&&isEmeStudy(study)?study:undefined;
  const emeValidation=useEmeAdmission(project,editing?undefined:emeStudy);
  const beamz=study?isBeamzPlanarStudy(study):newKind==='beamz';
  const beamzStudy=study&&isBeamzPlanarStudy(study)?study:undefined;
  const beamzValidation=useBeamzAdmission(project,editing?undefined:beamzStudy);
  const modes=study?isSlabModeStudy(study):newKind==='modes';
  const modeStudy=study&&isSlabModeStudy(study)?study:undefined;
  const modeValidation=useModeAdmission(project,editing?undefined:modeStudy);
  const dbr=study?isDbrStudy(study):newKind==='dbr';
  const dbrStudy=study&&isDbrStudy(study)?study:undefined;
  const dbrValidation=useStudyAdmission<unknown>(project,editing?undefined:dbrStudy);
  const modal=study ? isModalStudy(study) : newKind==='modal';
  const film=study ? isFilmStudy(study) : newKind==='film';
  const periodic=study ? isPeriodicStudy(study) : newKind==='periodic';
  const periodicStudy=study&&isPeriodicStudy(study)?study:undefined;
  const periodicValidation=useDiffractionAdmission(project,editing?undefined:periodicStudy);
  const filmStudy=study && isFilmStudy(study)?study:undefined;
  const filmValidation=useFilmAdmission(project,editing ? undefined : filmStudy);
  const modalStudy=study && isModalStudy(study)?study:undefined;
  const validation=useModalAdmission(project,editing ? undefined : modalStudy);
  const fieldStudy=study&&isFieldStudy(study)?study:undefined;
  const checkedField=fieldStudy&&(causal||fieldStudy.settings.field_probe_um)?fieldStudy:undefined;
  const fieldValidation=useStudyAdmission<unknown>(project,editing?undefined:checkedField);
  const guideStudy=study&&isNativeGuideStudy(study)?study:undefined;
  const guideCheck=useStudyAdmission<GuideValidation>(project,editing?undefined:guideStudy,'/api/validate3d');
  const invalidConfig=(!!cellStudy&&!cellCheck.data)||(!!vemeStudy&&!vemeCheck.data)||(!!vectorStudy&&!vectorCheck.data)||(!!fdfdStudy&&!fdfdValidation.data)||(electrostatic&&!electroValidation.data)||(!!guideStudy&&!guideCheck.data?.valid)||(wave&&!waveValidation.data)||(eme&&!emeValidation.data)||(beamz&&!beamzValidation.data)||(modes&&!modeValidation.data)||(dbr&&!dbrValidation.data)||(periodic&&!periodicValidation.data)||(film&&!filmValidation.data)||(modal&&!validation.data?.valid)||(!!checkedField&&!fieldValidation.data);
  const [compareOpen, setCompareOpen] = useState(false);
  const [circuitOpen,setCircuitOpen]=useState(false);
  const circuitButton=useRef<HTMLButtonElement>(null);
  const compareButton = useRef<HTMLButtonElement>(null);
  const nativeForm=!(cell||veme||vector||fdfdStudy||electrostatic||guideStudy||periodic||modes||eme||beamz||wave);
  const [pickedTarget,setPickedTarget]=useState('');
  const route=nativeForm?(editing?(pickedTarget||(study?targetKey(study.settings):'')):(study?targetKey(study.settings):'')):'';
  const [error,setError]=useState('');
  const [jobs, setJobs] = useState<Job[]>([]);
  const [jobId, setJobId] = useState('');
  const [busy, setBusy] = useState(false);
  const [priority, setPriority] = useState('normal');
  const [prerequisite, setPrerequisite] = useState('');
  const [retry, setRetry] = useState(0);
  const electroTarget=useModeTarget(!!electroStudy&&!editing,retry,'/api/electrostatics/target');
  const [nativeSolver,nativeDevice]=route.split('/');
  const probed=useModeTarget(!!route,retry,(modal?'/api/ports3d/target':'/api/guide/target')+'?solver='+nativeSolver+'&device='+nativeDevice);
  const targetError=probed&&!probed.available?probed.reason:'';
  const targets=useMemo<Target[]>(()=>{
    const known:Pick<Target,'solver'|'device'>[]=[{solver:'meep',device:'cpu'},{solver:'fdtdx',device:'cpu'},{solver:'fdtdx',device:'gpu'}];
    return known.filter(t=>!(film||dbr)||t.solver==='meep').map(t=>targetKey(t)===route&&probed?
      {...t,...probed,checked:true}:{...t,available:false,checked:false});
  },[film,dbr,route,probed]);
  const guideTarget=useModeTarget(!!guideStudy&&!editing,retry,guideStudy?nativeGuideTarget(guideStudy.settings):'');
  const waveTarget=useModeTarget(!!waveStudy&&!editing,retry,'/api/wave-optics/target?device='+(waveStudy?.settings.device??''));
  const cellTarget=useModeTarget(!!cellStudy&&!editing,retry,'/api/periodic/vector-cell/target');
  const vemeTarget=useModeTarget(!!vemeStudy&&!editing,retry,'/api/modes/vector-eme/target');
  const emeTarget=useModeTarget(!!emeStudy&&!editing,retry,'/api/modes/eme/target');
  const beamzTarget=useModeTarget(!!beamzStudy&&!editing,retry,'/api/beamz/planar/target?device='+(beamzStudy?.settings.device??''));
  const modeTarget=useModeTarget((!!modeStudy||!!vectorStudy)&&!editing,retry);
  const fdfdTarget=useModeTarget(!!fdfdStudy&&!editing,retry,FDFD_TARGET);
  const periodicTarget=useDiffractionTarget(editing?'':periodicStudy?.settings.device??'',retry);
  const [pageSize, setPageSize] = useState(0);
  const job = jobs.find(j => j.id === jobId && j.project?.study_id === id);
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
  function select(value: string) { setHint(undefined); setPickedTarget(''); setId(value); setEditing(!value); setError(''); setJobId(''); }
  function apply(value: ProjectStudy) {
    onChange(study ? project.studies.map(s => s.id === value.id ? value : s) : [...project.studies, value]);
    setId(value.id); setEditing(false); setError('');
  }
  async function run(enqueue = false) {
    if (!study || invalidConfig) return;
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
  const available = !!study && (cell ? !!cellTarget?.available : veme ? !!vemeTarget?.available : vectorStudy ? !!modeTarget?.available : fdfdStudy ? !!fdfdTarget?.available : electrostatic ? !!electroTarget?.available : guideStudy ? !!guideTarget?.available : wave ? !!waveTarget?.available : eme ? !!emeTarget?.available : beamz ? !!beamzTarget?.available : modes ? !!modeTarget?.available : periodic ? !!periodicTarget?.available : targets.some(t => t.available && targetKey(t) === targetKey(study.settings)));
  const previous = jobs.filter(j => j.project?.study_id === id);
  return <section className="study-workspace"><aside className="studio-card"><h2>Studies</h2>
    {project.studies.map(s => <button key={s.id} aria-pressed={id === s.id} className="study-link" onClick={() => select(s.id)}>{s.name}<small>{targetsLabel(s.settings)}</small></button>)}
    <button className="studio-action" disabled={(!id && newKind==='field') || busy || project.studies.length >= 64} onClick={() => {setNewKind('field');select('');}}>New field study</button>
    <button className="studio-action" disabled={(!id && newKind==='modal') || busy || project.studies.length >= 64} onClick={() => {setNewKind('modal');select('');}}>New two-port study</button>
    <button className="studio-action" disabled={(!id && newKind==='film') || busy || project.studies.length>=64} onClick={()=>{setNewKind('film');select('');}}>New causal-film study</button>
    <button className="studio-action" disabled={(!id&&newKind==='periodic')||busy||project.studies.length>=64} onClick={()=>{setNewKind('periodic');select('');}}>New diffraction study</button>
    <button className="studio-action" disabled={(!id&&newKind==='dbr')||busy||project.studies.length>=64} onClick={()=>{setNewKind('dbr');select('');}}>New cavity study</button>
    <button className="studio-action" disabled={(!id&&newKind==='modes')||busy||project.studies.length>=64} onClick={()=>{setNewKind('modes');select('');}}>New guided-mode study</button>
    <button className="studio-action" disabled={(!id&&newKind==='vector')||busy||project.studies.length>=64} onClick={()=>{setNewKind('vector');select('');}}>New rectangular strip mode</button>
    <button className="studio-action" disabled={(!id&&newKind==='wave')||busy||project.studies.length>=64} onClick={()=>{setNewKind('wave');select('');}}>New scalar wave study</button>
    <button className="studio-action" disabled={(!id&&newKind==='vector-cell')||busy||project.studies.length>=64} onClick={()=>{setNewKind('vector-cell');select('');}}>New periodic polarization study</button>
    <button className="studio-action" disabled={(!id&&newKind==='vector-eme')||busy||project.studies.length>=64} onClick={()=>{setNewKind('vector-eme');select('');}}>New full-vector expansion</button>
    <button className="studio-action" disabled={(!id&&newKind==='eme')||busy||project.studies.length>=64} onClick={()=>{setNewKind('eme');select('');}}>New mode-matching study</button>
    <button className="studio-action" disabled={(!id&&newKind==='beamz')||busy||project.studies.length>=64} onClick={()=>{setNewKind('beamz');select('');}}>New planar pulse study</button>
    <button className="studio-action" disabled={(!id&&electrostatic)||busy||project.studies.length>=64} onClick={()=>{setNewKind('electrostatic');select('');}}>New electrostatic study</button>
    <div className="study-analysis"><h3>Analysis</h3><button className="studio-action" ref={compareButton} onClick={() => setCompareOpen(true)}>Compare propagation</button>
      <button className="studio-action" ref={circuitButton} onClick={()=>setCircuitOpen(true)}>Measured optical circuit</button><ResonanceAction/></div>
    {circuitOpen&&<Suspense fallback={<p role="status">Opening circuit analysis…</p>}><MeasuredCircuit onClose={()=>{
      setCircuitOpen(false);requestAnimationFrame(()=>circuitButton.current?.focus());
    }}/></Suspense>}
    {compareOpen && <PropagationComparison onClose={() => { setCompareOpen(false); requestAnimationFrame(() => compareButton.current?.focus()); }}/>}
  </aside><article className="studio-card study-content">
    {(project.material_fit||!!project.material_library?.length)&&<MaterialFitOrigin project={project}/>}
    <h2>{study?.name ?? (vector?'New rectangular strip mode':electrostatic?'New electrostatic study':wave?'New scalar wave study':eme?'New mode-matching study':beamz?'New planar pulse study':modes?'New guided-mode study':dbr?'New DBR cavity study':periodic?'New diffraction study':film?'New causal-film study':modal?'New two-port study':'New field study')}</h2>
    <p className="studio-muted">{vector?'Solve the full-vector transverse mode of a straight rectangular strip and measure its effective index, mode area and field confinement.':fdfdStudy?'Solve the TE field of one periodic x–z cell on a finite-difference grid. Inspect signed diffraction amplitudes, normal powers and the linear-system residual.' : electrostatic ? 'Apply electrode voltages across this y–z dielectric cross-section. Inspect potential, signed electric fields and capacitance per metre along x.' : guideStudy ? 'Inspect signed fields in the finite-height strip. Meep CPU can record directional amplitudes from guided modes or electric dipoles on physical monitor planes.' : wave ? 'Propagate a coherent scalar wave in a homogeneous optical bench. Inspect diffraction, phase, power and sampling at each physical observation plane.' : eme ? 'Match both propagation directions across the actual dielectric sections. Inspect the fundamental S matrix, power in other modes and local interface errors.' : beamz ? 'Launch a guided pulse through the current planar circuit. Compare complex transmission, reflection and measured fields to a matched straight guide.' : modes ? 'Solve the guided bands of a symmetric dielectric slab. Inspect propagation and group indices, cutoff and complex modal fields for each wavelength.' : dbr ? 'Measure passive resonance decay, mirror leakage and core absorption in a longitudinal DBR cavity. An optional effective model uses the measured loss rates to predict single-mode emission.' : periodic ? 'Illuminate one periodic cell with a TE or TM plane wave. Inspect the field and the reflected and transmitted power in each diffraction order.' : film ? 'Measure reflection, transmission and absorption of a uniform dispersive film in vacuum. Compare its face-referenced field amplitudes with the analytic slab solution.' : modal ? 'Measure the fundamental guided mode at two physical planes. Each port launches a reference and a device run to determine complex transmission and reflection.' : 'Excite the current 3D layout with a local Ey dipole. The solver checks the geometry, mesh, source position and resource limits before running.'}</p>
    {route&&!probed&&<p role="status">Checking the selected execution target…</p>}
    {targetError && <p className="studio-error" role="alert">{targetError}</p>}
    {electroTarget&&!electroTarget.available&&<p role="alert">{electroTarget.reason}</p>}
    {vemeTarget&&!vemeTarget.available&&<p role="alert">{vemeTarget.reason}</p>}
    {guideTarget&&!guideTarget.available&&<p role="alert">{guideTarget.reason}</p>}
    {waveTarget&&!waveTarget.available&&<p role="alert">{waveTarget.reason}</p>}
    {emeTarget&&!emeTarget.available&&<p role="alert">{emeTarget.reason}</p>}
    {beamzTarget&&!beamzTarget.available&&<p role="alert">{beamzTarget.reason}</p>}
    {modeTarget&&!modeTarget.available&&<p role="alert">{modeTarget.reason}</p>}
    {fdfdTarget&&!fdfdTarget.available&&<p role="alert">{fdfdTarget.reason}</p>}
    {periodicTarget&&!periodicTarget.available&&<p role="alert">{periodicTarget.reason}</p>}
    {((!fdfdStudy&&!electrostatic&&!guideStudy&&!wave&&!eme&&!beamz&&!modes&&!periodic&&targetError)||(fdfdTarget&&!fdfdTarget.available)||(electroTarget&&!electroTarget.available)||(guideTarget&&!guideTarget.available)||(waveTarget&&!waveTarget.available)||(emeTarget&&!emeTarget.available)||(beamzTarget&&!beamzTarget.available)||(modeTarget&&!modeTarget.available)||(periodicTarget&&!periodicTarget.available)) && <button className="studio-action" onClick={() => setRetry(n => n + 1)}>Refresh execution targets</button>}
            {editing || !study ? (cell ? <VectorCellForm key={cellStudy?.id??'new-vector-cell'} project={project} study={cellStudy} onApply={apply}/> : veme ? <ProjectVectorEme key={vemeStudy?.id??'new-veme'} project={project} study={vemeStudy} onApply={apply}/> : vector ? <StripModeForm key={vectorStudy?.id??'new-vector'} project={project} study={vectorStudy} onApply={apply}/> : electrostatic ? <ProjectElectrostatic key={electroStudy?.id??'new-electrostatic'} project={project} study={electroStudy} onApply={apply}/> : guideStudy ? <ProjectNativeGuide key={guideStudy.id} project={project} study={guideStudy} onApply={apply}/> : wave ? <ProjectScalarWave bindings={hint?.bindings} key={waveStudy?.id??'new-wave'} project={project} study={waveStudy} onApply={apply}/> : eme ? <ProjectEme key={emeStudy?.id??'new-eme'} project={project} study={emeStudy} onApply={apply}/> : beamz
      ? <ProjectBeamzPlanar bindings={hint?.bindings} key={beamzStudy?.id??'new-beamz'} project={project} study={beamzStudy} onApply={apply}/>
      : modes
      ? <ProjectSlabModes key={modeStudy?.id??'new-modes'} project={project} study={modeStudy} onApply={apply}/>
      : dbr
      ? <ProjectDbrStudy key={dbrStudy?.id??'new-dbr'} project={project} study={dbrStudy} targets={targets} onTargetChange={setPickedTarget} onApply={apply}/>
      : fdfdStudy
      ? <FdfdEdit project={project} study={fdfdStudy} onApply={apply}/>
      : periodic
      ? <ProjectDiffraction preferredPolarization={hint?.studyType==='periodic-tm'?'periodic-tm':hint?.studyType==='periodic-te'?'periodic-te':undefined} key={periodicStudy?.id??'new-periodic'} project={project} study={periodicStudy} onApply={apply}/>
      : film
      ? <FilmForm key={filmStudy?.id??'new-film'} project={project} study={filmStudy} targets={targets} onTargetChange={setPickedTarget} onApply={apply}/>
      : modal
      ? <ProjectModalForm bindings={hint?.bindings} key={modalStudy?.id ?? 'new-modal'} project={project} study={modalStudy} targets={targets} onTargetChange={setPickedTarget} onApply={apply}/>
      : <ProjectFieldStudy project={project} key={study?.id ?? 'new-field'} study={study && isFieldStudy(study)?study:undefined} targets={targets} onTargetChange={setPickedTarget} onApply={apply}/>) : <>
      <dl className="study-summary">{(isElectrostaticStudy(study) ? [['Execution target',targetsLabel(study.settings)],['Bottom electrode',study.settings.bottom_V+' V'],['Top electrode',study.settings.top_V+' V'],['Background εr',String(study.settings.background_epsilon_r)]] : isNativeGuideStudy(study) ? [['Execution target',targetsLabel(study.settings)],['Wavelength',study.settings.wavelength_um+' µm'],['Resolution',study.settings.resolution+' cells/µm'],['Duration',guideDuration(study.settings)]] : isScalarWaveStudy(study)
        ? [['Execution target',targetsLabel(study.settings)],['Wavelength',study.settings.wavelength_um+' µm'],['Transverse grid',study.settings.points_x+' × '+study.settings.points_y],['Propagation distances',study.settings.distances_um.join(', ')+' µm']]
        : isVectorCellStudy(study) ? [['Execution target','Meep CPU'],['Wavelength',study.settings.wavelength_um+' µm'],['Spatial mesh',study.settings.resolution+' cells/µm']]
        : isVectorEmeStudy(study) ? [['Execution target','Full-vector expansion CPU'],['Wavelengths',study.settings.wavelength_um.join(', ')+' µm'],['Retained modes',String(study.settings.mode_count)]]
        : isEmeStudy(study)
        ? [['Execution target',targetsLabel(study.settings)],['Wavelengths',study.settings.wavelength_um.join(', ')+' µm'],['Retained modes',String(study.settings.mode_count)],['Transverse mesh',study.settings.resolution+' cells/µm']]
        : isBeamzPlanarStudy(study)
        ? [['Execution target',targetsLabel(study.settings)],['Wavelengths',study.settings.wavelength_um.join(', ')+' µm'],['Resolution',study.settings.resolution+' cells/µm'],['Duration',study.settings.duration_fs+' fs']]
        : isSlabModeStudy(study)
        ? [['Execution target',targetsLabel(study.settings)],['Polarization',study.settings.polarization],['Modal orders','0–'+(study.settings.mode_count-1)],['Wavelengths',study.settings.wavelength_um.join(', ')+' µm'],['Resolution',study.settings.resolution+' cells/µm']]
        : isDbrStudy(study)
        ? [['Execution target',targetsLabel(study.settings)],['Resolution',study.settings.resolution+' cells/µm'],['Core D conductivity',study.settings.sigma_d_per_um+' c/µm'],['Carrier and photon model',study.settings.active_model?'Enabled':'Off']]
        : isStripModeStudy(study)
        ? [['Execution target',targetsLabel(study.settings)],['Mode family',study.settings.family],['Transverse grid',study.settings.resolution+' cells/µm'],['Vacuum wavelength',study.settings.wavelength_um+' µm']]
        : isFdfdStudy(study)
        ? [['Execution target',targetsLabel(study.settings)],['Polarization','TE · Ey'],['Lateral cells per period',String(study.settings.cells_per_period)],['Wavelengths',study.settings.wavelength_um.join(', ')+' µm'],['Incidence',study.settings.incidence_deg+'°']]
        : isPeriodicStudy(study)
        ? [['Execution target',targetsLabel(study.settings)],['Polarization',study.settings.study_type==='periodic-tm'?'TM · Hy':'TE · Ey'],['Fourier orders',String(2*study.settings.half_orders+1)],['Wavelengths',study.settings.wavelength_um.join(', ')+' µm'],['Incidence',study.settings.incidence_deg+'°']]
        : !isFieldStudy(study)
        ? [['Execution target',targetsLabel(study.settings)],['Wavelengths',study.settings.wavelength_min_um+'–'+study.settings.wavelength_max_um+' µm'],['Resolution',study.settings.resolution+' cells/µm'],['Samples',String(study.settings.frequency_points)]]
        : [['Execution target',targetsLabel(study.settings)],['Wavelength',study.settings.wavelength_um + ' µm'],['Resolution',study.settings.resolution + ' cells/µm'],['Duration',study.settings.duration_fs + ' fs']]
      ).map(([k,v])=><div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
      {electrostatic&&<ElectrostaticAdmission check={electroValidation}/>}
      {guideStudy&&<GuidePlan value={guideCheck.data}/>}
      {guideCheck.error&&<p role="alert" className="studio-error">{guideCheck.error}</p>}
      {wave&&<WaveAdmission check={waveValidation}/>}
      {eme&&<EmeAdmission check={emeValidation}/>}
      {beamz&&<BeamzAdmission check={beamzValidation}/>}
      {modes&&<ModeAdmission check={modeValidation}/>}
      {dbr&&dbrValidation.error&&<p className="studio-error" role="alert">{dbrValidation.error}</p>}
      {modal && <ModalAdmission value={validation}/>}
      {vectorStudy&&<StripAdmission check={vectorCheck}/>}
      {fdfdStudy&&<FdfdAdmission check={fdfdValidation}/>}
      {periodicStudy?.settings.study_type==='periodic-te'&&<AddFdfdStudy key={periodicStudy.id} project={project} source={periodicStudy} onCreated={(next,added)=>{onChange(next.studies);select(added.id);}}/>}
      {periodic && <DiffractionAdmission check={periodicValidation}/>}
      {film && <FilmAdmission admission={filmValidation}/>}
      {checkedField&&fieldValidation.error&&<p role="alert" className="studio-error">{fieldValidation.error}</p>}
      {checkedField&&fieldValidation.data!==undefined&&checkedField.settings.field_probe_um&&<p className="studio-muted">Electric-field probe at ({Object.values(checkedField.settings.field_probe_um).join(', ')}) µm · {checkedField.settings.solver==='fdtdx'?'FDTDX staggered-grid interpolation':'native Meep interpolation'}</p>}
      <div className="studio-tools"><button className="studio-action primary" disabled={busy || !available || !!running || invalidConfig} onClick={()=>void run()}>{busy ? 'Submitting…' : cell ? 'Run periodic polarization' : veme ? 'Run full-vector expansion' : vectorStudy ? 'Run strip mode' : fdfdStudy ? 'Run finite-difference study' : electrostatic ? 'Run electrostatic study' : guideStudy ? 'Run native waveguide study' : wave ? 'Run scalar wave study' : eme ? 'Run mode-matching study' : beamz ? 'Run planar pulse study' : modes ? 'Run guided-mode study' : dbr ? 'Run cavity study' : periodic ? 'Run diffraction study' : film ? 'Run causal-film study' : modal ? 'Run two-port study' : 'Run field study'}</button>
        <button className="studio-action" onClick={() => {setPickedTarget('');setEditing(true);}}>Edit study</button><CodeExport value={project} projectStudyId={study.id} disabled={invalidConfig} /></div>
      <details className="studio-queue"><summary>Schedule a study</summary>
        <label>Queue priority<select value={priority} onChange={e=>setPriority(e.target.value)}>
          <option value="normal">Normal</option><option value="high">High</option><option value="low">Low</option>
        </select></label>
        <label>Run after<select value={prerequisite} onChange={e=>setPrerequisite(e.target.value)}>
          <option value="">No prerequisite</option>
          {jobs.filter(j=>j.project?.id===project.id && ['running','queued','completed'].includes(j.status)).map(j=>
            <option key={j.id} value={j.id}>{j.id.slice(0,12)} · {j.status}</option>)}
        </select></label>
        <button className="studio-action" disabled={busy || !available || invalidConfig}
          onClick={()=>void run(true)}>Add to local queue</button>
      </details>
      <Suspense fallback={null}><ParameterSweep key={project.id+study.id} project={project} study={study} canQueue={available&&!invalidConfig}/></Suspense>
      {modalStudy&&<Suspense fallback={<p role="status">Reading mesh controls…</p>}><ModalMesh key={modalStudy.id} project={project} study={modalStudy} jobs={jobs} canQueue={available&&!invalidConfig}
        onQueued={rows=>setJobs(old=>[...old.filter(j=>!rows.some(r=>r.id===j.id)),...rows.map(r=>({id:r.id,status:r.status,
          project:{id:project.id,study_id:modalStudy.id},config:{study_type:modalStudy.settings.study_type,resolution:r.resolution}}))])}/></Suspense>}
      {!available && <p className="studio-muted">The selected execution target must be available to run.</p>}
    </>}
    {error && <p className="studio-error" role="alert">{error}</p>}
    {previous.length > 0 && <label className="studio-run-list">Saved runs<select value={jobId} onChange={e => void selectJob(e.target.value)}><option value="">Inspect a run…</option>{previous.map(j=><option key={j.id} value={j.id}>{j.id.slice(0,12)} · {j.status}</option>)}</select></label>}
    {pageSize === 100 && <button className="studio-action" onClick={loadOlder}>Load older project runs</button>}
    {job && <section className="study-results"><h3>Run <code>{job.id.slice(0,12)}</code></h3><p role="status">Run status · {job.status}</p>
      {study&&job.status==='completed'&&<RunInputProvenance project={project} study={study} saved={job.config}/>}
      {job.waiting_for && job.status==='queued' && <p>{job.waiting_for}</p>}
      {['queued','running'].includes(job.status) && <button className="studio-action" disabled={busy}
        onClick={()=>void cancel(job.id)}>Cancel run</button>}
      <details className="run-log"><summary>Worker log</summary><pre>{job.logs || 'No worker output recorded yet.'}</pre></details>
      {job.error && <p role="alert" className="studio-error">{job.error}</p>}{job.status === 'completed' && <>
        {job.config?.study_type==='electrostatic-capacitance'?<Suspense fallback={<p role="status">Reading electrostatic fields…</p>}><ElectrostaticResults key={job.id} id={job.id}/></Suspense>
        : job.config?.study_type==='scalar-angular-spectrum'?<Suspense fallback={<p role="status">Reading the measured wavefront…</p>}><ScalarWaveResults key={job.id} id={job.id} initialPlane={Math.max(0,(job.config.distances_um?.length??1)-1)}/></Suspense>
        : job.config?.study_type==='vector-periodic-cell'?<VectorCellResults key={job.id} id={job.id}/>
        : job.config?.study_type==='vector-eme'?<Suspense fallback={<p role="status">Reading finite-height sections…</p>}><VectorEmeResults key={job.id} id={job.id}/></Suspense>
        : job.config?.study_type==='planar-eme'?<Suspense fallback={<p role="status">Reading modal scattering fields…</p>}><EmeResults key={job.id} id={job.id}/></Suspense>
        : job.config?.study_type==='beamz-planar'?<Suspense fallback={<p role="status">Reading native pulse fields…</p>}><BeamzPlanarResults key={job.id} id={job.id}/></Suspense>
        : job.config?.study_type==='strip-vector-modes'?<StripModeResults key={job.id} id={job.id}/>
        : job.config?.study_type==='slab-modes'?<Suspense fallback={<p role="status">Reading measured guided modes…</p>}><SlabModeResults key={job.id} id={job.id}/></Suspense>
        : job.config?.study_type==='dbr-cavity-1d'?<Suspense fallback={<p role="status">Reading the cavity measurement…</p>}><DbrResults key={job.id} id={job.id}/></Suspense>
        : (job.config?.study_type==='periodic-te'||job.config?.study_type==='periodic-tm'||job.config?.study_type==='periodic-fdfd')?<Suspense fallback={<p role="status">Reading diffraction orders and fields…</p>}><DiffractionResults key={job.id} id={job.id} jobs={jobs} finiteDifference={job.config?.study_type==='periodic-fdfd'}/></Suspense>
        : job.config?.study_type==='causal-film-1d' ? <Suspense fallback={<p role="status">Reading measured film spectrum…</p>}><FilmResults key={job.id} id={job.id}/></Suspense>
        : job.config?.study_type==='waveguide-ports-3d' ? <>
          <Suspense fallback={<p role="status">Opening the measured matrix…</p>}><MatrixResults key={job.id} job={{id:job.id,config:{study_type:'waveguide-ports-3d'}}}/></Suspense>
          <details><summary>Inspect forward-device 3D fields</summary><VolumeSlices key={job.id} job={job}/></details>
        </> : <><VolumeSlices key={job.id} job={job}/>{job.config?.field_probe_um&&<Suspense fallback={<p role="status">Reading the measured field trace…</p>}><LayoutProbe key={job.id} id={job.id}/></Suspense>}</>}<div className="studio-tools"><a className="studio-action" href={'/api/jobs/' + job.id + '/export'}>Download results</a><a className="studio-action" href={'/api/jobs/' + job.id + '/reproduce'}>Download run Python + notebook</a></div><RunPassport key={job.id} jobId={job.id}/></>}
    </section>}
  </article></section>;
}
