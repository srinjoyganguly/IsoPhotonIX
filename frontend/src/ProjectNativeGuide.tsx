import {useEffect, useMemo, useState} from 'react';
import {useStudyAdmission} from './ProjectModalStudy';
import {useModeTarget} from './ProjectSlabModes';
import {basicExperiment,GuideExperimentControls,GuidePointControls,type GuideExperiment,type GuidePoint} from './GuideExperimentControls';
import {GuideSheetControls,SheetReceiverControls,type SheetSource} from './GuideSheetControls';
import type {NativeGuideStudy, Project} from './projectStore';

type Settings=NativeGuideStudy['settings'];
// Meep's first step at or after 60 fs is one step short at 52 cells/µm.
const fineDuration=18/.299792458;

export function guideDuration(s:Settings) {
  return s.resolution===52&&s.duration_fs===fineDuration
    ? '≈ '+fineDuration.toFixed(6)+' fs'
    : s.duration_fs+' fs';
}
type Parameter='wavelength_um'|'cladding_index'|'resolution'|'duration_fs'|'pml_um';
const fields:[Parameter,string,number,number,number|'any'][]=[
  ['wavelength_um','Vacuum wavelength (µm)',.5,3,'any'],['cladding_index','Cladding index',1,2.5,'any'],
  ['resolution','Resolution (cells/µm)',10,32,1],['duration_fs','Duration (fs)',20,150,'any'],
  ['pml_um','PML thickness (µm)',.5,1.5,'any'],
];
export function nativeGuideTarget(s:Pick<Settings,'solver'|'device'>){
  return '/api/guide/target?solver='+s.solver+'&device='+s.device;
}
function GuideOptions(){
  return <>
    <option value="meep/cpu">Meep · CPU</option><option value="meep/gpu">Meep · NVIDIA GPU</option>
    <option value="fdtdx/cpu">FDTDX · CPU</option><option value="fdtdx/gpu">FDTDX · NVIDIA GPU</option>
  </>;
}
export function GuideStarter({ready}:{ready:(target:string)=>void}){
  const [target,setTarget]=useState(''),[retry,setRetry]=useState(0);
  const [wide,setWide]=useState(false);
  const [solver,device]=target.split('/') as [Settings['solver'],Settings['device']];
  const probe=useModeTarget(!!target,retry,target?nativeGuideTarget({solver,device}):'');
  useEffect(()=>ready(probe?.available?(target==='meep/gpu'&&wide?target+'/wide':target):''),[probe,target,ready,wide]);
  return <>
    <label>Execution target<select required value={target} onChange={e=>{ready('');setWide(false);setTarget(e.target.value);}}>
      <option value="">Choose a local solver and device</option><GuideOptions/>
    </select></label>
    {target==='meep/gpu'&&<>
      <label>Simulation width (y)<select value={wide?'wide':'standard'} onChange={e=>{ready('');setWide(e.target.value==='wide');}}>
        <option value="standard">4 µm · Standard</option>
        <option value="wide">4.5 µm · Extra side clearance</option>
      </select></label>
      {wide&&<p className="studio-muted">Moves both side absorbers 250 nm farther from the core. The core and source stay fixed. Fine meshes at 36 and 40 cells/µm require separate memory checks.</p>}
    </>}
    <p className="studio-muted">Launch an Ey sheet into a straight guide. Open Studies &amp; results to adjust the mesh, run and inspect the final 3D field.</p>
    {target && (!probe ? <p role="status">Checking the selected worker…</p> : probe.available
      ? <p role="status">Available locally{probe.device_name?' · '+probe.device_name:''}</p>
      : <><p role="alert">{probe.reason}</p><button className="studio-action" type="button" onClick={()=>setRetry(n=>n+1)}>Recheck target</button></>)}
  </>;
}
export type GuideValidation={valid:boolean;estimate:{grid:number[];cells:number;cell_limit:number;cell_updates:number;update_limit:number;estimated_steps:number;planning_memory_mib:number;planning_device_mib?:number;minimum_free_mib:{host:number;device:number;disk:number}|null;queue_free_mib?:{host:number;gpu:number;disk:number}}};
export function GuidePlan({value}:{value?:GuideValidation}){
  if (!value?.valid) return null;
  const {grid,cells,cell_limit,cell_updates,update_limit,estimated_steps,planning_memory_mib,minimum_free_mib:free,queue_free_mib:queue}=value.estimate;
  const device=value.estimate.planning_device_mib;
  const separate=device!=null&&queue&&free;
  return <section className={separate?'guide-plan guide-split':'guide-plan'} aria-label="Waveguide run estimate" aria-live="polite">
    <article className="guide-counts">
    <strong>{grid.join(' × ')} cells · {estimated_steps.toLocaleString()} estimated steps</strong>
    {([['Cells',cells,cell_limit],['Cell updates',cell_updates,update_limit]] as const).map(([label,n,total])=>
      <div key={label}><span>{label}</span><span>{n.toLocaleString()} / {total.toLocaleString()}</span>
        <progress aria-label={label+' used'} value={n} max={total}/></div>)}
    </article>
    {separate ? <>
      <table className="guide-budget" aria-label="Queue admission">
        <thead><tr><th scope="col">Resource</th><th scope="col">Model</th><th scope="col">Required free</th></tr></thead>
        <tbody>{([['GPU',device,queue.gpu],['RAM',planning_memory_mib,queue.host],['Disk',null,queue.disk]] as const)
          .map(([label,model,minimum])=><tr key={label}><th scope="row">{label}</th>
            <td>{model==null?<span aria-label="No model allowance">—</span>:model.toLocaleString()+' MiB'}</td>
            <td><b>{minimum.toLocaleString()} MiB</b></td></tr>)}</tbody>
      </table>
      <p><strong>Before launch</strong> · Studio, Python and notebooks check the required free capacity. It includes room for the solver and a reserve.</p>
    </> : <span>{planning_memory_mib.toLocaleString()} MiB planning allowance</span>}
    {!separate&&free&&free.device>8192&&<p>Launch checks require the listed free GPU, RAM and disk capacity immediately before allocation, including in Python and notebook runs.</p>}
    {free&&free.device<=8192&&<p>Large grid · Launch checks for {free.device/1024} GiB free GPU memory, {free.host/1024} GiB free RAM and {free.disk/1024} GiB free disk. A busy or undersized device stops the run.</p>}
    {queue&&!separate&&<div className="guide-reserve" aria-label="Queue admission">
      <strong>Free capacity to start in the queue</strong>
      {([['GPU',queue.gpu],['RAM',queue.host],['Disk',queue.disk]] as const).map(([label,n])=>
        <span key={label}>{label} <b>{n.toLocaleString()} MiB</b></span>)}
    </div>}
  </section>;
}
export function ProjectNativeGuide({project,study,onApply}:{project:Project;study:NativeGuideStudy;onApply:(v:NativeGuideStudy)=>void}){
  const [name,setName]=useState(study.name),[target,setTarget]=useState(study.settings.solver+'/'+study.settings.device);
  const [parameters,setParameters]=useState(()=>Object.fromEntries(fields.map(([key])=>[key,String(study.settings[key])])));
  const [experiment,setExperiment]=useState<GuideExperiment|undefined>(study.settings.experiment);
  const [sheetProbes,setSheetProbes]=useState<GuidePoint[]>(study.settings.sheet_probes_um??[]);
  const [windowCycles,setWindowCycles]=useState<number|undefined>(study.settings.sheet_window_cycles);
  const [bands,setBands]=useState<1|2>(study.settings.sheet_mode_count??1);
  const [receivers,setReceivers]=useState<number[]>(study.settings.sheet_modal_x_um??[]);
  const [sheetSource,setSheetSource]=useState<SheetSource|undefined>(study.settings.sheet_source);
  const selected=useMemo(()=>{
    const [solver,device]=target.split('/') as [Settings['solver'],Settings['device']];
    const values=Object.fromEntries(fields.map(([key])=>[key,parameters[key].trim()===''?NaN:Number(parameters[key])]));
    const drive=sheetSource&&!experiment?{...sheetSource,direction:solver==='fdtdx'?sheetSource.direction:undefined}:undefined;
    return {...study,name:name.trim(),settings:{...study.settings,...values,solver,device,experiment,sheet_source:drive,sheet_window_cycles:!experiment&&receivers.length?windowCycles:undefined,sheet_mode_count:!experiment&&receivers.length&&bands===2?bands:undefined,sheet_modal_x_um:!experiment&&receivers.length?receivers:undefined,sheet_probes_um:!experiment&&sheetProbes.length?sheetProbes:undefined}};
  },[bands,experiment,name,parameters,receivers,sheetProbes,sheetSource,study,target,windowCycles]);
  const {x,y,z}=project.geometry.domain;
  const standard=x===8&&y===4&&z===4,wide=x===8&&y===4.5&&z===4;
  const meshes=wide?[36,40]:standard?[32,36,40,52]:[32];
  const limit=(k:Parameter,max:number)=>k==='resolution'&&target==='meep/gpu'?Math.max(...meshes):max;
  const valid=!!name.trim()&&fields.every(([k,,min,max,step])=>selected.settings[k]>=min&&selected.settings[k]<=limit(k,max)&&(step==='any'||Number.isInteger(selected.settings[k])));
  const check=useStudyAdmission<GuideValidation>(project,valid?selected:undefined,'/api/validate3d');
  const available=useModeTarget(true,0,nativeGuideTarget(selected.settings));
  return <form className="studio-form" onSubmit={e=>{e.preventDefault();if(valid&&check.data?.valid&&available?.available)onApply(selected);}}>
    <label>Study name<input required value={name} maxLength={120} onChange={e=>setName(e.target.value)}/></label>
    <label>Execution target<select value={target} onChange={e=>setTarget(e.target.value)}>
      <GuideOptions/>
    </select></label>
    {target==='meep/gpu'&&<p className="studio-muted">Use the default Ey sheet, final fields and whole cells on all three axes. Custom sources, point probes and modal planes require another target.</p>}
    {target==='meep/gpu'&&<fieldset className="guide-mesh">
      <legend>Mesh presets</legend>
      <div>{meshes.map(r=>{
        const duration=r===52?fineDuration:60;
        const label=r===52?'1,872 steps':duration+' fs';
        return <button type="button" key={r}
          aria-label={'Set fine mesh · '+r+' cells/µm · '+label}
          aria-pressed={selected.settings.resolution===r&&selected.settings.duration_fs===duration}
          onClick={()=>setParameters({...parameters,resolution:String(r),duration_fs:String(duration)})}>
          <b>{r} cells/µm</b><span>{Number((1000/r).toFixed(2))} nm spacing</span>
          <span>{(Math.round(x*r)*Math.round(y*r)*Math.round(z*r)/1e6).toFixed(2)} M cells</span>
        </button>;
      })}</div>
      {(wide||standard)&&<p>Fine presets require the original guide, 1.55 µm wavelength, default Ey sheet and 0.75 µm PML. Choosing one sets resolution and duration.</p>}
      {standard&&<p className="guide-clock" role="status">
        {selected.settings.resolution===52
          ? <><b>52 cells/µm · 1,872 steps</b>Use the preset’s exact duration (about 60.041537 fs). Entering 60 fs stops one step early.</>
          : <>32, 36 and 40 use a 60 fs request. The 52 preset uses 1,872 steps to reach the same final time.</>}
      </p>}
      {wide&&<p>The 32 cells/µm mesh exceeds the general cell limit for this domain. The two fine presets have fixed geometry and time limits.</p>}
    </fieldset>}
    {target!=='meep/gpu'&&Number(parameters.resolution)>32&&<p role="alert">Use at most 32 cells/µm on this target.</p>}
    <div className="field-grid">{fields.map(([key,title,min,max,step])=><label key={key}>{title}
      <input type="number" required min={min} max={limit(key,max)} step={step} value={parameters[key]} onChange={e=>setParameters({...parameters,[key]:e.target.value})}/></label>)}</div>
    {target==='meep/cpu'&&<><label>Excitation and readout<select value={experiment?'custom':'sheet'} onChange={e=>{
      if(e.target.value==='custom'){setExperiment(current=>current??basicExperiment());if(Number(parameters.duration_fs)<100)setParameters({...parameters,duration_fs:'120'});}
      else setExperiment(undefined);
    }}><option value="sheet">Sheet source and final field</option><option value="custom">Custom sources and modal planes</option></select></label>
      {experiment&&<GuideExperimentControls value={experiment} onChange={setExperiment}/>}</>}
    {experiment&&target!=='meep/cpu'&&<p role="alert">Custom modal planes require Meep CPU. Select Meep CPU to edit or remove them.</p>}
    {!experiment&&<>
      <GuideSheetControls source={sheetSource} initialX={-project.geometry.domain.x/2+Number(parameters.pml_um)+.5}
        directed={selected.settings.solver==='fdtdx'} onChange={setSheetSource}/>
      <SheetReceiverControls positions={receivers} onChange={setReceivers} bands={bands} setBands={setBands} windowCycles={windowCycles} setWindowCycles={setWindowCycles} enabled={selected.settings.solver==='fdtdx'}/>
      <GuidePointControls probes={sheetProbes} updateProbes={setSheetProbes}/>
    </>}
    {check.error&&<p className="studio-error" role="alert">{check.error}</p>}
    {available&&!available.available&&<p role="alert">{available.reason}</p>}
    <GuidePlan value={check.data}/>
    <button className="studio-action primary" disabled={!valid||!check.data?.valid||!available?.available}>Apply settings</button>
  </form>;
}
