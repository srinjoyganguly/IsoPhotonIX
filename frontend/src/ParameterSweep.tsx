import {StripSweepResults} from './StripSweepResults';
import type {StripMeshReport,StripMeasurement} from './StripSweepResults';
import {BasisConvergence} from './BasisConvergence';
import {useEffect, useRef, useState} from 'react';
import {request} from './api';
import {DesignObjective} from './DesignObjective';
import './diffraction.css';
import './sweep.css';
import type {Project, ProjectStudy} from './projectStore';

type AxisDraft = {parameter:string; objects:string[]; text:string};
type Axis = {parameter:string; objects:string[]; values:number[]; unit:string};
type Plan = {axes:Axis[]; solver:string; device:string; plan_sha256:string; cases:{index:number; coordinates:number[]; config_sha256:string}[]};
type NativeSample = {wavelength_um:number; valid:boolean; power:number|null; real:number|null; imag:number|null; phase_rad:number|null};
type Case = {index:number; coordinates:number[]; job_id:string; status:string; error:string|null; channel:string|null; samples:NativeSample[]; mode?:StripMeasurement};
type Report = {axes:Axis[]; count:number; complete:boolean; fully_submitted:boolean; cases:Case[]; mesh_comparison?:StripMeshReport|null};
type Ticket = {id:string;plan:string;axes?:AxisDraft[];sampling?:string;seed?:string;trials?:string; neffLimit?:string; areaLimit?:string};
const standardGeom = ['size.x','size.y','size.z','position.x','position.y','position.z','rotation_deg','refractive_index','radius','inner_radius'];
const numeric:Record<string,string> = {incidence_deg:'Incidence (°)',half_orders:'Fourier half-orders',resolution:'Resolution (cells/µm)',duration_fs:'Duration (fs)',wavelength_um:'Wavelength (µm)',pml_um:'Absorber thickness (µm)',cladding_index:'Cladding refractive index',top_index:'Top refractive index',bottom_index:'Bottom refractive index',frequency_points:'Wavelength samples'};
const pretty:Record<string,string> = {'size.x':'X size (µm)','size.y':'Y size (µm)','size.z':'Z size (µm)','position.x':'X position (µm)','position.y':'Y position (µm)','position.z':'Z position (µm)',rotation_deg:'Rotation (°)',refractive_index:'Refractive index',radius:'Outer radius (µm)',inner_radius:'Inner radius (µm)'};
const display = (v:number|null) => v===null?'Unresolved':Number(v.toPrecision(7)).toString();

function stored(key:string):Ticket|undefined {
  try { const v=JSON.parse(localStorage.getItem(key)||'null'); return v&&typeof v.id==='string'&&typeof v.plan==='string'?v:undefined; }
  catch {return undefined;}
}

export function ParameterSweep({project,study,canQueue}:{project:Project;study:ProjectStudy;canQueue:boolean}){
  const strip=study.settings.study_type==='strip-vector-modes';
  const geom=strip?['size.y','size.z','refractive_index']:standardGeom;
  const components=project.geometry.components??[];
  const solids=project.geometry.objects.filter(s=>!s.component_id);
  const [catalog,setCatalog]=useState<{id:string;parameters:{key:string;label:string;unit:string}[]}[]>([]);
  const hasComponents=components.length>0;
  useEffect(()=>{
    if(!hasComponents)return;
    let current=true;
    request<{components:typeof catalog}>('/api/library').then(data=>{if(current)setCatalog(data.components);}).catch(()=>{});
    return ()=>{current=false;};
  },[hasComponents]);
  const recipeKeys=[...new Set(components.flatMap(c=>Object.keys(c.parameters)))].sort();
  function members(parameter:string){
    const key=parameter.slice('component.'.length);
    return components.filter(c=>Object.hasOwn(c.parameters,key));
  }
  function recipeLabel(key:string){
    const family=catalog.find(f=>components.some(c=>c.family===f.id)&&f.parameters.some(p=>p.key===key));
    const entry=family?.parameters.find(p=>p.key===key);
    return entry?entry.label+(entry.unit?' ('+entry.unit+')':''):key.replaceAll('_',' ');
  }
  function targets(parameter:string){
    if(parameter.startsWith('component.'))return members(parameter).slice(0,1).map(c=>c.id);
    return geom.includes(parameter)?solids.slice(0,1).map(s=>s.id):[];
  }
  const physical=Object.entries(study.settings).filter(([k,v])=>k in numeric&&typeof v==='number').map(([k])=>k);
  const first=physical.includes('incidence_deg')?'incidence_deg':physical.includes('resolution')?'resolution':physical[0]||geom[0];
  const sourceKey='isophotonix.sweep.'+project.id+'.'+study.id;
  const [prior]=useState(()=>stored(sourceKey));
  const [axes,setAxes]=useState<AxisDraft[]>(()=>{
    const saved=prior?.axes;
    if(saved&&saved.length>0&&saved.length<=2&&saved.every(a=>typeof a.text==='string'&&Array.isArray(a.objects)&&(physical.includes(a.parameter)||geom.includes(a.parameter)||recipeKeys.some(k=>'component.'+k===a.parameter))))return saved;
    return [{parameter:first,objects:targets(first),text:''}];
  });
  const [neffLimit,setNeffLimit]=useState(prior?.neffLimit||'0.5');
  const [areaLimit,setAreaLimit]=useState(prior?.areaLimit||'1');
  const [plan,setPlan]=useState<Plan>(),[checked,setChecked]=useState(''),[ticket,setTicket]=useState<Ticket|undefined>(prior);
  const [report,setReport]=useState<Report>(),[error,setError]=useState(''),[pending,setPending]=useState(false);
  const [order,setOrder]=useState(0),[side,setSide]=useState('t'),[channel,setChannel]=useState('S21');
  const [refresh,setRefresh]=useState(0);
  const [sampling,setSampling]=useState(prior?.sampling==='independent-uniform'?'independent-uniform':'cartesian'),[seed,setSeed]=useState(prior?.seed||'416550'),[trials,setTrials]=useState(prior?.trials||'16');
  const epoch=useRef(0);
  const root='/api/projects/'+encodeURIComponent(study.id)+'/sweep/';
  const stripMesh=strip&&sampling==='cartesian'&&axes.length===1&&axes[0].parameter==='resolution';
  const current=JSON.stringify([project,study.id,axes,sampling,seed,trials,neffLimit,areaLimit]);
  const identity=useRef(current); identity.current=current;
  const validated=plan&&checked===current?plan:undefined;
  const periodic=study.settings.study_type==='periodic-te'||study.settings.study_type==='periodic-tm';
  function axisAt(i:number,patch:Partial<AxisDraft>){setAxes(prev=>prev.map((a,j)=>i===j?{...a,...patch}:a));}
  function body(){return {project,...(stripMesh?{strip_mesh_limits:{relative_neff:Number(neffLimit)/100,relative_area:Number(areaLimit)/100}}:{}),...(sampling==='independent-uniform'?{sampling:{kind:sampling,count:Number(trials),seed:Number(seed)}}:{}),axes:axes.map(a=>{
    const tokens=a.text.split(',').map(s=>s.trim());
    if(tokens.some(s=>s===''||!Number.isFinite(Number(s)))) throw new Error('Enter distinct numbers separated by commas.');
    if(a.parameter.startsWith('component.')&&!a.objects.length) throw new Error('Select the component instances to change.');
    if(geom.includes(a.parameter)&&!a.objects.length) throw new Error('Select one or more solids for the geometry change.');
    return {parameter:a.parameter,objects:a.objects,values:tokens.map(Number)};
  })};}
  async function preview(){
    setPending(true);setError('');setPlan(undefined);
    try{const result=await request<Plan>(root+'plan',body());if(identity.current===current){setPlan(result);setChecked(current);}}
    catch(e){setError(String(e));} finally{setPending(false);}
  }
  async function queue(){
    if(!validated)return;
    const run:Ticket={id:ticket?.plan===validated.plan_sha256?ticket.id:crypto.randomUUID(),plan:validated.plan_sha256,axes,sampling,seed,trials,neffLimit,areaLimit};
    try{localStorage.setItem(sourceKey,JSON.stringify(run));}catch{/* Storage is optional. */}
    setPending(true);setError('');setReport(undefined);
    try{const r=await request<{fully_submitted:boolean;error:unknown}>(root+'queue?request_id='+run.id,body());
      if(!r.fully_submitted)setError('Some cases are queued. Retry this plan to submit the rest. '+String(r.error||''));
    }catch(e){setError(String(e));}finally{setTicket(run);setRefresh(v=>v+1);setPending(false);}
  }
  useEffect(()=>{
    if(!ticket)return;
    const mark=++epoch.current;let timer:ReturnType<typeof setTimeout>;
    async function poll(){try{
      const r=await request<Report>('/api/analysis/project-sweeps/'+ticket!.id+'?direction='+side+'&order='+order+'&parameter='+channel);
      if(mark!==epoch.current)return;setReport(r);
      if(r.cases.some(c=>c.status==='running'||c.status==='queued'))timer=setTimeout(poll,2000);
    }catch(e){if(mark===epoch.current){setReport(undefined);setError(String(e));}}}
    void poll();return()=>{epoch.current++;clearTimeout(timer);};
  },[ticket,refresh,order,side,channel]);
  return <details className="studio-card sweep-panel"><summary>Parameter sweep</summary>
    <p>Change one or two parameters across a set of local runs. Each case keeps its editable design and measured results.</p>
    {strip&&<button className="studio-action" onClick={()=>{setSampling('cartesian');setAxes([{parameter:'resolution',objects:[],text:'32, 48, 64'}]);setPlan(undefined);}}>Set up strip mesh check</button>}
    {periodic&&<button className="studio-action" onClick={()=>{setSampling('cartesian');setAxes([{parameter:'half_orders',objects:[],text:'7, 15, 31, 63'}]);setPlan(undefined);}}>Set up basis convergence</button>}
    <label>Sampling method<select value={sampling} onChange={e=>setSampling(e.target.value)}><option value="cartesian">Cartesian grid</option><option value="independent-uniform">Independent uniform tolerance trials</option></select></label>
    {sampling==='independent-uniform'&&<><p>Enter a lower and upper bound for each physical parameter. Each trial draws independently from those uniform ranges.</p>
      <label>Number of trials<input type="number" min="4" max="32" value={trials} onChange={e=>setTrials(e.target.value)}/></label>
      <label>Random seed<input type="number" min="0" max="4294967295" value={seed} onChange={e=>setSeed(e.target.value)}/></label></>}
    {axes.map((a,i)=><fieldset key={i}><legend>Axis {i+1}</legend>
      <label>Parameter<select value={a.parameter} onChange={e=>axisAt(i,{parameter:e.target.value,objects:targets(e.target.value)})}>
        <optgroup label="Study settings">{physical.map(k=><option key={k} value={k}>{numeric[k]}</option>)}</optgroup>
        <optgroup label="Geometry">{geom.map(k=><option key={k} value={k}>{pretty[k]}</option>)}</optgroup>
        {recipeKeys.length>0&&<optgroup label="Component recipes">{recipeKeys.map(k=><option key={k} value={'component.'+k}>{recipeLabel(k)}</option>)}</optgroup>}</select></label>
      {geom.includes(a.parameter)&&<label>Solids to change together<select multiple value={a.objects} onChange={e=>axisAt(i,{objects:Array.from(e.target.selectedOptions,o=>o.value)})}>{solids.map(o=><option key={o.id} value={o.id}>{o.name} · {o.id}</option>)}</select></label>}
      {a.parameter.startsWith('component.')&&<label>Components to change together<select multiple value={a.objects} onChange={e=>axisAt(i,{objects:Array.from(e.target.selectedOptions,o=>o.value)})}>{members(a.parameter).map(c=><option key={c.id} value={c.id}>{c.family.replaceAll('_',' ')} · {c.id}</option>)}</select></label>}
      <label>Values, separated by commas<input value={a.text} onChange={e=>axisAt(i,{text:e.target.value})}/></label>
    </fieldset>)}
    {stripMesh&&<fieldset><legend>Mesh limits before running</legend>
      <label>Relative index limit (%)<input type="number" min=".000001" max="10" step="any" value={neffLimit} onChange={e=>setNeffLimit(e.target.value)}/></label>
      <label>Relative area limit (%)<input type="number" min=".000001" max="20" step="any" value={areaLimit} onChange={e=>setAreaLimit(e.target.value)}/></label>
      <p>Three mesh values give two adjacent checks. Each mode must pass its local confinement and field checks.</p>
    </fieldset>}
    <div className="studio-tools"><button className="studio-action" onClick={()=>axes.length===2?setAxes(axes.slice(0,1)):setAxes([...axes,{parameter:strip?'size.y':'size.x',objects:targets(strip?'size.y':'size.x'),text:''}])}>{axes.length===2?'Remove second parameter':'Add second parameter'}</button>
      <button className="studio-action" disabled={pending} onClick={()=>void preview()}>Preview sweep</button></div>
    {validated&&<><p>{validated.cases.length} validated configurations · {validated.solver} / {validated.device}</p>
      <ol>{validated.cases.map(c=><li key={c.index}>{c.coordinates.map((v,i)=>display(v)+' '+validated.axes[i].unit).join(' × ')}</li>)}</ol>
      <button className="studio-action primary" disabled={pending||!canQueue} onClick={()=>void queue()}>{ticket?.plan===validated.plan_sha256?'Resume same sweep':'Queue sweep'}</button></>}
    {error&&<p role="alert" className="studio-error">{error}</p>}
    {report&&<><h4>Measured sweep</h4><p>{report.cases.filter(c=>c.status==='completed').length} of {report.count} cases completed.</p>
      {periodic?<><label>Direction<select value={side} onChange={e=>setSide(e.target.value)}><option value="t">Transmission</option><option value="r">Reflection</option></select></label>
        <label>Signed order<input type="number" min={-63} max={63} value={order} onChange={e=>setOrder(Number(e.target.value))}/></label></>:
        study.settings.study_type==='waveguide-ports-3d'&&<label>Port coefficient<select value={channel} onChange={e=>setChannel(e.target.value)}>{['S11','S21','S12','S22'].map(s=><option key={s}>{s}</option>)}</select></label>}
      {strip?<StripSweepResults cases={report.cases} axes={report.axes} mesh={report.mesh_comparison}/>:<div className="diffraction-table" tabIndex={0} role="region" aria-label="Scrollable sweep measurements"><table><caption>Native samples at the recorded wavelengths</caption><thead><tr><th>Parameters</th><th>Channel</th><th>λ (µm)</th><th>Power</th><th>Phase (rad)</th></tr></thead>
        <tbody>{report.cases.flatMap(c=>c.samples.length?c.samples.map((s,k)=><tr key={c.index+'-'+k}><th title={c.coordinates.join(' × ')}>{c.coordinates.map(display).join(' × ')}</th><td>{c.channel}</td><td>{display(s.wavelength_um)}</td><td>{display(s.power)}</td><td>{display(s.phase_rad)}</td></tr>):
          [<tr key={c.index}><th title={c.coordinates.join(' × ')}>{c.coordinates.map(display).join(' × ')}</th><td colSpan={4}>{c.error||c.status}{c.status==='completed'?' · Individual results in run history':''}</td></tr>])}</tbody></table></div>}
      {ticket&&periodic&&report.axes.length===1&&report.axes[0].parameter==='half_orders'&&report.axes[0].values.length>=3&&
        <BasisConvergence key={ticket.id} requestId={ticket.id} finished={report.complete}/>}
      {ticket&&report.fully_submitted&&report.cases.every(c=>!['queued','running'].includes(c.status))&&(periodic||study.settings.study_type==='waveguide-ports-3d')&&
        <DesignObjective id={ticket.id} query={'direction='+side+'&order='+order+'&parameter='+channel} onRefine={next=>{
          setSampling('cartesian');setAxes(next.map(a=>({parameter:a.parameter,objects:a.objects,text:a.values.join(', ')})));setPlan(undefined);
        }}/>}
      {report.complete&&<a className="studio-action" href={'/api/analysis/project-sweeps/'+ticket?.id+'/reproduce'} download>Export sweep Python and notebook</a>}
    </>}
  </details>;
}
