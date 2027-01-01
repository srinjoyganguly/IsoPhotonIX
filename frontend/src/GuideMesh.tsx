import {useEffect,useRef,useState} from 'react';
import {request} from './api';
import './guideMesh.css';

type Excitation={experiment?:unknown;sheet_source?:unknown;sheet_modal_x_um?:unknown[]|null;sheet_probes_um?:unknown[]|null;sheet_mode_count?:number;sheet_window_cycles?:number|null};
export function plainGuide(c:Excitation){
  return !(c.experiment||c.sheet_source||c.sheet_modal_x_um?.length||c.sheet_probes_um?.length||
    (c.sheet_mode_count??1)!==1||c.sheet_window_cycles!=null);
}
type Choice={id:string;status:string;config:Excitation&{solver:string;device:string;study_type:string;resolution:number}};
type Run={id:string;resolution:number;steps:number;actual_fs:number;requested_fs?:number;ey:number[]};
type XYZ={x:number;y:number;z:number};
type Box={id:string;kind:string;rotation_deg:number;position:XYZ;size:XYZ};
type Metrics={maximum_index:number;maximum_abs:number;relative_l2:number|null;relative_mean_square:number|null};
type Section={x_um:number;coarse:number[];fine:number[];metrics:Metrics};
type Profile={axis:'x'|'y';fixed:number;position:number[];coarse:Run;fine:Run;metrics:Metrics};
type Trace={
  kind:'guide-mesh-trace';coarse:Run;fine:Run;x_um:number[];
  physical_inputs:{actual_device:string;objects:Box[]};
  y_um:number;z_um:number;metrics:Metrics;
  transverse:null|{y_um:number[];profiles:Section[]};
};

const fmt=(n:number)=>Number(n.toPrecision(6)).toString();
const percent=(n:number|null)=>n===null?'Undefined':(100*n).toFixed(3)+'%';
const colour=['#ffb782','#61e7d0','#b6acff'];

function profiles(d:Trace):Profile[]{
  const lines:Profile[]=[{axis:'x',fixed:0,position:d.x_um,coarse:d.coarse,fine:d.fine,metrics:d.metrics}];
  if(d.transverse){
    const {y_um,profiles}=d.transverse;
    for(const s of profiles)lines.push({
      axis:'y',fixed:s.x_um,position:y_um,metrics:s.metrics,
      coarse:{...d.coarse,ey:s.coarse},fine:{...d.fine,ey:s.fine},
    });
  }
  return lines;
}

function metricsAgree({coarse:a,fine:b,metrics:m,axis,position:t,fixed}:Profile,k:number){
  if(fixed!==[0,1,1.5,2][k]||t.length!==101||
     t.some((v,i)=>!Number.isFinite(v)||Math.abs(v-(axis==='x'?i/40:i/50-1))>1e-12)||
     [a,b].some(r=>r.ey.length!==101||!r.ey.every(Number.isFinite))||
     !Number.isFinite(m.maximum_abs)||[m.relative_l2,m.relative_mean_square].some(v=>v!==null&&(!Number.isFinite(v)||v<0)))
    return false;
  const norm=(v:number[])=>Math.hypot(...v);
  const e=norm(b.ey);
  const delta=b.ey.map((v,k)=>Math.abs(v-a.ey[k]));
  const peak=Math.max(...delta);
  const close=(v:number|null,w:number)=>v!==null&&Math.abs(v-w)<=1e-12*Math.max(1,w);
  return m.maximum_index===delta.indexOf(peak)&&m.maximum_abs===peak&&
    (e===0?m.relative_l2===null&&m.relative_mean_square===null:
      close(m.relative_l2,norm(delta)/e)&&close(m.relative_mean_square,Math.abs((norm(a.ey)/e)**2-1)));
}

function save(d:Trace,line:Profile,format:'csv'|'json'){
  const {coarse:a,fine:b,axis,fixed,position}=line;
  const data=format==='json'?JSON.stringify(d,null,2)+'\n':
    ['x_um,y_um,z_um,coarse_cells_per_um,fine_cells_per_um,coarse_Ey_au,fine_Ey_au,fine_minus_coarse_au',
     ...position.map((v,i)=>[axis==='x'?v:fixed,axis==='y'?v:0,0,a.resolution,b.resolution,a.ey[i],b.ey[i],b.ey[i]-a.ey[i]].join(','))].join('\r\n')+'\r\n';
  const link=document.createElement('a');
  link.href=URL.createObjectURL(new Blob([data],{type:format==='csv'?'text/csv':'application/json'}));
  const suffix=format==='csv'&&axis==='y'?'-x'+fixed+'um':'';
  link.download=['guide',a.id,b.id].join('-')+suffix+'.'+format;
  link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),1000);
}

type Marks = {a?:number;b?:number};
function interval(line:Profile,marks:Marks){
  const {a,b}=marks;
  if(a===undefined||b===undefined||a===b)return null;
  const lo=Math.min(a,b),hi=Math.max(a,b);
  const delta=line.fine.ey.map((v,j)=>v-line.coarse.ey[j]);
  const selected=delta.slice(lo,hi+1);
  const difference=Math.hypot(...selected);
  const fine=Math.hypot(...line.fine.ey.slice(lo,hi+1));
  const total=Math.hypot(...delta);
  const peak=Math.max(...selected.map(Math.abs));
  return {a,b,lo,hi,peak,peakIndex:lo+selected.findIndex(v=>Math.abs(v)===peak),
    span:line.position[hi]-line.position[lo],count:selected.length,
    rms:difference/Math.sqrt(selected.length),
    relative:fine>0?difference/fine:null,share:total>0?(difference/total)**2:null};
}

function saveInterval(line:Profile,range:NonNullable<ReturnType<typeof interval>>){
  const {axis,position,fixed,coarse,fine}=line;
  const {a,b,lo,hi}=range;
  const rows=['sample,marker,x_um,y_um,z_um,coarse_cells_per_um,fine_cells_per_um,actual_fs,coarse_Ey_au,fine_Ey_au,fine_minus_coarse_au'];
  for(let j=lo;j<=hi;j++){
    rows.push([j,j===a?'A':j===b?'B':'',axis==='x'?position[j]:fixed,axis==='y'?position[j]:0,
      0,coarse.resolution,fine.resolution,fine.actual_fs,coarse.ey[j],fine.ey[j],fine.ey[j]-coarse.ey[j]].join(','));
  }
  const link=document.createElement('a');
  link.href=URL.createObjectURL(new Blob([rows.join('\r\n')+'\r\n'],{type:'text/csv'}));
  link.download=['guide',coarse.id,fine.id,axis,fixed,'A'+a,'B'+b].join('-')+'.csv';
  link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),1000);
}

function Profiles({data}:{data:Trace}){
  const rows=profiles(data);
  const [active,setActive]=useState(0);
  const scale=Math.max(...rows.map(v=>v.metrics.maximum_abs))||1;
  return <>
    {rows.length>1?<div className="mesh-lines" role="group" aria-label="Ey profiles at z = 0 µm">
      {rows.map(({fine,coarse,metrics,axis,fixed},k)=>{
        const label=axis==='x'?'Centreline':'x = '+fixed+' µm';
        return <button key={label} type="button" aria-pressed={k===active}
          aria-label={label+' · relative L2 '+percent(metrics.relative_l2)} onClick={()=>setActive(k)}>
          <span>{label}</span>
          <svg aria-hidden="true" viewBox="0 0 100 26" preserveAspectRatio="none">
            <path d="M0 13h100" stroke="#66829b" strokeDasharray="3 3" />
            <polyline fill="none" stroke={colour[2]} vectorEffect="non-scaling-stroke" strokeWidth="1.4"
              points={fine.ey.map((v,i)=>i+','+(13-11*(v-coarse.ey[i])/scale)).join(' ')}/>
          </svg>
          <small>L2 {percent(metrics.relative_l2)}</small>
        </button>;
      })}
    </div>:<p>Only the centreline fits. A transverse profile needs y = −1 to 1 µm inside the grid, away from the absorber.</p>}
    <Plot key={active} data={data} line={rows[active]}/>
  </>;
}

function Plot({data:d,line}:{data:Trace;line:Profile}){
  const {coarse:a,fine:b,position:x,metrics:m,axis,fixed}=line;
  const along=axis==='x';
  const plane=along?'y = 0':'x = '+fixed;
  const ticks=along?[0,.5,1,1.5,2,2.5]:[-1,-.5,0,.5,1];
  const core=!along&&d.physical_inputs.objects.find(o=>o.id==='core'&&o.kind==='box'&&o.rotation_deg===0&&
    Math.abs(fixed-o.position.x)<o.size.x/2&&Math.abs(o.position.z)<o.size.z/2);
  const edges=core?[core.position.y-core.size.y/2,core.position.y+core.size.y/2]:[];
  const drawn=edges.length===2&&edges[0]>=-1&&edges[1]<=1&&edges[0]<edges[1];
  const [i,select]=useState(m.maximum_index);
  const diff=b.ey.map((v,k)=>v-a.ey[k]);
  const all=[a.ey,b.ey,diff];
  const peak=Math.max(...a.ey.map(Math.abs),...b.ey.map(Math.abs));
  const largest=Math.max(...diff.map(Math.abs));
  const xAt=(k:number)=>k*6;
  const yAt=(row:number,v:number)=>row===2?242-39*v/(largest||1):92-76*v/(peak||1);
  const slider=useRef<HTMLInputElement>(null);
  const [marks,mark]=useState<Marks|null>(null);
  const range=marks&&interval(line,marks);
  const next=marks&&!range?(marks.a===undefined?'A':'B'):null;
  const pick=(j:number)=>{
    if(next==='A')mark({a:j});
    if(next==='B'&&j!==marks?.a)mark({...marks,b:j});
  };
  const focusCursor=()=>slider.current?.focus({preventScroll:true});
  const sample=(client:number,svg:SVGSVGElement)=>{
    const box=svg.getBoundingClientRect();
    return Math.min(100,Math.max(0,Math.round(100*(client-box.left)/box.width)));
  };
  return <>
    <div className="mesh-summary">
      <span>Relative L2<b>{percent(m.relative_l2)}</b></span>
      <span>Mean-square change<b>{percent(m.relative_mean_square)}</b></span>
      <span>Largest |ΔEy|<b>{fmt(m.maximum_abs)} a.u.</b></span>
      <div className="mesh-tools">
        <button type="button" onClick={()=>{select(m.maximum_index);focusCursor();}}>Go to maximum</button>
        <button type="button" aria-pressed={marks!==null} onClick={()=>{
          mark(marks?null:{});
          if(!marks)focusCursor();
        }}>Measure interval</button>
      </div>
    </div>
    <div className="mesh-legend">
      <b>Ey (a.u.) along {axis} (µm) · {plane} µm</b>
      {[a,b].map((row,k)=><span key={row.id} style={{color:colour[k]}}>
        {k===0?'┄ Coarse':'━ Fine'} · {row.resolution} cells/µm
      </span>)}
    </div>
    <div className="mesh-chart">
      <div className="mesh-axis">{[peak,0,-peak,largest,0,-largest].map((v,k)=>
        <span key={k} style={{top:[16,92,168,203,242,281][k]/3+'%'}}>{v?Number(v.toPrecision(3)):0}</span>)}</div>
      <svg role="img" aria-label={'Ey on two meshes along '+axis+' at '+plane+' µm and fine minus coarse below'} viewBox="0 0 600 300" preserveAspectRatio="none"
        onPointerMove={e=>{if(e.pointerType==='mouse'||e.buttons)select(sample(e.clientX,e.currentTarget));}}
        onPointerDown={e=>select(sample(e.clientX,e.currentTarget))}
        onClick={e=>{const j=sample(e.clientX,e.currentTarget);select(j);pick(j);}}>
        <rect y="197" width="600" height="90" fill="#191f35"/>
        {drawn&&<g className="mesh-core" aria-hidden="true">
          <rect x={(1+edges[0])*300} y="8" width={(edges[1]-edges[0])*300} height="280" fill="#6ea7ff" opacity=".085"/>
          {edges.map(y=><path key={y} d={'M'+(1+y)*300+' 8v280'} stroke="#76a9e8" strokeDasharray="2 4"/>)}
        </g>}
        {ticks.map((t,k)=><path key={t} d={'M'+k*600/(ticks.length-1)+' 8v280'} stroke="#30445c" className="mesh-grid-line"/> )}
        {marks&&<g className="mesh-markers" aria-hidden="true" pointerEvents="none">
          {range&&<rect x={xAt(range.lo)} y="8" width={xAt(range.hi-range.lo)} height="280" fill="#f4cd75" opacity=".10"/>}
          {[marks.a,marks.b].map((j,k)=>j===undefined?null:
            <path key={k} d={'M'+xAt(j)+' 8v280'} stroke="#ffd27c" strokeWidth="2"
              strokeDasharray={k?'2 3':undefined} vectorEffect="non-scaling-stroke"/>)}
        </g>}
        {[16,92,168,203,242,281].map(y=><path key={y} d={'M0 '+y+'h600'} stroke={y===92||y===242?'#728096':'#294057'}/>)}
        {all.map((row,k)=><polyline key={k} fill="none" stroke={colour[k]} vectorEffect="non-scaling-stroke"
          strokeWidth={k===0?2.7:1.8} strokeDasharray={k===0?'6 4':undefined}
          points={row.map((v,j)=>xAt(j)+','+yAt(k,v)).join(' ')}/>)}
        <path d={'M'+xAt(i)+' 8v280'} stroke="#e7f4ff" strokeDasharray="4 3" vectorEffect="non-scaling-stroke"/>
      </svg>
      {all.map((row,k)=><i key={k} style={{left:i+'%',top:yAt(k,row[i])/3+'%',background:colour[k]}}/>)}
      {[marks?.a,marks?.b].map((j,k)=>j===undefined?null:
        <span key={k} className={'mesh-pin'+(k?' second':'')} aria-hidden="true"
          style={{left:j+'%',transform:j>50?'translateX(-100%)':undefined}}>{k?'B':'A'}</span>)}
      <strong>ΔEy · fine − coarse</strong>
      <div className="mesh-ticks">{ticks.map(v=><span key={v}>{v}</span>)}</div>
      <input ref={slider} type="range" min="0" max="100" step="1" value={i}
        onKeyDown={e=>{
          if(e.key==='Escape')mark(null);
          if(e.key==='Enter'&&next){e.preventDefault();if(!e.repeat)pick(i);}
        }} aria-label={along?'Centreline sample':'Transverse sample'} aria-valuetext={axis+' '+fmt(x[i])+' micrometres'}
        onChange={e=>select(Number(e.target.value))}/>
    </div>
    <div className="mesh-probe" role="status">
      <b>{axis} {x[i].toFixed(3)} µm</b>
      {['Coarse','Fine','ΔEy'].map((s,k)=><span key={s} style={{color:colour[k]}}>{s} {fmt(all[k][i])}</span>)}
    </div>
    {marks&&<div className="mesh-interval" role="group" aria-label="Interval measurement">
      <div className="mesh-mark-bar">
        {(['a','b'] as const).map((k,j)=>{
          const index=marks[k];
          return <span key={k} className={next===k.toUpperCase()?'active':''}>
            <b>{j?'B':'A'}</b> {index===undefined?'—':x[index].toFixed(3)+' µm'}
          </span>;
        })}
        {next&&<button type="button" disabled={i===marks.a} onClick={()=>{pick(i);focusCursor();}}>Set {next} at cursor</button>}
        {range&&<button type="button" onClick={()=>{mark({});focusCursor();}}>New interval</button>}
        <button type="button" onClick={()=>mark(null)}>Clear interval</button>
      </div>
      {next&&<p role="status">Click the plot to set {next}, or move the slider and press Enter.{next==='B'&&' Choose a different sample from A.'}</p>}
      {range&&<>
        <dl className="mesh-measures" aria-live="polite">
          <div><dt>Span · {range.count} samples</dt><dd>{fmt(range.span)} µm</dd></div>
          <div><dt>RMS of ΔEy</dt><dd>{fmt(range.rms)} a.u.</dd></div>
          <div><dt>Interval L2 change</dt><dd>{percent(range.relative)}</dd></div>
          <div><dt>Share of squared ΔEy</dt><dd>{percent(range.share)}</dd></div>
        </dl>
        <p>Includes both endpoints. L2 uses the finer field in this interval. The share compares squared differences here with the entire line.</p>
        <div className="mesh-actions">
          <button type="button" onClick={()=>{select(range.peakIndex);focusCursor();}}>Go to interval maximum</button>
          <button type="button" onClick={()=>saveInterval(line,range)}>Export interval CSV</button>
        </div>
      </>}
    </div>}
    {drawn&&<p className="mesh-core-note">Drawn core · y = {fmt(edges[0])} to {fmt(edges[1])} µm</p>}
    {a.requested_fs!==undefined&&b.requested_fs!==undefined&&a.requested_fs!==b.requested_fs&&
      <p>Stop requests of {a.requested_fs} and {b.requested_fs.toFixed(6)} fs reached the same physical time on these meshes.</p>}
    <p>{d.physical_inputs.actual_device} · {a.actual_fs.toFixed(6)} fs · {a.steps} and {b.steps} steps. Both changes use the finer trace as the denominator.
      One snapshot cannot establish power, phase or full-volume convergence.</p>
    <div className="mesh-actions">
      <button onClick={()=>save(d,line,'csv')}>Export trace CSV</button>
      <button onClick={()=>save(d,line,'json')}>Export mesh report</button>
    </div>
  </>;
}

export function GuideMesh({id,resolution,device}:{id:string;resolution:number;device:string}){
  const [open,setOpen]=useState(false);
  const [choices,setChoices]=useState<Choice[]|null>(null);
  const [other,choose]=useState('');
  const [error,fail]=useState('');
  const [data,setData]=useState<Trace|null>(null);
  const [attempt,retry]=useState(0);
  const [busy,setBusy]=useState(false);
  useEffect(()=>{
    if(!open)return;
    const ctrl=new AbortController();
    request<Choice[]>('/api/jobs',undefined,ctrl.signal).then(list=>{
      if(!ctrl.signal.aborted)setChoices(list.filter(r=>r.id!==id&&r.status==='completed'&&
        r.config.study_type==='waveguide-3d'&&plainGuide(r.config)&&r.config.solver==='meep'&&r.config.device===device&&r.config.resolution!==resolution));
    }).catch(e=>{if(!ctrl.signal.aborted)fail(e.message);});
    return ()=>ctrl.abort();
  },[id,open,resolution,device]);
  useEffect(()=>{
    if(!open||!other)return;
    const ctrl=new AbortController();
    setBusy(true);
    request<Trace>('/api/guide-mesh',{reference_run_id:other,candidate_run_id:id},ctrl.signal).then(value=>{
      if(ctrl.signal.aborted)return;
      const {coarse:a,fine:b}=value;
      if(value.kind!=='guide-mesh-trace'||!((a.id===id&&b.id===other)||(a.id===other&&b.id===id))
        ||!(a.resolution<b.resolution)||(a.id===id?a.resolution:b.resolution)!==resolution
        ||(a.id===id?b.resolution:a.resolution)!==choices?.find(row=>row.id===other)?.config.resolution
        ||value.physical_inputs.actual_device!==(device==='gpu'?'cuda:0':'CPU')
        ||[a,b].some(r=>!Number.isFinite(r.actual_fs)||!Number.isInteger(r.steps)||r.steps<1)
        ||Math.abs(a.actual_fs-b.actual_fs)>1e-6
        ||value.z_um!==0||value.y_um!==0||(value.transverse!==null&&value.transverse.profiles.length!==3)
        ||!profiles(value).every(metricsAgree))
        throw Error('The mesh traces do not match the selected runs.');
      setData(value);
    }).catch(e=>{if(!ctrl.signal.aborted)fail(e.message);}).finally(()=>{if(!ctrl.signal.aborted)setBusy(false);});
    return ()=>ctrl.abort();
  },[id,open,other,attempt,device,resolution,choices]);
  const reset=()=>{setData(null);fail('');setBusy(false);};
  return <details className="mesh-comparison" onToggle={e=>{
    setOpen(e.currentTarget.open);setChoices(null);choose('');reset();
  }}>
    <summary>Compare meshes · Ey profiles</summary>
    {open&&<section aria-label="Guide mesh comparison">
      <p>Compare {resolution} cells/µm with another completed Meep {device.toUpperCase()} run. Studio checks the same guide, source, solver and final time.
        Each profile samples 101 positions at z = 0 µm. The small difference plots share a vertical scale.</p>
      {choices?.length?<label>Second mesh
        <select value={other} onChange={e=>{reset();choose(e.target.value);}}>
          <option value="">Choose a completed run…</option>
          {choices.map(r=><option key={r.id} value={r.id}>{r.config.resolution} cells/µm · {r.id.slice(0,10)}</option>)}
        </select>
      </label>:!error&&<p>{choices?'Run the same study at another resolution on this target, then reopen this panel.':'Reading saved runs…'}</p>}
      {busy&&<p role="status">Checking the two snapshots…</p>}
      {error&&<p role="alert">{error} {other&&<button onClick={()=>{reset();retry(a=>a+1);}}>Retry comparison</button>}</p>}
      {data&&other&&!error&&!busy&&[data.coarse.id,data.fine.id].includes(other)&&<Profiles data={data}/>}
    </section>}
  </details>;
}
