import {useEffect,useLayoutEffect,useRef,useState,type KeyboardEvent} from 'react';
import {request} from './api';
import type {Slice,Volume} from './Study3DPanel';
import {axes,centreSample,coordinates,cutsCsv,entryValue,inspectCuts,nearestSample,order,paintCut,planes,rangeOf,validateSlice,
  separation,type Probe,type Cuts,type Indices} from './volumeSections';
import {FieldKey} from './SliceTrace';
import './linkedSections.css';

type Plane=Slice['plane'];
type Result={key:string;cuts:Cuts;sample:number[]};
const fmt=(x:number)=>Number(x.toPrecision(6)).toString();

function SectionMap({plane,volume,p,move,open,slice,material,min,max,strength,anchor}:{
  plane:Plane;volume:Volume;p:Indices;move:(delta:Partial<Indices>)=>void;open:()=>void;
  anchor?:Indices;slice?:Slice;material:boolean;min:number;max:number;strength:number;
}){
  const [u,v,n]=order[plane];
  const canvas=useRef<HTMLCanvasElement>(null);
  const nu=coordinates(volume,u).length, nv=coordinates(volume,v).length;
  const title=plane.toUpperCase();
  useLayoutEffect(()=>{
    if(canvas.current && slice) paintCut(canvas.current,material?slice.epsilon:slice.field,material,min,max,strength);
  },[slice,material,min,max,strength]);
  function navigate(event:KeyboardEvent){
    const jump=event.shiftKey?10:1;
    const key=event.key;
    if(!['ArrowLeft','ArrowDown','ArrowRight','ArrowUp'].includes(key))return;
    const a=key==='ArrowLeft'||key==='ArrowRight'?u:v;
    const offset=key==='ArrowLeft'||key==='ArrowDown'?-jump:jump;
    event.preventDefault();
    move({[a]:Math.min(coordinates(volume,a).length-1,Math.max(0,p[a]+offset))});
  }
  return <div className={'linked-section cut-'+plane}>
    <header><strong>{title}</strong><span>{n} = {fmt(coordinates(volume,n)[p[n]])} µm</span>
      <button type="button" aria-label={'Inspect '+title+' profile'} disabled={!slice} onClick={open}>Profile ↗</button>
    </header>
    <div className="linked-plot">
      <div role="group" tabIndex={0} aria-label={title+' section probe'} onKeyDown={navigate}
        style={{aspectRatio:nu+'/'+nv,width:'100%',maxWidth:Math.min(1100,260*nu/nv)+'px'}}
        onClick={e=>{
          if(!slice)return;
          const r=e.currentTarget.getBoundingClientRect();
          const index=(f:number,len:number)=>Math.min(len-1,Math.max(0,Math.floor(f*len)));
          move({[u]:index((e.clientX-r.left)/r.width,nu),[v]:nv-1-index((e.clientY-r.top)/r.height,nv)});
        }}>
        {slice && <>
          <canvas ref={canvas} aria-label={title+' saved samples'} data-index={p[n]}/>
          {anchor && anchor[n]===p[n] && <b className="cut-anchor" aria-hidden="true"
            style={{left:(anchor[u]+.5)/nu*100+'%',top:(nv-anchor[v]-.5)/nv*100+'%'}}/>}
          <i aria-hidden="true" style={{left:(p[u]+.5)/nu*100+'%',top:(nv-p[v]-.5)/nv*100+'%'}}/>
        </>}
      </div>
    </div>
    <footer><span>↑ {v} · {nv} samples</span><span>{u} → {nu} samples</span></footer>
  </div>;
}

/** Orthographic projection of the stored coordinate spans, without surface or field interpolation. */
function PlaneLocator({volume,p,anchor}:{volume:Volume;p:Indices;anchor?:Indices}){
  const [dx,dy,dz]=axes.map(a=>{
    const grid=coordinates(volume,a);
    return grid.at(-1)!-grid[0];
  });
  const [x,y,z]=axes.map(a=>coordinates(volume,a)[p[a]]-coordinates(volume,a)[0]);
  const c=Math.sqrt(3)/2;
  const scale=Math.min(262/(c*(dx+dy)),152/(.5*(dx+dy)+dz));
  const project=(a:number,b:number,h:number)=>[
    160+c*scale*(a+b-(dx+dy)/2),
    104+scale*(.5*(a-dx/2-b+dy/2)-h+dz/2),
  ];
  const corners=[0,1,2,3,4,5,6,7].map(i=>project(i&1?dx:0,i&2?dy:0,i&4?dz:0));
  const faces=[
    [project(0,0,z),project(dx,0,z),project(dx,dy,z),project(0,dy,z)],
    [project(0,y,0),project(dx,y,0),project(dx,y,dz),project(0,y,dz)],
    [project(x,0,0),project(x,dy,0),project(x,dy,dz),project(x,0,dz)],
  ];
  const lines=[[project(0,y,z),project(dx,y,z)],[project(x,0,z),project(x,dy,z)],[project(x,y,0),project(x,y,dz)]];
  const [cx,cy]=project(x,y,z);
  const mark=anchor && project(...axes.map(a=>coordinates(volume,a)[anchor[a]]-coordinates(volume,a)[0]) as [number,number,number]);
  const colours=['#78dbcf','#ffb173','#88b9ff'];
  return <div className="linked-section cut-locator">
    <header><strong>Probe location</strong><span>Sample extents</span></header>
    <svg viewBox="0 0 320 208" role="img" aria-label="Orthographic view of the three section planes">
      {corners.map(([a,b],i)=>[1,2,4].map(bit=>!(i&bit)&&
        <line key={i+'-'+bit} x1={a} y1={b} x2={corners[i+bit][0]} y2={corners[i+bit][1]} stroke="#597084"/>))}
      {faces.map((face,i)=><polygon key={i} points={face.join(' ')} stroke={colours[i]} fill={colours[i]} fillOpacity=".18"/>)}
      {lines.map(([[a,b],[h,k]],i)=><line key={i} x1={a} y1={b} x2={h} y2={k} stroke="#e5faff" strokeDasharray="3 3"/>)}
      {mark && <>
        <line x1={cx} y1={cy} x2={mark[0]} y2={mark[1]} stroke="#ffb064" strokeWidth="2"/>
        <circle cx={mark[0]} cy={mark[1]} r="6" fill="#121e2b" stroke="#ffb064" strokeWidth="2"/>
      </>}
      <circle cx={cx} cy={cy} r="4" stroke="#081b2a" strokeWidth="2" fill="white"/>
      {axes.map((a,i)=>{
        const [h,k]=corners[[1,6,4][i]];
        return <text key={a} x={h+(i===2?-7:10)} y={k+(i===0?14:-8)} fill="#ddecf8" fontSize="12">{a}</text>;
      })}
    </svg>
    <footer>{planes.map((plane,i)=><span key={plane} style={{color:colours[i]}}>■ {plane.toUpperCase()}</span>)}</footer>
  </div>;
}

function CoordinateForm({volume,move,p}:{volume:Volume;move:(q:Indices)=>void;p:Indices}){
  const [message,setMessage]=useState('');
  return <form className="linked-point" aria-label="Go to stored sample" onSubmit={e=>{
    e.preventDefault();
    const data=new FormData(e.currentTarget);
    const next={...p};
    for(const a of axes){
      const grid=coordinates(volume,a);
      const i=nearestSample(grid,String(data.get(a)));
      if(i===null){
        setMessage(`Choose ${a} within the saved range ${grid[0]} to ${grid.at(-1)} µm.`);
        return;
      }
      next[a]=i;
    }
    setMessage('');
    move(next);
    for(const a of axes)(e.currentTarget.elements.namedItem(a) as HTMLInputElement).value=entryValue(coordinates(volume,a),next[a]);
  }}>
    {axes.map(a=><label key={a}>{a.toUpperCase()} (µm)
      <input type="text" aria-label={'Probe '+a+' (µm)'} autoComplete="off" name={a}
        title={String(coordinates(volume,a)[p[a]])}
        defaultValue={entryValue(coordinates(volume,a),p[a])} onChange={()=>setMessage('')}/>
    </label>)}
    <button type="submit">Go to sample</button>
    {message && <p role="alert">{message}</p>}
  </form>;
}

export function LinkedSections({run,volume,component,material,strength,initial,open,onPoint}:{
  onPoint:(p:Indices)=>void;
  run:string;volume:Volume;component:Slice['component'];material:boolean;strength:number;initial:Indices;
  open:(plane:Plane,p:Indices)=>void;
}){
  const [p,setPoint]=useState(initial);
  const [pin,setPin]=useState<Probe|null>(null);
  const a=pin?.run===run && pin.component===component?pin:null;
  useEffect(()=>setPin(null),[component,run]);
  const [formEpoch,resetForm]=useState(0);
  useEffect(()=>onPoint(p),[onPoint,p]);
  const [result,setResult]=useState<Result|null>(null);
  const [retry,setRetry]=useState(0);
  const [error,setError]=useState<{key:string;text:string}|null>(null);
  const cached=useRef<Result|null>(null);
  const position=[p.x,p.y,p.z].join('-');
  const key=[run,component,position,retry].join('/');
  function move(changes:Partial<Indices>){
    setPoint(prev=>axes.every(a=>changes[a]===undefined||changes[a]===prev[a]) ? prev : {...prev,...changes});
  }
  useEffect(()=>{
    const ctrl=new AbortController();
    async function read(){
      const cuts={} as Cuts;
      for(const plane of planes){
        const i=p[order[plane][2]];
        const previous=cached.current?.cuts[plane];
        const same=previous && previous.component===component && previous.index===i;
        const slice=same ? previous : await request<Slice>(
          `/api/jobs/${run}/slice?plane=${plane}&index=${i}&component=${component}`,undefined,ctrl.signal);
        if(ctrl.signal.aborted)return;
        cuts[plane]=validateSlice(volume,slice,plane,i,component);
      }
      const value={key,cuts,sample:inspectCuts(volume,cuts,p,component)};
      cached.current=value;
      setError(null);
      setResult(value);
    }
    const timer=setTimeout(()=>void read().catch(reason=>{
      if(!ctrl.signal.aborted){cached.current=null;setError({key,text:reason.message});}
    }),65);
    return ()=>{clearTimeout(timer);ctrl.abort();};
  },[key,p,volume,run,component]);
  const problem=error?.key===key?error.text:'';
  const current=!problem && result?.key===key?result:null;
  const peak=volume.field_peaks_by_component?.[component]??volume.field_peak_abs;
  const {min,max}=material && current ? rangeOf(planes.map(a=>current.cuts[a].epsilon)) : {min:-peak,max:peak};
  const b=current && {p,sample:current.sample,component,run};
  const pair=a && b && separation(volume,a,b);
  function download(body:string,format:string,suffix:string){
    const link=document.createElement('a');
    link.href=URL.createObjectURL(new Blob([body],{type:format+';charset=utf-8'}));
    link.download=[run,component,suffix].join('-');
    link.click();
    setTimeout(()=>URL.revokeObjectURL(link.href),1000);
  }
  return <section className="linked-sections" aria-label="Linked orthogonal sections">
    <div className="linked-heading"><strong>Shared probe</strong>
      <button type="button" onClick={()=>{
        resetForm(n=>n+1);
        move({x:centreSample(volume.x_um),y:centreSample(volume.y_um),z:centreSample(volume.z_um)});
      }}>Centre</button>
      <button type="button" onClick={()=>setPin(a?null:b)} disabled={!a&&!b}>{a?'Clear A':'Pin reference A'}</button>
      <button type="button" onClick={()=>current&&download(cutsCsv(volume,current.cuts,p),'text/csv','xyz-'+position+'.csv')}
        disabled={!current}>Export three profiles CSV</button>
    </div>
    <CoordinateForm key={position+'/'+formEpoch} volume={volume} p={p} move={move}/>
    <p>Coordinates snap to the nearest stored sample. Click a section or use the arrow keys. Hold Shift for ten cells.</p>
    <div className="linked-measure" role="status">
      {current ? <>
        {axes.map(a=><span key={a}>{a} <b>{fmt(coordinates(volume,a)[p[a]])}</b> µm</span>)}
        <span>{component} <b>{fmt(current.sample[0])}</b> a.u.</span>
        <span>εr <b>{fmt(current.sample[1])}</b></span>
      </>:problem ? <><span>{problem}</span><button type="button" onClick={()=>setRetry(n=>n+1)}>Retry sections</button></>
        : 'Reading three sections…'}
    </div>
    {a && <section className="probe-pair" aria-label="Two-point measurement">
      <div>
        <strong>{pair?'A to B · '+fmt(pair.distance_um)+' µm':'Reading point B…'}</strong>
        <button type="button" disabled={!pair} onClick={()=>{
          if(pair){setPin(b);move(a.p);resetForm(n=>n+1);}
        }}>Swap A and B</button>
        <button type="button" disabled={!pair} onClick={()=>pair&&download(JSON.stringify(pair,null,2)+'\n','application/json',
          'probes-'+axes.map(k=>a.p[k]).join('-')+'-to-'+position+'.json')}>Export points JSON</button>
      </div>
      {pair && <table>
        <thead><tr><th>Sample</th><th>A</th><th>B</th><th>B − A</th></tr></thead>
        <tbody>{['x (µm)','y (µm)','z (µm)',component+' (a.u.)','εr'].map((name,i)=>
          <tr key={name}><th scope="row">{name}</th>
            {[pair.A,pair.B,pair.B_minus_A].map((row,j)=>{
              const value=[...row.xyz_um,row.field_au,row.epsilon_r][i];
              return <td key={j} title={String(value)}>{fmt(value)}</td>;
            })}</tr>)}</tbody>
      </table>}
      <small>Move the white crosshair B. The orange ring marks A on sections through it. Changing components clears A.</small>
    </section>}
    <div className="linked-views" aria-busy={!current&&!problem}>
      {planes.map(plane=><SectionMap key={plane} anchor={a?.p} {...{plane,volume,p,move,material,min,max,strength}}
        open={()=>open(plane,p)} slice={current?.cuts[plane]}/>)}
      <PlaneLocator volume={volume} p={p} anchor={a?.p}/>
    </div>
    {current && (material ? <div className="linked-scale">
      <span>εr · these sections</span>
      <span>{fmt(min)}</span><i className="is-material" data-flat={min===max}/><span>{fmt(max)}</span>
    </div> : <FieldKey component={component} peak={peak} strength={strength}/>)}
  </section>;
}
