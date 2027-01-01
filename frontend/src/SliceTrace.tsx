import { useEffect, useId, useState, type KeyboardEvent, type PointerEvent, type ReactNode } from 'react';
import type { Slice } from './Study3DPanel';
import {order,halfTone,rulerProfile,rulerCsv,type Indices} from './volumeSections';
import './sliceTrace.css';

type Cursor = { x: number; y: number };
const fmt = (value: number) => value === 0 ? '0' : value.toPrecision(5);
const stay = (value: number, length: number) => Math.min(length - 1, Math.max(0, value));

export function FieldKey({component,peak,strength}:{component:string;peak:number;strength:number}) {
  const half=halfTone(peak,strength);
  const labels=peak ? [-peak,-half,0,half,peak] : [0];
  return <div className="field-key">
    <span>{component} · a.u. · {strength ? 'Asinh '+strength+'×' : 'Linear'}</span>
    <div>
      <div className="colorbar field" data-flat={!peak}/>
      <div className="field-key-labels">
        {labels.map((n,i)=><span key={i} title={String(n)}
          style={{left:(peak ? i*25 : 50)+'%'}}>{n===0?'0':Number(n.toPrecision(3)).toString()}</span>)}
      </div>
    </div>
  </div>;
}

/** Keep the raw pixel buffer intact. The two cursors and ruler live in a separate layer. */
export function SliceTrace({slice, run, material, children, scale, start, onPoint}: {
  onPoint:(value:Indices|null)=>void;
  start?: Cursor;
  slice: Slice; run: string; material: boolean; children: ReactNode; scale: ReactNode;
}) {
  const { u_axis: u, v_axis: v, u_um: xs, v_um: ys, field, epsilon, component } = slice;
  const nx = xs.length, ny = ys.length;
  const [cursor, setCursor] = useState<Cursor>(start ?? {x: Math.floor(nx / 2), y: Math.floor(ny / 2)});
  const [pinned, setPinned] = useState(!!start);
  const [origin, setOrigin] = useState<Cursor | null>(null);
  const [direction, setDirection] = useState<'u'|'v'|'ruler'>('u');
  const instructions = useId();
  const {x, y} = cursor;
  useEffect(()=>{
    if (!pinned) return onPoint(null);
    const [a,b,n]=order[slice.plane];
    const point={x:0,y:0,z:0};
    point[a]=x; point[b]=y; point[n]=slice.index;
    onPoint(point);
  },[onPoint,slice.index,slice.plane,pinned,x,y]);
  const value = material ? epsilon : field;
  const unit = material ? 'εr' : component + ' (a.u.)';
  const path = origin ? rulerProfile(slice, origin, cursor) : [];
  const along = direction==='ruler' && path.length>0;
  const waiting = direction==='ruler' && !along;
  const vertical = direction==='v';
  const axis = along ? 'distance' : vertical ? v : u;
  const coordinates = along ? path.map(p=>p.distance) : vertical ? ys : xs;
  const samples = along ? path.map(p=>material?p.epsilon:p.field)
    : coordinates.map((_, i) => vertical ? value[i][x] : value[y][i]);
  const lo = Math.min(...samples), hi = Math.max(...samples);
  const lower = material ? lo : Math.min(lo, 0), upper = material ? hi : Math.max(hi, 0);
  const offset = (i: number) => 1000 * (coordinates[i]-coordinates[0]) /
    (coordinates[coordinates.length-1]-coordinates[0] || 1);
  const height = (a: number) => upper === lower ? 50 : 95 - 90 * (a-lower)/(upper-lower);
  const marker = along ? coordinates.length-1 : vertical ? y : x;
  const screen = (c: Cursor) => ({left: (c.x+.5)/nx*100+'%', top: (ny-c.y-.5)/ny*100+'%'});
  const locate = (event: PointerEvent<HTMLDivElement>) => {
    const rect = event.currentTarget.getBoundingClientRect();
    setCursor({ x: stay(Math.floor((event.clientX-rect.left)/rect.width*nx),nx),
      y: stay(ny-1-Math.floor((event.clientY-rect.top)/rect.height*ny),ny) });
  };
  function move(event: KeyboardEvent<HTMLDivElement>) {
    const jump = event.shiftKey ? 10 : 1;
    let dx = 0, dy = 0;
    switch (event.key) {
      case 'ArrowLeft': dx=-jump; break;
      case 'ArrowRight': dx=jump; break;
      case 'ArrowDown': dy=-jump; break;
      case 'ArrowUp': dy=jump; break;
      case ' ': case 'Enter': event.preventDefault(); setPinned(!pinned); return;
      case 'Escape': setPinned(false); return;
      default: return;
    }
    event.preventDefault();
    setCursor({x: stay(x+dx,nx),y: stay(y+dy,ny)});
    setPinned(true);
  }
  function download() {
    const lines = [['x_um','y_um','z_um',component+'_au','epsilon_r'].join(',')];
    if (!along) coordinates.forEach((_,i) => {
      const col = vertical ? x : i, row = vertical ? i : y;
      const point = {[u]:xs[col], [v]:ys[row], [slice.normal_axis]:slice.coordinate_um};
      lines.push([point.x, point.y, point.z, field[row][col], epsilon[row][col]]
        .map(n => Object.is(n,-0) ? '-0' : String(n)).join(','));
    });
    const csv = along ? rulerCsv(slice,path) : lines.join('\r\n')+'\r\n';
    const url = URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));
    const a = document.createElement('a');
    a.href = url;
    const suffix = along && origin ? ['ruler',origin.x,origin.y,x,y,'bilinear'] : [axis,vertical?x:y];
    a.download = [run,component,slice.plane,slice.index,...suffix].join('-')+'.csv';
    a.click();
    setTimeout(()=>URL.revokeObjectURL(url),1000);
  }
  return <section className="sample-inspector" aria-label="Field inspector">
    <div className="sample-toolbar">
      <strong>Probe</strong>
      <button type="button" aria-pressed={pinned} onClick={()=>setPinned(!pinned)}>{pinned?'Resume tracking':'Pin probe'}</button>
      <button type="button" aria-pressed={!!origin} onClick={()=>{setOrigin(origin?null:cursor);setPinned(false);if(direction==='ruler')setDirection('u');}}>{origin?'Clear ruler':'Set ruler start'}</button>
      <span>{nx} × {ny} samples</span>
    </div>
    <div className="slice3d-display" style={{ maxWidth: 370*nx/ny+68, margin:'0 auto', width:'100%' }}>
      <div className="sample-plot">
        <div className="slice3d-axis-v">{v} (µm)</div>
        <div className="slice3d-y-ticks"><span>{ys[ny-1].toFixed(2)}</span><span>{ys[0].toFixed(2)}</span></div>
        <div className="slice3d-image-wrap" tabIndex={0} role="group" aria-label="Move field probe" aria-describedby={instructions}
             onPointerMove={event=>{if (!pinned && event.pointerType!=='touch') locate(event);}}
             onPointerDown={event=>{if (event.button===0) {locate(event); setPinned(true);}}}
             onKeyDown={move}>
          {children}
          <div className="sample-hair" style={screen(cursor)} aria-hidden="true"/>
          {origin && <svg className="sample-ruler" aria-hidden="true" viewBox={`0 0 ${nx} ${ny}`} preserveAspectRatio="none">
            <polyline points={path.map(p=>(p.x+.5)+','+(ny-p.y-.5)).join(' ')}/>
          </svg>}
          {origin && <div className="sample-origin" style={screen(origin)} aria-hidden="true"/>}
        </div>
      </div>
      <div className="slice3d-x-ticks"><span>{xs[0].toFixed(2)}</span><span>{xs[nx-1].toFixed(2)}</span></div>
      <div className="slice3d-axis-u">{u} (µm)</div>
      {scale}
    </div>
    <div className="sample-readings" aria-live={pinned?'polite':'off'} aria-atomic="true">
      <span>{u} <b>{xs[x].toFixed(5)}</b> µm</span><span>{v} <b>{ys[y].toFixed(5)}</b> µm</span>
      <span>{component} <b>{fmt(field[y][x])}</b> a.u.</span><span>εr <b>{fmt(epsilon[y][x])}</b></span>
      {origin && <><span>Distance <b>{Math.hypot(xs[x]-xs[origin.x],ys[y]-ys[origin.y]).toFixed(5)}</b> µm</span>
        <span>Δ{component} <b>{fmt(field[y][x]-field[origin.y][origin.x])}</b> a.u.</span></>}
    </div>
    <p id={instructions}>Click to pin. Arrow keys move one cell, Shift moves ten. Esc resumes tracking.</p>
    <div className="sample-toolbar">
      <strong>Line profile</strong>
      <div role="group" aria-label="Profile direction">
        {[u,v].map((a,i)=><button type="button" key={a} aria-pressed={!waiting && axis===a} onClick={()=>setDirection(i?'v':'u')}>Along {a.toUpperCase()}</button>)}
        <button type="button" aria-pressed={direction==='ruler'} disabled={!path.length} onClick={()=>setDirection('ruler')}>Along ruler</button>
      </div>
      <button type="button" className="sample-save" disabled={waiting} onClick={download}>Export profile CSV</button>
    </div>
    {waiting ? <p>Move the probe away from the ruler start to plot the profile.</p> : <>
    {along && <p>Field and εr use bilinear interpolation between stored samples. Intermediate εr values can blend different materials.</p>}
    <div className="sample-caption"><span>{unit} · {along ? `${path.length} points along ruler` :
      `${vertical?u:v} = ${(vertical?xs[x]:ys[y]).toFixed(5)} µm`}</span>
      <span>Min {fmt(lo)} · Max {fmt(hi)}</span></div>
    <div className="sample-chart">
      <div><span>{fmt(upper)}</span><span>{upper!==lower && fmt(lower)}</span></div>
      <svg viewBox="0 0 1000 100" preserveAspectRatio="none" role="img" aria-label={unit+' profile along '+(along?'ruler':axis)}>
        {lower < 0 && upper > 0 && <line x1="0" x2="1000" y1={height(0)} y2={height(0)}/>}
        <polyline points={samples.map((a,i)=>offset(i)+','+height(a)).join(' ')}/>
        <line x1={offset(marker)} x2={offset(marker)} y1="0" y2="100" className="sample-marker"/>
      </svg>
      <div><span>{coordinates[0].toFixed(3)}</span><span>{axis} (µm)</span><span>{coordinates[coordinates.length-1].toFixed(3)}</span></div>
    </div>
    </>}
  </section>;
}
