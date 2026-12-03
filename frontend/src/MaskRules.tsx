import {useMemo,useState} from 'react';
import {request} from './api';
import type {GeometryDocument} from './geometryModel';
import type {GdsHierarchy,ProcessStack} from './gdsModel';
import './maskRules.css';
import {PublicEbeamRules} from './PublicEbeamRules';

type Rule={layer:number;datatype:number;min_width_um:number;min_space_um:number;min_thickness_um?:number;width_ignore_angle_deg?:number;space_ignore_angle_deg?:number};
type Deck={schema:'isophotonix-mask-rules';schema_version:1;layers:Rule[]};
type Row={active:boolean;width:string;space:string;thickness:string;widthAngle:string;spaceAngle:string};
type Position=[number,number];
type Marker={layer:number;datatype:number;rule:string;distance_dbu:number;first_um:[Position,Position];second_um:[Position,Position]};
type Layer={layer:number;datatype:number;name:string;z_min_um:number;z_max_um:number;thickness_um:number;merged_polygons:number;mask_area_um2:number;status:string;
  checks:Record<string,{minimum_um:number;violations:number}>};
type Report={status:string;engine:string;version:string;top_cell:string;precision_um:number;cell_count:number;reference_count:number;total_violations:number;
  gds_sha256:string;markers:Marker[];layers:Layer[];rules:Deck;scope:string;source:string};
const initial=():Row=>({active:false,width:'',space:'',thickness:'',widthAngle:'',spaceAngle:''});
const fmt=(v:number)=>String(Number(v.toPrecision(8)));
const tag=(l:{layer:number;datatype:number})=>l.layer+'/'+l.datatype;
function save(blob:Blob,filename:string){const a=document.createElement('a'),u=URL.createObjectURL(blob);a.href=u;a.download=filename;a.click();setTimeout(()=>URL.revokeObjectURL(u),1000);}
function json(value:unknown,name:string){save(new Blob([JSON.stringify(value,null,2)+'\n'],{type:'application/json'}),name);}

function MarkerView({marker,dbu}:{marker:Marker;dbu:number}) {
  const segments=[marker.first_um,marker.second_um];
  const points=segments.flat(),xs=points.map(p=>p[0]),ys=points.map(p=>p[1]);
  const minX=Math.min(...xs),maxX=Math.max(...xs),minY=Math.min(...ys),maxY=Math.max(...ys);
  const span=Math.max(maxX-minX,maxY-minY,dbu)*1.35;
  const x=(v:number)=>140+160*(v-(minX+maxX)/2)/span;
  const y=(v:number)=>93-160*(v-(minY+maxY)/2)/span;
  return <figure className="drc-marker"><svg viewBox="0 0 280 184" role="img" aria-label="Matched physical mask edges at the selected violation">
    {segments.map(([a,b],i)=><g key={i} className={'edge-'+i}><line x1={x(a[0])} y1={y(a[1])} x2={x(b[0])} y2={y(b[1])}/><circle cx={x(a[0])} cy={y(a[1])} r="2.6"/><circle cx={x(b[0])} cy={y(b[1])} r="2.6"/></g>)}</svg>
    <figcaption>{marker.rule==='space'?'Spacing':'Width'} · layer {tag(marker)} · edge distance {marker.distance_dbu} DBU ({fmt(marker.distance_dbu*dbu)} µm, rounded to the mask grid).
      {segments.map(([a,b],i)=><span key={i}>Edge {i+1}: ({a.map(fmt).join(', ')}) → ({b.map(fmt).join(', ')}) µm</span>)}</figcaption></figure>;
}

export function MaskRules({scene,stack,hierarchy}:{scene:GeometryDocument;stack:ProcessStack;hierarchy?:GdsHierarchy}) {
  const [rows,setRows]=useState(()=>stack.layers.map((_,i)=>({...initial(),active:i===0})));
  const [busy,setBusy]=useState(false),[error,setError]=useState(''),[index,setIndex]=useState(0);
  const deck=useMemo<Deck>(()=>({schema:'isophotonix-mask-rules',schema_version:1,layers:stack.layers.flatMap((l,i)=>{
    const r=rows[i];return !r?.active?[]:[{layer:l.layer,datatype:l.datatype,min_width_um:Number(r.width),min_space_um:Number(r.space),...(r.thickness.trim()?{min_thickness_um:Number(r.thickness)}:{}),...(r.widthAngle.trim()?{width_ignore_angle_deg:Number(r.widthAngle)}:{}),...(r.spaceAngle.trim()?{space_ignore_angle_deg:Number(r.spaceAngle)}:{})}];
  })}),[rows,stack]);
  const inputs=useMemo(()=>({geometry:scene,process:stack,rules:deck,...(hierarchy?{hierarchy}:{})}),[scene,stack,deck,hierarchy]);
  const [last,setLast]=useState<{inputs:typeof inputs;report:Report}>();
  const result=last?.inputs===inputs?last.report:undefined;
  const valid=deck.layers.length>0&&deck.layers.every(r=>r.min_width_um>0&&r.min_space_um>0&&(r.min_thickness_um===undefined||r.min_thickness_um>0)&&[r.width_ignore_angle_deg,r.space_ignore_angle_deg].every(v=>v===undefined||(Number.isFinite(v)&&v>0&&v<=180)));
  function edit(i:number,patch:Partial<Row>){setRows(v=>v.map((r,j)=>j===i?{...r,...patch}:r));setError('');}
  async function check(){
    if(busy||!valid)return;setBusy(true);setError('');setLast(undefined);
    try{const report=await request<Report>('/api/gds/drc',inputs);setLast({inputs,report});setIndex(0);}
    catch(e){setError((e as Error).message);}finally{setBusy(false);}
  }
  async function load(file?:File){
    if(!file)return;
    try{
      if(file.size>128*1024)throw Error('Rule files must be under 128 KiB.');
      const d=JSON.parse(await file.text()) as Deck;
      if(Object.keys(d).some(k=>!['schema','schema_version','layers'].includes(k))||d.schema!=='isophotonix-mask-rules'||d.schema_version!==1||!Array.isArray(d.layers)||!d.layers.length||d.layers.length>64)throw Error('Choose a version 1 IsoPhotonIX mask-rules JSON.');
      const allowed=new Set(stack.layers.map(tag)),newRows=new Map<string,Row>();
      for(const r of d.layers){
        if(!r||typeof r!=='object'||!Number.isInteger(r.layer)||!Number.isInteger(r.datatype)||!allowed.has(tag(r))||newRows.has(tag(r))||
           ![r.min_width_um,r.min_space_um,...(r.min_thickness_um===undefined?[]:[r.min_thickness_um])].every(v=>typeof v==='number'&&Number.isFinite(v)&&v>0&&v<=1000)||
           ![r.width_ignore_angle_deg,r.space_ignore_angle_deg].every(v=>v===undefined||(typeof v==='number'&&Number.isFinite(v)&&v>0&&v<=180))||
           Object.keys(r).some(k=>!['layer','datatype','min_width_um','min_space_um','min_thickness_um','width_ignore_angle_deg','space_ignore_angle_deg'].includes(k)))throw Error('Check the imported layer numbers, datatype and positive metric thresholds.');
        newRows.set(tag(r),{active:true,width:String(r.min_width_um),space:String(r.min_space_um),thickness:r.min_thickness_um===undefined?'':String(r.min_thickness_um),widthAngle:String(r.width_ignore_angle_deg??''),spaceAngle:String(r.space_ignore_angle_deg??'')});
      }
      setRows(stack.layers.map(r=>newRows.get(tag(r))??initial()));setError('');
    }catch(e){setError((e as Error).message);}
  }
  async function bundle(){
    if(!result||busy)return;setBusy(true);setError('');
    try{
      const r=await fetch('/api/gds/drc-bundle',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(inputs)});
      if(!r.ok){const v=await r.json();throw Error(typeof v.detail==='string'?v.detail:'Could not export the mask check.');}
      save(await r.blob(),'mask-drc-replay.zip');
    }catch(e){setError((e as Error).message);}finally{setBusy(false);}
  }
  return <details className="mask-rules"><summary>Design-rule checks</summary>
    <p>Set minimum dimensions for your process. Checks use the exported mask grid and the thickness in your layer map.</p>
    <fieldset disabled={busy}><legend>Rules by layer</legend>
      {stack.layers.map((l,i)=>{const r=rows[i];return <div className="drc-rule" key={tag(l)}>
        <label><input type="checkbox" checked={r.active} aria-label={'Check layer '+tag(l)} onChange={e=>edit(i,{active:e.target.checked})}/> {tag(l)} · {l.name}</label>
        {r.active&&<div className="drc-limits">{([['width','Minimum width'],['space','Minimum spacing'],['thickness','Minimum thickness (optional)']] as const).map(([k,name])=><label key={k}>{name} (µm)
          <input aria-label={name+' '+tag(l)} type="number" min={0} step="any" value={r[k]} onChange={e=>edit(i,{[k]:e.target.value})}/></label>)}
          {([['widthAngle','Width angle limit'],['spaceAngle','Spacing angle limit']] as const).map(([k,name])=><label key={k}>{name} (°)
            <input aria-label={name+' '+tag(l)} type="number" min={0} max={180} step="any" placeholder="90" value={r[k]} onChange={e=>edit(i,{[k]:e.target.value})}/></label>)}</div>}
      </div>;})}
      <label>Load rule deck<input aria-label="Load DRC rule deck" type="file" accept=".json,application/json" onChange={e=>{void load(e.target.files?.[0]);e.target.value='';}}/></label>
      <div className="mask-tools"><button type="button" disabled={!valid} onClick={()=>void check()}>Check physical mask</button>
        <button type="button" disabled={!valid} onClick={()=>json(deck,'mask-rules.json')}>Save rule deck</button></div>
    </fieldset>
    {busy&&<p role="status">Checking physical mask edges…</p>}{error&&<p role="alert" className="mask-error">{error}</p>}
    {result&&<section aria-label="Physical mask rule report" className="drc-report">
      <h4>{result.status==='pass'?'Selected rules passed':result.status==='fail'?'Mask violations found':'Some selected layers are empty'}</h4>
      <p>{result.total_violations} violation{result.total_violations===1?'':'s'} · {result.engine} {result.version} · {fmt(result.precision_um)} µm database unit · {result.cell_count} cells · {result.reference_count} references</p>
      <div className="mask-table"><table><caption>Per-layer results</caption><thead><tr><th>Layer</th><th>Thickness (µm)</th><th>Filled area (µm²)</th><th>Width errors</th><th>Spacing errors</th><th>Thickness errors</th><th>Result</th></tr></thead>
        <tbody>{result.layers.map(l=><tr key={tag(l)} data-drc-layer={tag(l)}><th>{tag(l)}</th><td>{fmt(l.thickness_um)}</td><td>{fmt(l.mask_area_um2)}</td><td>{l.checks.width.violations}</td><td>{l.checks.space.violations}</td><td>{l.checks.thickness?.violations??'—'}</td><td>{l.status}</td></tr>)}</tbody></table></div>
      {result.markers.length>0&&<><label>Mask edge marker<select aria-label="Mask edge marker" value={index} onChange={e=>setIndex(Number(e.target.value))}>{result.markers.map((m,i)=><option key={i} value={i}>{i+1} · {tag(m)} · {m.rule==='space'?'spacing':'width'}</option>)}</select></label>
        <MarkerView marker={result.markers[index]} dbu={result.precision_um}/></>}
      <p>{result.markers.length} of {result.layers.reduce((sum,l)=>sum+l.checks.width.violations+l.checks.space.violations,0)} edge-pair markers shown. Thickness violations are counted per layer.</p>
      <p>{result.scope}</p>
      <div className="mask-tools"><button type="button" onClick={()=>json(result,'mask-drc-report.json')}>Export DRC report</button>
        <button type="button" disabled={busy} onClick={()=>void bundle()}>Export DRC Python + notebook</button></div>
    </section>}
    <PublicEbeamRules/>
  </details>;
}
