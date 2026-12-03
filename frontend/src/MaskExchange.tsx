import {useRef, useState} from 'react';
import {request} from './api';
import {MaskRules} from './MaskRules';
import {geometryBounds, validateGeometryDocument, type GeometryDocument} from './geometryModel';
import {geometryFootprint} from './PlanSketch';
import type {GdsHierarchy, MaskContext, MaskReport, ProcessLayer, ProcessStack} from './gdsModel';
import './maskExchange.css';

const fileLimit = 4*1024*1024;
const numeric = (n:number) => Number.isFinite(n) ? n : '';
type Output = {report:MaskReport;sidecar:unknown} & ({gds_base64:string}|{oasis_base64:string});
type Input = {report:MaskReport;geometry:GeometryDocument;process:ProcessStack;hierarchy:GdsHierarchy};
type Props = {scene:GeometryDocument;context:MaskContext;
  apply:(context:MaskContext, imported?:GeometryDocument)=>Promise<void>};

function save(blob:Blob, filename:string) {
  const url=URL.createObjectURL(blob);
  const link=document.createElement('a');link.href=url;link.download=filename;link.click();
  setTimeout(()=>URL.revokeObjectURL(url),1500);
}
function jsonDownload(value:unknown, filename:string) {
  save(new Blob([JSON.stringify(value,null,2)+'\n'],{type:'application/json'}),filename);
}
async function readMask(file:File) {
  if (file.size>fileLimit) throw Error('Choose a GDSII or OASIS file no larger than 4 MiB.');
  const bytes=new Uint8Array(await file.arrayBuffer());
  const chunks=[];
  for(let i=0;i<bytes.length;i+=32768) chunks.push(String.fromCharCode(...bytes.subarray(i,i+32768)));
  return btoa(chunks.join(''));
}
async function readJson(file:File) {
  if(file.size>fileLimit) throw Error('The JSON file exceeds 4 MiB.');
  return JSON.parse(await file.text());
}
function Report({report}:{report:MaskReport}) {
  return <div className="mask-report">
    <p>Top cell <strong>{report.top_cell}</strong> · {report.cell_count} cells · {report.reference_count} references · database step {Number((report.precision_um*1000).toPrecision(7))} nm</p>
    <table><caption>Measured masks</caption><thead><tr><th>Layer/datatype</th><th>Polygons</th><th>Union area (µm²)</th></tr></thead>
      <tbody>{Object.entries(report.layer_areas_um2).map(([tag,area])=><tr key={tag}><th>{tag}</th><td>{report.layer_polygon_counts[tag]}</td><td>{Number(area.toPrecision(8))}</td></tr>)}</tbody></table>
  </div>;
}
function MaskPreview({scene}:{scene:GeometryDocument}) {
  const boxes=scene.objects.map(geometryBounds);
  const x=Math.min(...boxes.map(b=>b.min.x)), y=Math.min(...boxes.map(b=>b.min.y));
  const w=Math.max(...boxes.map(b=>b.max.x))-x, h=Math.max(...boxes.map(b=>b.max.y))-y;
  const pad=Math.max(w,h)*.05;
  return boxes.length ? <svg className="mask-footprints" role="img" aria-label="Projected XY contours of the imported geometry"
    viewBox={[x-pad,-y-h-pad,w+2*pad,h+2*pad].join(' ')}>
    <g transform="scale(1 -1)">{scene.objects.map(obj=><g key={obj.id}
      transform={'translate('+obj.position.x+' '+obj.position.y+') rotate('+obj.rotation_deg+')'}>
      <title>{obj.name}</title>{geometryFootprint(obj)}</g>)}</g></svg> : null;
}

export function MaskExchange({scene,context,apply}:Props) {
  const [draft,setDraft]=useState<ProcessStack>();
  const [format,setFormat]=useState<'gds'|'oasis'>('gds');
  const [stackFile,setStackFile]=useState<File>(),[mask,setMask]=useState<File>(),[sidecar,setSidecar]=useState<File>();
  const [top,setTop]=useState(''),[busy,setBusy]=useState(false),[error,setError]=useState('');
  const [prepared,setPrepared]=useState<{scene:GeometryDocument;stack:ProcessStack;output?:Output;input?:Input}>();
  const latest=useRef({scene,context});latest.current={scene,context};
  const active=context.process, stack=draft??active;
  const current=!draft && prepared?.scene===scene && prepared.stack===active ? prepared : undefined;
  const materials=[...new Map([...(stack?.layers.map(l=>l.material)??[]),...(scene.materials??[])].map(m=>[m.id,m])).values()];
  const base=scene.name.replace(/[^a-zA-Z0-9_-]+/g,'-').slice(0,65)||'layout';
  const control=(label:string,fn:()=>Promise<void>,disabled=false)=><button type="button" className="button secondary compact"
    disabled={busy||disabled} onClick={()=>void task(fn)}>{label}</button>;
  async function task(fn:()=>Promise<void>) {
    if(busy)return;
    setBusy(true);setError('');
    try {await fn();} catch(e){setError((e as Error).message);} finally {setBusy(false);}
  }
  function assertCurrent() {
    if(latest.current.scene!==scene || latest.current.context.process!==active) throw Error('The design or layer map changed. Review it again.');
  }
  function editRow(index:number,patch:Partial<ProcessLayer>) {
    if(stack)setDraft({...stack,layers:stack.layers.map((l,i)=>i===index?{...l,...patch}:l)});
  }
  function addLayer() {
    if(!stack||stack.layers.length>=64)return;
    const previous=stack.layers.at(-1)!;
    let number=0;while(stack.layers.some(l=>l.layer===number && l.datatype===0))number++;
    const bottom=Math.max(...stack.layers.map(l=>l.z_max_um));
    const row={...previous,name:'Layer '+number,layer:number,datatype:0,z_min_um:bottom,z_max_um:bottom+(previous.z_max_um-previous.z_min_um)};
    setDraft({...stack,layers:[...stack.layers,row]});
  }
  async function useMap() {
    const valid=await request<ProcessStack>('/api/gds/validate',{process:stack});
    assertCurrent();await apply({process:valid});setDraft(undefined);setPrepared(undefined);
  }
  async function prepareExport() {
    if(!active)return;
    setPrepared(undefined);
    const output=await request<Output>(format==='oasis'?'/api/gds/export-oasis':'/api/gds/export',{geometry:scene,process:active,hierarchy:context.gds_hierarchy});
    assertCurrent();setPrepared({scene,stack:active,output});
  }
  async function prepareImport() {
    if(!active||!mask)return;
    setPrepared(undefined);
    const oasis=/\.(oas|oasis)$/i.test(mask.name) || await mask.slice(0,11).text()==='%SEMI-OASIS';
    const input=await request<Input>(oasis?'/api/gds/import-oasis':'/api/gds/import',{[oasis?'oasis_base64':'gds_base64']:await readMask(mask),process:active,
      sidecar:sidecar?await readJson(sidecar):undefined,top_cell:top.trim()||undefined});
    assertCurrent();setPrepared({scene,stack:active,input:{...input,geometry:validateGeometryDocument(input.geometry)}});
  }
  function setFile(e:React.ChangeEvent<HTMLInputElement>,setter:(f?:File)=>void) {
    setter(e.target.files?.[0]);setPrepared(undefined);setError('');
  }
  return <details className="mask-exchange"><summary>Process layers &amp; GDS</summary>
    <fieldset disabled={busy}><legend>Process layer map</legend>
      <div className="mask-tools">{control('Suggest layers from geometry',async()=>{
        const suggestion=await request<ProcessStack>('/api/gds/stack',{geometry:scene});assertCurrent();setDraft(suggestion);setPrepared(undefined);
      },!scene.objects.length)}
      <label>Layer map JSON<input type="file" accept=".json" onChange={e=>setFile(e,setStackFile)}/></label>
      {control('Load layer map',async()=>{
        if(stackFile){const valid=await request<ProcessStack>('/api/gds/validate',{process:await readJson(stackFile)});assertCurrent();setDraft(valid);setPrepared(undefined);}
      },!stackFile)}</div>
      {stack && <><div className="mask-table" role="region" aria-label="Editable process layers" tabIndex={0}>
        <table><thead><tr>{['Name','Layer','Datatype','Bottom (µm)','Top (µm)','Material','Edit'].map(h=><th key={h}>{h}</th>)}</tr></thead>
        <tbody>{stack.layers.map((layer,i)=><tr key={i}><td><input aria-label={'Layer name '+(i+1)} maxLength={80} value={layer.name} onChange={e=>editRow(i,{name:e.target.value})}/></td>
          {(['layer','datatype','z_min_um','z_max_um'] as const).map((k,j)=><td key={k}><input aria-label={['Layer number ','Datatype ','Layer bottom ','Layer top '][j]+(i+1)} type="number"
            step={j<2?1:'any'} min={j<2?0:-500} max={j<2?65535:500} value={numeric(layer[k])} onChange={e=>editRow(i,{[k]:e.target.valueAsNumber})}/></td>)}
          <td><select aria-label={'Layer material '+(i+1)} value={layer.material.id} onChange={e=>editRow(i,{material:materials.find(m=>m.id===e.target.value)!})}>
            {materials.map(m=><option key={m.id} value={m.id}>{m.name}</option>)}</select></td>
          <td><button type="button" aria-label={'Remove layer '+(i+1)} disabled={stack.layers.length===1}
            onClick={()=>setDraft({...stack,layers:stack.layers.filter((_,n)=>n!==i)})}>Remove</button></td></tr>)}</tbody></table></div>
        <div className="mask-tools"><button type="button" onClick={addLayer} disabled={stack.layers.length>=64}>Add layer</button>
          {control('Apply layer map',useMap,!draft)}
          {draft && <button type="button" onClick={()=>{setDraft(undefined);setError('');}}>Discard layer edits</button>}
          {active && !draft && <button type="button" onClick={()=>jsonDownload(active,base+'-process.json')}>Download layer map</button>}</div>
        {draft && <p>Review the layer numbers, material and vertical interval, then apply the map.</p>}</>}
    </fieldset>
    {active&&!draft&&<MaskRules key={JSON.stringify(active.layers)} scene={scene} stack={active} hierarchy={context.gds_hierarchy}/>}
    <fieldset disabled={busy || !!draft || !active}><legend>Export this design</legend>
      <label>Mask format <select aria-label="Mask format" value={format} onChange={e=>{setFormat(e.target.value as 'gds'|'oasis');setPrepared(undefined);}}>
        <option value="gds">GDSII</option><option value="oasis">OASIS</option></select></label>
      {control(format==='oasis'?'Prepare OASIS export':'Prepare GDS export',prepareExport,!active || !!draft)}
      {current?.output && <><Report report={current.output.report}/><div className="mask-tools">
        <button type="button" onClick={()=>save(new Blob([Uint8Array.from(atob('oasis_base64' in current.output! ? current.output.oasis_base64 : current.output!.gds_base64),s=>s.charCodeAt(0))],{type:'application/octet-stream'}),base+(format==='oasis'?'.oas':'.gds'))}>Download {format==='oasis'?'OASIS':'GDS'}</button>
        <button type="button" onClick={()=>jsonDownload(current.output!.sidecar,base+'-identity.json')}>Download identity sidecar</button></div></>}
    </fieldset>
    <fieldset disabled={busy || !!draft || !active}><legend>Import a layout</legend>
      <div className="mask-files"><label>GDS file or OASIS file<input type="file" accept=".gds,.gdsii,.strm,.oas,.oasis" onChange={e=>setFile(e,setMask)}/></label>
        <label>Identity sidecar (optional)<input type="file" accept=".json" onChange={e=>setFile(e,setSidecar)}/></label>
        <label>Top cell (optional)<input maxLength={32} value={top} onChange={e=>{setTop(e.target.value);setPrepared(undefined);}}/></label></div>
      {control(mask && /\.(oas|oasis)$/i.test(mask.name)?'Preview OASIS import':'Preview GDS import',prepareImport,!mask || !active || !!draft)}
      {current?.input && <><MaskPreview scene={current.input.geometry}/><Report report={current.input.report}/>
        <details><summary>Cell hierarchy</summary><ul>{current.input.hierarchy.cells.map(cell=><li key={cell.name}><strong>{cell.name}</strong> · {cell.polygons.length} polygons · {cell.references.length} references</li>)}</ul></details>
        <p>{current.input.report.identity_restored?'Verified sidecar restored the original solids, components and ports.':'Imported masks use the reviewed layer map for material and height.'}</p>
        {control('Replace design with imported geometry',async()=>{
          const value=current.input!;assertCurrent();await apply({process:value.process,gds_hierarchy:value.hierarchy},value.geometry);setPrepared(undefined);
        })}</>}
    </fieldset>
    {busy&&<p role="status">Checking the local layout…</p>}{error&&<p role="alert" className="mask-error">{error}</p>}
  </details>;
}
