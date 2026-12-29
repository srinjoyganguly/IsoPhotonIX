import {useEffect,useRef,useState} from 'react';
import {request} from './api';
import type {MaterialOrigin} from './projectStore';
import {FitQualification,type Qualification} from './MaterialFitOrigin';

type Inputs={table:{name:string};method?:string;max_poles?:number;weighting?:string};
type Fit={qualified:boolean;qualification:Qualification;held_out_errors:{max_abs_n:number;max_abs_k:number;max_relative_k:number|null};material:{name:string}};
function asInputs(value:unknown):Inputs{
  const item=value as Inputs;
  if(!item?.table||typeof item.table.name!=='string')throw Error('Choose inputs.json from a fit export or an editable project with a recorded material.');
  return item;
}

export function ImportMeasuredMaterial({objectId,component,library,assign}:{objectId:string;component:boolean;library:MaterialOrigin[];
  assign:(inputs:unknown,exploratory:boolean)=>Promise<void>}){
  const [items,setItems]=useState<Inputs[]>([]),[index,setIndex]=useState(0);
  const [previewed,setFit]=useState<{source:string;report:Fit}>();
  const [allow,setAllow]=useState(false),[busy,setBusy]=useState(false),[error,setError]=useState('');
  const [done,setDone]=useState(false);const rev=useRef(0);
  const sources=[...library.map(r=>asInputs(r.inputs)),...items];
  // Undo and project edits can change the library entry at the same index.
  const source=JSON.stringify(sources[index]);
  const fit=previewed?.source===source?previewed?.report:undefined;
  useEffect(()=>{rev.current++;setFit(undefined);setAllow(false);setBusy(false);setError('');setDone(false);
    return()=>{rev.current++;};},[objectId]);
  function reset(){rev.current++;setFit(undefined);setAllow(false);setBusy(false);setError('');setDone(false);}
  async function upload(file?:File){
    reset();if(!file)return;const now=rev.current;
    try{if(file.size>4*1024*1024)throw Error('Choose a local JSON under 4 MiB.');
      const data=JSON.parse(await file.text());
      const values=data?.schema==='isophotonix-project'
        ?[...(data.material_fit?[data.material_fit]:[]),...(data.material_library||[])].map(r=>asInputs(r.inputs))
        :[asInputs(data)];
      if(!values.length)throw Error('The selected project contains no source tables.');
      if(now===rev.current){setItems(values);setIndex(library.length);}}
    catch(e){if(now===rev.current)setError((e as Error).message);}
  }
  async function preview(){
    const inputs=sources[index];if(!inputs)return;const now=++rev.current;setBusy(true);setError('');setDone(false);setAllow(false);
    try{const report=await request<Fit>('/api/materials/fit/preview',inputs);if(now===rev.current)setFit({source,report});}
    catch(e){if(now===rev.current)setError((e as Error).message);}
    finally{if(now===rev.current)setBusy(false);}
  }
  async function apply(){
    const inputs=sources[index];if(!inputs||!fit||(!fit.qualified&&!allow))return;
    const now=++rev.current;setBusy(true);setError('');
    try{await assign(inputs,allow);if(now===rev.current){setDone(true);setFit(undefined);setItems([]);setIndex(0);}}
    catch(e){if(now===rev.current)setError((e as Error).message);}
    finally{if(now===rev.current)setBusy(false);}
  }
  return <details><summary>Assign a measured material</summary>
    <p>Import a fitted film project or its exported inputs.json. The source measurements travel with this design.</p>
    {component&&<p>The component recipe and its solids share this assignment. Convert it to editable solids to change one member individually.</p>}
    <label>Material source file<input type="file" accept=".json,application/json" onChange={e=>{void upload(e.target.files?.[0]);e.target.value='';}}/></label>
    {!!sources.length&&<><label>Measured material source<select value={index} onChange={e=>{reset();setIndex(Number(e.target.value));}}>{sources.map((v,i)=><option key={i} value={i}>{v.table.name} · {v.method??'fixed-dictionary'} · {i<library.length?'saved':'imported'}</option>)}</select></label>
    <button type="button" disabled={busy} onClick={()=>void preview()}>Check measured fit</button></>}
    {fit&&<div><p>{fit.qualified?'Held-out limits passed':'Held-out limits missed'} · maximum |Δn| {fit.held_out_errors.max_abs_n.toPrecision(4)}, |Δk| {fit.held_out_errors.max_abs_k.toPrecision(4)}.</p>
      <FitQualification evidence={fit.qualification}/>
      {!fit.qualified&&<label><input type="checkbox" checked={allow} onChange={e=>setAllow(e.target.checked)}/>Allow exploratory assignment</label>}
      <button type="button" disabled={busy||(!fit.qualified&&!allow)} onClick={()=>void apply()}>{component?'Apply fit to component':'Apply fit to selected solid'}</button></div>}
    {done&&<p role="status">Material assigned. Undo restores the previous solid assignment.</p>}
    {error&&<p role="alert">{error}</p>}</details>;
}
