import {HierarchyGpuEvidence} from './HierarchyGpuEvidence';
import {PortSampling} from './PortSampling';
import {HierarchicalField} from './HierarchicalField';
import {useEffect,useRef,useState} from 'react';
import {request} from './api';
import {CircuitResults} from './CircuitResults';
import {downloadCircuit,jsonFile,saveCircuitJson,type Circuit,type CircuitResult,type CompactModel} from './circuitModel';

type Workspace={schema:'isophotonix-hierarchy-workspace-v1';network:Circuit;placements:Record<string,number>;
  schematic:Record<string,unknown>;mask_base64:string};
type NativeCase={qualification_counts:{pass:number;fail:number;inconclusive:number};max_abs_delta_power:number;
  max_abs_delta_complex:number;max_abs_delta_phase_rad:number};
type Example=Workspace&{swapped_schematic:Workspace['schematic'];benchmark:{meshes:Record<string,{correct:NativeCase}>;cross_mesh?:NativeCase|null}};
type PinPath=[string,string][];
type Checks={status:'pass'|'fail';issues:unknown[];verified_pin_count:number;dbu_um:number;top_cell:string;
  material_continuity?:{actual_top_material_paths:PinPath[];expected_top_material_paths:PinPath[]}};

async function archive(path:string,value:unknown,name:string){
  const response=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(value)});
  if(!response.ok){const reason=await response.json();throw Error(String(reason.detail||response.statusText));}
  downloadCircuit(await response.blob(),name);
}
function loadWorkspace(value:Workspace){
  if(value?.schema!=='isophotonix-hierarchy-workspace-v1'||value.network?.schema!=='isophotonix-circuit'
    ||typeof value.placements!=='object'||value.placements===null||!value.schematic||typeof value.mask_base64!=='string'
    ||!Array.isArray(value.network.instances)||!value.network.instances.length||value.network.instances.length>128
    ||!Array.isArray(value.network.connections)||!Array.isArray(value.network.external_ports)
    ||!value.network.instances.every(q=>q&&typeof q.id==='string'&&Number.isFinite(value.placements[q.id])))throw Error('Choose a saved hierarchical assembly.');
  return {schema:value.schema,network:value.network,placements:value.placements,schematic:value.schematic,mask_base64:value.mask_base64};
}
function encodeBytes(bytes:Uint8Array){
  const chunks=[];
  for(let i=0;i<bytes.length;i+=16384)chunks.push(String.fromCharCode(...bytes.subarray(i,i+16384)));
  return btoa(chunks.join(''));
}

export function HierarchicalCircuit(){
  const [example,setExample]=useState<Example>(),[work,setWork]=useState<Workspace>();
  const [schematicChoice,setSchematicChoice]=useState<'nominal'|'swapped'|'custom'>('nominal');
  const [knownOptics,setKnownOptics]=useState(true);
  const [result,setResult]=useState<{matrix:CircuitResult;model:CompactModel}>();
  const [layout,setLayout]=useState<Checks>(),[busy,setBusy]=useState(false),[error,setError]=useState('');
  const [touchFile,setTouchFile]=useState<File>(),[basisFile,setBasisFile]=useState<File>();
  const [originText,setOriginText]=useState<Record<string,string>>({});
  const generation=useRef(0);
  useEffect(()=>{
    const ticket=++generation.current;
    request<Example>('/api/hierarchy/example').then(value=>{
      if(ticket===generation.current){setExample(value);setWork(loadWorkspace(value));}
    }).catch(e=>{if(ticket===generation.current)setError(e.message);});
    return ()=>{++generation.current;};
  },[]);
  function reset(value:Workspace,original=false){
    setWork(loadWorkspace(value));setOriginText({});setResult(undefined);setLayout(undefined);setError('');
    setSchematicChoice(original?'nominal':'custom');setKnownOptics(original);
  }
  async function act(action:()=>Promise<void>){
    if(busy)return;
    setBusy(true);setError('');
    try{await action();}catch(e){setError((e as Error).message);}finally{setBusy(false);}
  }
  const update=(change:Partial<Workspace>)=>{if(work)reset({...work,...change});};
  const pick=async(file:File|undefined,role:'workspace'|'network'|'mask'|'schematic')=>{
    if(!file||!work)return;
    await act(async()=>{
      if(role==='mask'){
        if(file.size>4*1024*1024)throw Error('Choose a mask no larger than 4 MiB.');
        update({mask_base64:encodeBytes(new Uint8Array(await file.arrayBuffer()))});
      }else{
        const value=await jsonFile(file);
        if(role==='workspace')reset(value);
        else if(role==='network'){
          if(value?.schema!=='isophotonix-circuit'||!Array.isArray(value.instances)||!value.instances.length)throw Error('Choose a versioned circuit with measured child models.');
          update({network:value,placements:Object.fromEntries(value.instances.map((q:{id:string})=>[q.id,work.placements[q.id]??0]))});
        }else update({schematic:value});
      }
    });
  };
  const reportError=error&&<p className="studio-error" role="alert">{error}</p>;
  if(!work||!example)return <section>{reportError||<p role="status">Reading the measured four-port example…</p>}</section>;
  const {network,placements}=work;
  const invalidOrigin=Object.values(originText).some(v=>!v.trim()||!Number.isFinite(Number(v)));
  const downloadMask=()=>{
    const raw=Uint8Array.from(atob(work.mask_base64),c=>c.charCodeAt(0));
    const oasis=String.fromCharCode(...raw.subarray(0,11)).startsWith('%SEMI-OASIS');
    downloadCircuit(new Blob([raw]),oasis?'assembly.oas':'assembly.gds');
  };
  return <section aria-label="Hierarchical optical assembly">
    <fieldset className="circuit-source" disabled={busy}><legend>Hierarchical assembly</legend>
      <div className="studio-tools"><label className="studio-action">Open assembly<input type="file" aria-label="Open assembly JSON" accept=".json" onChange={e=>void pick(e.currentTarget.files?.[0],'workspace')}/></label>
        <button className="studio-action" disabled={invalidOrigin} onClick={()=>saveCircuitJson(work,'optical-assembly.json')}>Save assembly</button>
        <button className="studio-action" onClick={()=>reset(example,true)}>Load two-coupler example</button></div>
      <p>{network.instances.length} child instances · {network.external_ports.length} external ports · {network.connections.length} internal connections</p>
      <div className="circuit-fields">{network.instances.map(q=><label key={q.id}>{q.id} origin x (µm)
        <input type="number" step="any" required value={originText[q.id]??placements[q.id]} onChange={e=>{
          const raw=e.currentTarget.value,v=e.currentTarget.valueAsNumber;
          setOriginText(previous=>({...previous,[q.id]:raw}));
          setResult(undefined);setLayout(undefined);setKnownOptics(false);
          if(Number.isFinite(v)){
            setWork({...work,placements:{...placements,[q.id]:v}});setError('');
          }else setError('Enter a finite origin in µm.');
        }}/></label>)}</div>
      <details><summary>Import circuit, mask or schematic</summary><div className="circuit-fields">
        <label>Measured network JSON<input type="file" accept=".json" onChange={e=>void pick(e.currentTarget.files?.[0],'network')}/></label>
        <label>GDSII or OASIS mask<input type="file" accept=".gds,.gdsii,.oas,.oasis" onChange={e=>void pick(e.currentTarget.files?.[0],'mask')}/></label>
        <label>Abutment schematic JSON<input type="file" accept=".json" onChange={e=>void pick(e.currentTarget.files?.[0],'schematic')}/></label>
      </div></details>
      <div className="studio-tools"><button className="studio-action primary" disabled={invalidOrigin} onClick={()=>void act(async()=>{
        setResult(undefined);
        const model=await request<CompactModel>('/api/hierarchy/reduce',{network,placements});
        const matrix=await request<CircuitResult>('/api/circuits/solve',network);setResult({model,matrix});
      })}>Solve hierarchical circuit</button>
        <button className="studio-action" disabled={invalidOrigin} onClick={()=>void act(()=>archive('/api/hierarchy/export',{network,placements,mask_base64:work.mask_base64,schematic:work.schematic},'circuit-python-notebook.zip'))}>Export circuit Python + notebook</button>
        <button className="studio-action" onClick={downloadMask}>Download mask</button></div>
    </fieldset>
    <fieldset className="circuit-source" disabled={busy}><legend>Layout versus schematic</legend>
      <label>Expected connections<select aria-label="Expected connections" value={schematicChoice} onChange={e=>{
        const choice=e.target.value as 'nominal'|'swapped';
        setSchematicChoice(choice);setLayout(undefined);setError('');
        setWork({...work,schematic:choice==='swapped'?example.swapped_schematic:example.schematic});
      }}>{schematicChoice==='custom'&&<option value="custom">Imported schematic</option>}
        <option value="nominal">Example · straight lane joins</option><option value="swapped">Example · swapped lane joins</option></select></label>
      <button className="studio-action" onClick={()=>void act(async()=>{
        setLayout(undefined);setLayout(await request<Checks>('/api/gds/lvs',{mask_base64:work.mask_base64,schematic:work.schematic}));
      })}>Check physical pins</button>
      {layout&&<div role="status"><strong>{layout.status==='pass'?'Physical pins match':'Connectivity mismatch'}</strong>
        <p>{layout.top_cell} · {layout.verified_pin_count} physical pins · {layout.issues.length} reported differences</p>
        {layout.material_continuity&&<details><summary>Physical silicon paths ({layout.material_continuity.actual_top_material_paths.length})</summary>
          <ul>{layout.material_continuity.actual_top_material_paths.map(path=><li key={JSON.stringify(path)}>{path.map(endpoint=>endpoint.join('.')).join(' · ')}</li>)}</ul>
          <p>The mask connects these pins through silicon on the selected layer. The measured optical model also includes coupling across the gap.</p></details>}
        <button className="studio-action" onClick={()=>saveCircuitJson(layout,'physical-connectivity.json')}>Download pin report</button></div>}
    </fieldset>
    {reportError}
    {result&&<><CircuitResults result={result.matrix}/><div className="studio-tools">
      <button className="studio-action" disabled={busy} onClick={()=>saveCircuitJson(result.model,'hierarchical-model.json')}>Save compact model</button>
      <button className="studio-action" disabled={busy} onClick={()=>void act(()=>archive('/api/hierarchy/touchstone',{network,placements},'optical-touchstone.zip'))}>Export Touchstone + optical basis</button></div></>}
    {knownOptics&&<section aria-label="Direct electromagnetic comparison"><h3>Comparison with the full 3D device</h3>
      <table><thead><tr><th>Cells per µm</th><th>Passing samples</th><th>Largest power error</th><th>Largest strong-channel phase error</th></tr></thead>
        <tbody>{Object.entries(example.benchmark.meshes).map(([mesh,{correct:c}])=><tr key={mesh}><td>{mesh}</td><td>{c.qualification_counts.pass} / {Object.values(c.qualification_counts).reduce((a,b)=>a+b,0)}</td>
        <td>{(100*c.max_abs_delta_power).toFixed(3)} pp</td><td>{c.max_abs_delta_phase_rad==null?'—':c.max_abs_delta_phase_rad.toFixed(4)+' rad'}</td></tr>)}</tbody></table>
      <p>Each sample checks one input, one output and one wavelength at matched port planes.</p>
      {example.benchmark.cross_mesh&&<div aria-label="Independent mesh refinement">
        <h4>Same mask at 16 and 20 cells per µm</h4>
        <p>{example.benchmark.cross_mesh.qualification_counts.pass} of {Object.values(example.benchmark.cross_mesh.qualification_counts).reduce((a,b)=>a+b,0)} direct samples met the mesh tolerances.
          The largest power change was {(100*example.benchmark.cross_mesh.max_abs_delta_power).toFixed(2)} percentage points and the largest strong-channel phase change was {example.benchmark.cross_mesh.max_abs_delta_phase_rad.toFixed(3)} rad.</p>
      </div>}
      <PortSampling/>
      <HierarchicalField/>
      <HierarchyGpuEvidence/>
      <a className="studio-action" href="/api/hierarchy/example/fullwave" download="four-port-meep.zip">Export direct Meep CPU simulation</a></section>}
    <details><summary>Import Touchstone with its optical basis</summary><fieldset className="circuit-fields" disabled={busy}>
      <label>Touchstone 2.0<input type="file" aria-label="Touchstone file" onChange={e=>setTouchFile(e.target.files?.[0])}/></label>
      <label>Optical basis JSON<input type="file" accept=".json" onChange={e=>setBasisFile(e.target.files?.[0])}/></label>
      <button className="studio-action" disabled={!touchFile||!basisFile} onClick={()=>void act(async()=>{
        if(!touchFile||!basisFile)return;
        if(touchFile.size>4*1024*1024)throw Error('Choose a Touchstone file no larger than 4 MiB.');
        const model=await request<CompactModel>('/api/hierarchy/import-touchstone',{text:await touchFile.text(),basis:await jsonFile(basisFile)});
        saveCircuitJson(model,'imported-optical-model.json');
      })}>Import optical model</button></fieldset></details>
  </section>;
}
