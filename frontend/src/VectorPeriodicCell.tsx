import {useEffect,useMemo,useRef,useState} from 'react';
import {useStudyAdmission} from './ProjectModalStudy';
import {useModeTarget} from './ProjectSlabModes';
import type {Project, VectorCellStudy} from './projectStore';
import {request} from './api';
import {fieldColor} from './fieldPalette';

const targetPath='/api/periodic/vector-cell/target';
export function VectorCellForm({project,study,onApply}:{project:Project;study?:VectorCellStudy;onApply:(s:VectorCellStudy)=>void}) {
  const [id]=useState(()=>study?.id??crypto.randomUUID());
  const [name,setName]=useState(study?.name??'Doubly periodic polarization');
  const [target,setTarget]=useState(study?.settings.device??'');
  const [wave,setWave]=useState(String(study?.settings.wavelength_um??1.55));
  const [mesh,setMesh]=useState(String(study?.settings.resolution??25));
  const post=project.geometry.objects.length===1?project.geometry.objects[0]:undefined;
  const native=useModeTarget(!!target,0,targetPath);
  const draft=useMemo<VectorCellStudy|undefined>(()=>post&&target&&name.trim()&&Number(wave)>0&&Number(mesh)>0?
    {id,name:name.trim(),settings:{schema_version:24,study_type:'vector-periodic-cell',solver:'meep',device:'cpu',
      post_id:post.id,resolution:Number(mesh),wavelength_um:Number(wave)}}:undefined,[id,name,target,wave,mesh,post]);
  const check=useStudyAdmission<unknown>(project,draft);
  return <form className="study-form" onSubmit={e=>{e.preventDefault();if(draft&&native?.available&&check.data)onApply(draft);}}>
    <label>Study name<input value={name} onChange={e=>setName(e.target.value)} required/></label>
    <label>Execution target<select value={target} onChange={e=>setTarget(e.target.value)}><option value="">Choose a local target…</option><option value="cpu">Meep · CPU</option></select></label>
    <label>Vacuum wavelength (µm)<input type="number" value={wave} step="any" onChange={e=>setWave(e.target.value)} required/></label>
    <label>Cells per µm<input type="number" min={12} max={96} value={mesh} step="1" onChange={e=>setMesh(e.target.value)} required/></label>
    <p>Each run excites x and y polarization separately. The post repeats along x and y. The solver adds 1.25 wavelengths of space per side along z, including an absorbing boundary.</p>
    {!post&&<p role="alert">Select a design containing one centred rectangular post.</p>}
    {check.error&&<p role="alert">{check.error}</p>}
    {target&&<p role="status">{native?.available?'Meep CPU available':native?.reason??'Checking Meep CPU…'}</p>}
    <button className="studio-action primary" disabled={!draft||!native?.available||!check.data}>{study?'Apply settings':'Add study'}</button>
  </form>;
}

type Complex=[number,number];
type Data={x_um:number[];y_um:number[];magnitude:number[][];measurement:{settled:boolean;version:string;t:Complex[][];r:Complex[][];zero_order_power_sum:number[]}};
export function VectorCellResults({id}:{id:string}) {
  const [source,setSource]=useState('x'),[component,setComponent]=useState('y');
  const [data,setData]=useState<Data>(),[error,setError]=useState('');
  const ref=useRef<HTMLCanvasElement>(null);
  const url='/api/jobs/'+id+'/vector-cell?polarization='+source+'&component='+component;
  useEffect(()=>{let active=true;setData(undefined);setError('');request<Data>(url)
    .then(d=>{if(active)setData(d);}).catch(e=>{if(active)setError(e.message);});return()=>{active=false;};},[url]);
  useEffect(()=>{const c=ref.current,ctx=c?.getContext('2d');if(!c||!ctx||!data)return;
    const nx=data.x_um.length,ny=data.y_um.length,peak=Math.max(...data.magnitude.flat(),1e-30);
    c.width=nx;c.height=ny;const img=ctx.createImageData(nx,ny);
    data.magnitude.forEach((row,j)=>row.forEach((v,i)=>{const n=((ny-1-j)*nx+i)*4;
      img.data.set([...fieldColor('sequential',v/peak),255],n);}));
    ctx.putImageData(img,0,0);
  },[data]);
  return <section aria-label="Vector polarization measurement"><h3>Transmitted electric field</h3>
    <label>Incident polarization <select aria-label="Incident polarization" value={source} onChange={e=>setSource(e.target.value)}><option>x</option><option>y</option></select></label>
    <label>Field component <select aria-label="Field component" value={component} onChange={e=>setComponent(e.target.value)}><option>x</option><option>y</option></select></label>
    {error&&<p role="alert">{error}</p>}
    {data?<><figure><canvas ref={ref} role="img" aria-label={'Magnitude of transmitted E'+component+' under '+source+' incidence'} style={{width:'min(100%, 22rem)',aspectRatio:'1',imageRendering:'pixelated'}}/>
      <figcaption>Transverse field magnitude relative to the empty incident field. Peak {Math.max(...data.magnitude.flat()).toPrecision(5)}. x increases to the right and y upwards.</figcaption></figure>
      <table><caption>Complex amplitude and modal power at the matched planes</caption><thead><tr><th>Channel</th><th>Amplitude (real, imaginary)</th><th>Power</th></tr></thead>
      <tbody>{(['t','r'] as const).flatMap(k=>data.measurement[k].map((row,i)=>{const [re,im]=row[source==='x'?0:1];
        return <tr key={k+i}><td>{k==='t'?'Transmission':'Reflection'} · {source} → {'xy'[i]}</td><td>{re.toPrecision(5)}, {im.toPrecision(5)}</td><td>{(re*re+im*im).toPrecision(5)}</td></tr>;}))}</tbody></table>
      <p>Energy sum {data.measurement.zero_order_power_sum[source==='x'?0:1].toPrecision(6)}. {data.measurement.settled?'Both late-field checks passed.':'Late-field convergence remains open.'}</p>
      <a href={url} download="vector-periodic-measurement.json">Download measured field and coefficients</a></>:!error&&<p role="status">Reading native fields…</p>}
  </section>;
}
