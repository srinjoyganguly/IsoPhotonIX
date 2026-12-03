import {useEffect,useState} from 'react';
import {request} from './api';
import {ProbePolarization} from './ProbePolarization';
import './layoutProbe.css';

type Point={x:number;y:number;z:number};
type TensorProbe={object_id:string;material_id:string;polar_deg:number;azimuth_deg:number;epsilon_relative_xyz:number[][];
  native_inverse_epsilon_xyz?:number[][];homogeneous_cells:number;maximum_inverse_error?:number;position_um?:number[]};
type Trace={metadata:{solver:string;field_probe:{method?:string}};
  dispersive_check?:{source_convention:string;validated_materials:number;coefficient_error:number;time_step_seconds:number;steps:number};
  dielectric_tensors?:TensorProbe[];times_fs:number[];field_components:('Ex'|'Ey'|'Ez')[];electric:[number,number,number][];position_um:Point|number[];source_um:Point|number[];wavelength_um:number};
const fmt=(v:number)=>String(Number(v.toPrecision(7)));
const xyz=(point:Point|number[])=>Array.isArray(point)?point:[point.x,point.y,point.z];

export function LayoutProbe({id}:{id:string}) {
  const [data,setData]=useState<Trace>(),[error,setError]=useState(''),[retry,setRetry]=useState(0);
  const [axis,setAxis]=useState(1),[index,setIndex]=useState(0);
  useEffect(()=>{
    let active=true;setData(undefined);setError('');
    request<Trace>('/api/jobs/'+id+'/layout-probe').then(r=>{
      if(!active)return;
      const t=r.times_fs;
      if(t.length<2||t.length!==r.electric.length||r.field_components.join(',')!=='Ex,Ey,Ez'||
         t.some((v,i)=>!Number.isFinite(v)||(i>0&&t[i-1]>=v))||r.electric.some(row=>row.length!==3||!row.every(Number.isFinite))){
        throw Error('Stored electric fields and times do not describe a physical three-component trace.');
      }
      // Start at the measured peak of the driven Ey component.
      setIndex(r.electric.reduce((best,row,i,rows)=>Math.abs(row[1])>Math.abs(rows[best][1])?i:best,0));setData(r);
    }).catch(e=>{if(active)setError(e.message);});
    return()=>{active=false;};
  },[id,retry]);
  if(error)return <p role="alert" className="studio-error">{error} <button onClick={()=>setRetry(v=>v+1)}>Retry field trace</button></p>;
  if(!data)return <p role="status">Reading the stored point-probe fields…</p>;
  const times=data.times_fs,values=data.electric.map(v=>v[axis]),peak=Math.max(...values.map(Math.abs))||1;
  const x=(i:number)=>65+520*(times[i]-times[0])/(times[times.length-1]-times[0]),y=(v:number)=>85-65*v/peak;
  const path=values.map((v,i)=>(i?'L':'M')+x(i)+' '+y(v)).join(' ');
  return <section className="layout-probe" aria-label="Measured electric field at the point probe">
    <h3>Point-probe fields</h3>
    <p>Probe (x, y, z) = ({xyz(data.position_um).map(fmt).join(', ')}) µm · {times.length} stored times</p>
    <p>Actual Ey source = ({xyz(data.source_um).map(fmt).join(', ')}) µm · vacuum wavelength {data.wavelength_um} µm</p>
    <label>Probe component<select value={axis} onChange={e=>setAxis(Number(e.target.value))}>{data.field_components.map((key,i)=><option key={key} value={i}>{key}</option>)}</select></label>
    <svg role="img" aria-label="Electric field versus native solver time" viewBox="0 0 620 186">
      <path className="axis" d="M65 20V150M65 85H585"/><path className="trace" d={path}/>
      <circle cx={x(index)} cy={y(values[index])} r="3.5"/>
      <text x="60" y="24" textAnchor="end">{fmt(peak)}</text><text x="60" y="152" textAnchor="end">{fmt(-peak)}</text>
      <text x="65" y="175">{fmt(times[0])}</text><text x="325" y="177" textAnchor="middle">Time (fs)</text>
      <text x="585" y="175" textAnchor="end">{fmt(times.at(-1)!)}</text>
    </svg>
    <label>Probe time sample<input aria-label="Probe time sample" type="range" min={0} max={times.length-1} value={index} onChange={e=>setIndex(Number(e.target.value))}/></label>
    <dl className="study-summary"><div><dt>Time</dt><dd data-probe-time={times[index]}>{fmt(times[index])} fs</dd></div>
      {data.field_components.map((key,i)=><div key={key}><dt>{key}</dt><dd data-probe-component={key} data-value={data.electric[index][i]}>{fmt(data.electric[index][i])}</dd></div>)}</dl>
    <p className="studio-muted">{data.metadata.solver==='fdtdx'?'Native FDTDX field components interpolated on their staggered grids.':'Native Meep interpolation at the requested probe coordinate.'} Electric fields use arbitrary source units.</p>
    {data.dispersive_check&&<details><summary>Native dispersion and current check</summary>
      <p>{data.dispersive_check.validated_materials} recorded material bindings · {data.dispersive_check.steps} time steps of {fmt(data.dispersive_check.time_step_seconds*1e15)} fs.
        Maximum oscillator coefficient error {data.dispersive_check.coefficient_error.toExponential(2)}.</p>
      <p>Source convention · {data.dispersive_check.source_convention}.</p></details>}
    {!!data.dielectric_tensors?.length&&<section aria-label="Constitutive tensor samples"><h3>Dielectric tensors</h3>
      {data.dielectric_tensors.map(row=><details key={row.object_id}><summary>{row.object_id} · polar {row.polar_deg}° · azimuth {row.azimuth_deg}°</summary>
        <table aria-label={row.object_id+' relative permittivity'}><caption>Relative permittivity ε in scene x, y, z</caption><tbody>
          {row.epsilon_relative_xyz.map((values,i)=><tr key={i}><th scope="row">{['x','y','z'][i]}</th>{values.map((v,j)=><td key={j}>{fmt(v)}</td>)}</tr>)}</tbody></table>
        {row.position_um?<p>Native inverse tensor sampled at ({row.position_um.map(fmt).join(', ')}) µm. Maximum component error {row.maximum_inverse_error?.toExponential(2)}.</p>:
          <p>This region has no homogeneous three-cell neighborhood for a native tensor check.</p>}</details>)}
    </section>}
    <button className="studio-action" onClick={()=>{const a=document.createElement('a'),url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)+'\n'],{type:'application/json'}));a.href=url;a.download='point-probe-'+id.slice(0,8)+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}}>Export probe trace JSON</button>
    <ProbePolarization key={id} job={id} times={times} wavelength={data.wavelength_um}/>
  </section>;
}
