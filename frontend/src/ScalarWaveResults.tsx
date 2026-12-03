import {useEffect,useRef,useState} from 'react';
import {request} from './api';
import './scalarWave.css';

type Plane={distance_um:number;scene_z_um:number;qualified:boolean;moments_qualified:boolean;second_moment_radius_xy_um:number[];
  captured_fraction:number;axial_scalar_flux:number;relative_axial_flux_drift:number;full_integrated_intensity:number;cropped_integrated_intensity:number;
  near_nyquist_fraction:number;undersampled_transfer_fraction:number;padded_edge_fraction:number;launch_edge_fraction:number};
type Aberration={qualified:boolean;checks:Record<string,boolean>;sampled_rms_waves:number;sampled_rms_opd_um:number;
  on_axis_strehl:number|null;peak_strehl:number|null;axis_deg:number;nominal_focal_distance_um:number;peak_intensity:number;ideal_peak_intensity:number;
  opd_waves:number[][];ideal_focal_real:number[][];ideal_focal_imag:number[][];sampled_focal_peak_xy_um:number[]};
type Result={aberration?:Aberration;plane:number;distances_um:number[];x_um:number[];y_um:number[];sample_indices_x:number[];sample_indices_y:number[];full_grid_xy:number[];
  field_real:number[][];field_imag:number[][];phase_valid:boolean[][];input_pupil:number[][];summary:Plane;all_planes:Plane[];actual_device:string;precision:string};
const fmt=(v:number)=>String(Number(v.toPrecision(6)));
const palette=[[8,9,28],[39,33,105],[34,95,150],[36,163,156],[158,213,128],[255,238,156]];
function intensityColor(t:number){
 const f=Math.min(1,Math.max(0,t))*(palette.length-1),a=Math.min(palette.length-2,Math.floor(f)),s=f-a;
 return palette[a].map((v,k)=>Math.round(v*(1-s)+palette[a+1][k]*s));
}
function signedColor(value:number,limit:number){
 const t=Math.min(1,Math.abs(value)/(limit||1)),end=value<0?[34,83,144]:[180,53,44];
 return end.map((u,i)=>Math.round([248,246,235][i]*(1-t)+u*t));
}
function cyclic(phase:number){return [0,-2*Math.PI/3,2*Math.PI/3].map(d=>Math.round(128+115*Math.cos(phase+d)));}
export function ScalarWaveResults({id,initialPlane=0}:{id:string;initialPlane?:number}){
 const [plane,setPlane]=useState(initialPlane),[mode,setMode]=useState('intensity'),[r,setR]=useState<Result>(),[error,setError]=useState('');
 const [pick,setPick]=useState([0,0]);const canvas=useRef<HTMLCanvasElement>(null);
 useEffect(()=>{let live=true;setError('');setR(undefined);
  request<Result>('/api/jobs/'+id+'/wave-optics?plane='+plane+'&samples=128').then(data=>{
   if(live){setR(data);setPick([data.x_um.indexOf(0),data.y_um.indexOf(0)]);}
  }).catch(e=>{if(live)setError(e.message);});return()=>{live=false;};
 },[id,plane]);
 useEffect(()=>{
  if(!r||!canvas.current)return;const nx=r.x_um.length,ny=r.y_um.length,c=canvas.current;
  c.width=nx;c.height=ny;const ctx=c.getContext('2d');if(!ctx)return;
  let peak=0;for(let j=0;j<ny;j++)for(let i=0;i<nx;i++){peak=Math.max(peak,r.field_real[j][i]**2+r.field_imag[j][i]**2);}
  const wave=r.aberration,opdLimit=wave?Math.max(...wave.opd_waves.map(row=>Math.max(...row.map(Math.abs)))):0;
  const pixels=ctx.createImageData(nx,ny);
  for(let j=0;j<ny;j++)for(let i=0;i<nx;i++){
   const a=r.field_real[j][i],b=r.field_imag[j][i],idx=4*((ny-1-j)*nx+i);
   const color=mode==='opd'&&wave?(r.input_pupil[j][i]>0?signedColor(wave.opd_waves[j][i],opdLimit):[48,50,58]):
      mode==='ideal'&&wave?intensityColor((wave.ideal_focal_real[j][i]**2+wave.ideal_focal_imag[j][i]**2)/Math.max(wave.ideal_peak_intensity,wave.peak_intensity)):
      mode==='phase'?(r.phase_valid[j][i]?cyclic(Math.atan2(b,a)):[48,50,58]):
      intensityColor(mode==='pupil'?r.input_pupil[j][i]:(a*a+b*b)/((wave&&r.summary.distance_um===wave.nominal_focal_distance_um?Math.max(wave.ideal_peak_intensity,wave.peak_intensity):peak)||1));
   pixels.data.set([...color,255],idx);
  }
  ctx.putImageData(pixels,0,0);
 },[r,mode]);
 if(error)return <p role="alert">{error}</p>;
 if(!r)return <p role="status">Reading native complex wavefront…</p>;
 const [i,j]=pick.map(v=>Math.max(0,v));const a=r.field_real[j][i],b=r.field_imag[j][i],s=r.summary,valid=r.phase_valid[j][i];
 const view=(m:string)=>m==='ideal'?'Matched ideal focal intensity':m==='opd'?'Input optical path error':m==='phase'?'Phase':m==='pupil'?'Input pupil transmission':'Intensity';
 const adjust=(axis:number,delta:number)=>setPick(old=>old.map((v,k)=>k===axis?Math.max(0,Math.min((k===0?r.x_um:r.y_um).length-1,v+delta)):v));
 return <section className="wave-results" aria-label="Measured scalar wavefront">
   <h3>Propagated wavefront</h3>
   <div className="field-grid"><label>Observation plane<select value={plane} onChange={e=>setPlane(Number(e.target.value))}>
     {r.distances_um.map((z,k)=><option value={k} key={k}>{z} µm from source</option>)}</select></label>
     <label>Wavefront display<select value={mode} onChange={e=>setMode(e.target.value)}><option value="intensity">Intensity</option><option value="phase">Phase</option><option value="pupil">Input pupil transmission</option>{r.aberration&&<><option value="opd">Input optical path error</option><option value="ideal">Matched ideal focal intensity</option></>}</select></label></div>
   <div className="wave-canvas-wrap"><canvas ref={canvas} role="img" aria-label={view(mode)+' versus transverse x and y'} tabIndex={0}
     style={{aspectRatio:String((r.x_um.at(-1)!-r.x_um[0])/(r.y_um.at(-1)!-r.y_um[0]))}}
     onClick={e=>{const rect=e.currentTarget.getBoundingClientRect();setPick([Math.min(r.x_um.length-1,Math.max(0,Math.round((e.clientX-rect.left)/rect.width*(r.x_um.length-1)))),
       Math.min(r.y_um.length-1,Math.max(0,Math.round((1-(e.clientY-rect.top)/rect.height)*(r.y_um.length-1))))]);}}
     onKeyDown={e=>{if(['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(e.key)){e.preventDefault();adjust(e.key==='ArrowLeft'||e.key==='ArrowRight'?0:1,e.key==='ArrowLeft'||e.key==='ArrowDown'?-1:1);}}}/>
     <p>x {fmt(r.x_um[0])}…{fmt(r.x_um.at(-1)!)} µm · y {fmt(r.y_um[0])}…{fmt(r.y_um.at(-1)!)} µm, increasing upward.</p></div>
   <p>{mode==='opd'?'Signed optical path error in waves. Blue is negative, red is positive, and grey is outside the pupil.':mode==='ideal'||mode==='intensity'&&s.distance_um===r.aberration?.nominal_focal_distance_um?'Both focal intensity images share the same scale and incident pupil power.':mode==='intensity'?'Colour spans zero to this plane’s peak intensity.':mode==='phase'?'Cyclic colour spans −π to +π. Grey marks unqualified phase.':'Amplitude transmission of the input pupil ranges from zero to one.'} Click the map or use arrow keys to inspect a native sample.</p>
   <dl className="study-summary"><div><dt>Sample (x, y)</dt><dd data-physical-sample={r.x_um[i]+','+r.y_um[j]}>{fmt(r.x_um[i])}, {fmt(r.y_um[j])} µm</dd></div>
     {mode==='opd'&&r.aberration&&<div><dt>Optical path error at sample</dt><dd data-opd-waves={r.input_pupil[j][i]>0?r.aberration.opd_waves[j][i]:''}>{r.input_pupil[j][i]>0?fmt(r.aberration.opd_waves[j][i])+' waves':'Outside pupil'}</dd></div>}
     {mode==='ideal'&&r.aberration&&<div><dt>Matched ideal intensity at sample</dt><dd data-ideal-intensity={r.aberration.ideal_focal_real[j][i]**2+r.aberration.ideal_focal_imag[j][i]**2}>{fmt(r.aberration.ideal_focal_real[j][i]**2+r.aberration.ideal_focal_imag[j][i]**2)}</dd></div>}
     <div><dt>Observed complex scalar field (Re, Im)</dt><dd data-field-real={a} data-field-imag={b}>{fmt(a)}, {fmt(b)}</dd></div>
     <div><dt>Intensity |U|²</dt><dd data-intensity={a*a+b*b}>{fmt(a*a+b*b)}</dd></div>
     <div><dt>Principal phase</dt><dd data-phase-valid={String(valid)}>{valid?fmt(Math.atan2(b,a))+' rad':'Withheld'}</dd></div>
     <div><dt>Sampling qualification</dt><dd>{s.qualified?'Accepted':'Inconclusive'}</dd></div>
     <div><dt>Window capture</dt><dd>{fmt(100*s.captured_fraction)}%</dd></div>
     <div><dt>Second-moment radii x, y</dt><dd>{s.moments_qualified?s.second_moment_radius_xy_um.map(fmt).join(', ')+' µm':'Withheld'}</dd></div>
     <div><dt>Forward axial scalar flux</dt><dd>{fmt(s.axial_scalar_flux)} relative units</dd></div></dl>
   {r.aberration&&<section aria-label="Matched focal comparison"><h4>Matched focal comparison</h4>
     <p>Primary astigmatism at {fmt(r.aberration.axis_deg)}°. Sampled pupil RMS {fmt(r.aberration.sampled_rms_waves)} waves ({fmt(1000*r.aberration.sampled_rms_opd_um)} nm).</p>
     <dl className="study-summary"><div><dt>On-axis Strehl</dt><dd data-on-axis-strehl={r.aberration.on_axis_strehl??''}>{r.aberration.on_axis_strehl===null?'Withheld':fmt(r.aberration.on_axis_strehl)}</dd></div>
       <div><dt>Sampled peak Strehl</dt><dd>{r.aberration.peak_strehl===null?'Withheld':fmt(r.aberration.peak_strehl)}</dd></div></dl>
     <p>Both fields are evaluated {fmt(r.aberration.nominal_focal_distance_um)} µm from the pupil. The brightest sampled pixel is at (x, y) = ({r.aberration.sampled_focal_peak_xy_um.map(fmt).join(', ')}) µm in that plane.</p>
     {!r.aberration.qualified&&<p role="status">Inconclusive. Failed checks: {Object.entries(r.aberration.checks).filter(([,ok])=>!ok).map(([key])=>key.replaceAll('_',' ')).join(', ')}.</p>}
   </section>}
   <details><summary>Sampling and power diagnostics</summary><p>{r.actual_device} · {r.precision} · {r.full_grid_xy.join(' × ')} physical input/output samples. Source-normalized scalar amplitudes.</p>
     <p>Intensity integrated over the displayed window {fmt(s.cropped_integrated_intensity)}. Full padded domain {fmt(s.full_integrated_intensity)}. Axial flux relative drift {fmt(s.relative_axial_flux_drift)}.</p>
     <p>Near Nyquist {fmt(100*s.near_nyquist_fraction)}% · under-resolved transfer {fmt(100*s.undersampled_transfer_fraction)}% · padded edge {fmt(100*s.padded_edge_fraction)}% · launch edge {fmt(100*s.launch_edge_fraction)}%.</p></details>
   <a className="studio-action" href={'/api/jobs/'+id+'/wave-optics?plane='+plane+'&samples=512'} download={'scalar-wave-plane-'+plane+'.json'}>Download full plane JSON</a>
 </section>;
}
