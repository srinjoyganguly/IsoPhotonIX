import {useMemo,useState} from 'react';
import {useStudyAdmission} from './ProjectModalStudy';
import {useModeTarget} from './ProjectSlabModes';
import type {Project,ScalarWaveStudy} from './projectStore';

type Settings=ScalarWaveStudy['settings'];
type Native=Settings&{geometry:Project['geometry']};
export function useWaveAdmission(p:Project,s?:ScalarWaveStudy){return useStudyAdmission<Native>(p,s);}
export function WaveAdmission({check}:{check:ReturnType<typeof useWaveAdmission>}){
 const c=check.data;
 if(check.error)return <p role="alert" className="studio-error">{check.error}</p>;
 if(!c)return check.checking?<p role="status">Checking the optical bench and sampling…</p>:null;
 const g=c.geometry.domain;
 return <p aria-label="Scalar optical bench admission">{c.points_x} × {c.points_y} transverse samples · {c.points_x*c.padding_factor} × {c.points_y*c.padding_factor} padded · {c.distances_um.length} planes · pitches {Number((g.x/c.points_x).toPrecision(6))}, {Number((g.y/c.points_y).toPrecision(6))} µm. The source plane is at scene z = {-g.z/2} µm.</p>;
}

const fields=[['wavelength','Vacuum wavelength (µm)'],['index','Medium index'],['nx','Samples along x'],['ny','Samples along y'],['pad','Padding factor']] as const;
export function ProjectScalarWave({project,study,onApply,bindings}:{project:Project;study?:ScalarWaveStudy;bindings?:{distances_um?:number[];waist_um?:number};onApply:(s:ScalarWaveStudy)=>void}){
 const s=study?.settings;
 const [id]=useState(()=>study?.id??crypto.randomUUID()),[name,setName]=useState(study?.name??'Scalar wave propagation');
 const [target,setTarget]=useState<''|'cpu'|'gpu'>(s?.device??''),[retry,setRetry]=useState(0);
 const [source,setSource]=useState<Settings['source_type']>(s?.source_type??'gaussian');
 const [aperture,setAperture]=useState<Settings['aperture']>(s?.aperture??'none');
 const [lens,setLens]=useState(s?.focal_length_um!=null);
 const [waveError,setWaveError]=useState(!!s?.aberration);
 const useAberration=waveError&&source==='uniform'&&aperture==='circle'&&lens;
 const [v,setV]=useState({wavelength:String(s?.wavelength_um??.6328),index:String(s?.medium_index??1),nx:String(s?.points_x??128),
   ny:String(s?.points_y??128),pad:String(s?.padding_factor??2),waist:String(s?.waist_um??bindings?.waist_um??3),width:String(s?.aperture_width_um??12),
   rms:String(s?.aberration?.rms_waves??.10),axis:String(s?.aberration?.axis_deg??25),height:String(s?.aperture_height_um??16),focal:String(s?.focal_length_um??80),planes:(s?.distances_um??bindings?.distances_um??[0,20,45,90]).join(', ')});
 const targetState=useModeTarget(!!target,retry,'/api/wave-optics/target?device='+target);
 function set(key:keyof typeof v,val:string){setV(old=>({...old,[key]:val}));}
 function input(key:keyof typeof v,title:string){return <label key={key}>{title}<input type="number" step="any" value={v[key]} onChange={e=>set(key,e.target.value)}/></label>;}
 function preset(kind:'gaussian'|'circle'|'slit'|'astigmatism'){
   setWaveError(kind==='astigmatism');
   if(kind==='astigmatism')kind='circle';
   setSource(kind==='gaussian'?'gaussian':'uniform');setAperture(kind==='gaussian'?'none':kind);setLens(kind!=='gaussian');
   setV(old=>({...old,waist:'3',rms:'0.10',axis:'25',width:kind==='slit'?'8':'12',height:'16',focal:'80',nx:kind==='gaussian'?'128':'192',
        ny:kind==='gaussian'?'128':'192',pad:kind==='gaussian'?'2':'3',planes:kind==='gaussian'?'0, 20, 45, 90':'0, 40, 80'}));
 }
 const draft=useMemo<ScalarWaveStudy|undefined>(()=>{
   const distances=v.planes.trim().split(/[\s,]+/).map(Number);
   if(!target||!name.trim()||!v.planes.trim()||!distances.every(Number.isFinite))return;
   const required=[v.wavelength,v.index,v.nx,v.ny,v.pad,...(source==='gaussian'?[v.waist]:[]),...(aperture==='none'?[]:[v.width]),
                   ...(aperture==='slit'?[v.height]:[]),...(lens?[v.focal]:[]),...(useAberration?[v.rms,v.axis]:[])];
   if(required.some(x=>!x.trim()||!Number.isFinite(Number(x))))return;
   return {id,name:name.trim(),settings:{schema_version:13,study_type:'scalar-angular-spectrum',solver:'angular-spectrum',device:target,
      wavelength_um:Number(v.wavelength),medium_index:Number(v.index),points_x:Number(v.nx),points_y:Number(v.ny),padding_factor:Number(v.pad),
      distances_um:distances,source_type:source,waist_um:source==='gaussian'?Number(v.waist):null,aperture,
      aperture_width_um:aperture==='none'?null:Number(v.width),aperture_height_um:aperture==='slit'?Number(v.height):null,
      focal_length_um:lens?Number(v.focal):null,...(useAberration?{aberration:{kind:'primary-astigmatism' as const,rms_waves:Number(v.rms),axis_deg:Number(v.axis)}}:{})}};
 },[target,id,name,v,source,aperture,lens,useAberration]);
 const check=useWaveAdmission(project,draft);
 return <form onSubmit={e=>{e.preventDefault();if(draft&&check.data&&targetState?.available)onApply(draft);}}>
   <div className="studio-tools"><button type="button" onClick={()=>preset('gaussian')}>Gaussian beam</button><button type="button" onClick={()=>preset('circle')}>Circular pupil focus</button><button type="button" onClick={()=>preset('slit')}>Finite slit focus</button><button type="button" onClick={()=>preset('astigmatism')}>Astigmatic circular pupil</button></div>
   <label>Study name<input maxLength={120} value={name} onChange={e=>setName(e.target.value)}/></label>
   <label>Execution target<select value={target} onChange={e=>setTarget(e.target.value as typeof target)}>
     <option value="">Choose execution target…</option><option value="cpu">NumPy FFT · CPU</option><option value="gpu">JAX FFT · NVIDIA GPU</option></select></label>
   {targetState&&!targetState.available&&<p role="alert">{targetState.reason} <button type="button" onClick={()=>setRetry(x=>x+1)}>Check this target again</button></p>}
   <div className="field-grid">{fields.map(([key,title])=>input(key,title))}</div>
   <label>Illumination<select value={source} onChange={e=>setSource(e.target.value as Settings['source_type'])}><option value="gaussian">Gaussian waist</option><option value="uniform">Uniform within pupil</option></select></label>
   {source==='gaussian'&&input('waist','Gaussian 1/e field radius (µm)')}
   <label>Ideal amplitude pupil<select value={aperture} onChange={e=>setAperture(e.target.value as Settings['aperture'])}><option value="none">Open</option><option value="circle">Circular</option><option value="slit">Finite rectangular slit</option></select></label>
   {aperture!=='none'&&input('width',aperture==='circle'?'Pupil diameter (µm)':'Slit width x (µm)')}{aperture==='slit'&&input('height','Slit height y (µm)')}
   <label><span><input type="checkbox" checked={lens} onChange={e=>setLens(e.target.checked)}/> Apply a thin focusing lens at the source</span></label>
   {lens&&input('focal','Lens focal length (µm)')}
   {source==='uniform'&&aperture==='circle'&&lens&&<fieldset><legend>Wavefront error</legend>
     <label><span><input type="checkbox" checked={waveError} onChange={e=>setWaveError(e.target.checked)}/> Apply primary astigmatism</span></label>
     {useAberration&&<><div className="field-grid">{input('rms','Signed RMS coefficient (waves)')}{input('axis','Astigmatism axis (degrees)')}</div>
       <p>One wave is one vacuum wavelength of optical path. The positive axis rotates from +x toward +y. Include the focal distance to compare against the matched ideal pupil.</p></>}
   </fieldset>}
   <label>Propagation distances (µm)<input value={v.planes} onChange={e=>set('planes',e.target.value)}/></label>
   <p className="studio-muted">Distances start at zero. The scene sets the physical transverse window and available propagation length. Use the aperture controls for ideal thin optics.</p>
   <WaveAdmission check={check}/>
   <button className="studio-action primary" disabled={!draft||!check.data||!targetState?.available}>{study?'Save study changes':'Add study'}</button>
 </form>;
}
