import {useEffect,useState} from 'react';
import {request} from './api';
import {CalibrationField} from './CalibrationField';
import {saveCircuitJson} from './circuitModel';

type Plane={acquisition:{native_shape_xy:number[];source:string;wavelength_um:number;steps:number;maximum_complex_remeasurement_error:number};
  display_stride_xy:number[];x_um:number[];y_um:number[];real:number[][];imaginary:number[][];native_peak:number};

export function HierarchicalField(){
  const [open,setOpen]=useState(false),[plane,setPlane]=useState<Plane>(),[error,setError]=useState('');
  const [quantity,setQuantity]=useState<'real'|'imaginary'|'magnitude'>('real');
  useEffect(()=>{
    if(!open||plane)return;
    let active=true;
    request<Plane>('/api/hierarchy/example/field').then(p=>{if(active)setPlane(p);})
      .catch(e=>{if(active)setError(e.message);});
    return ()=>{active=false;};
  },[open,plane]);
  const values=plane&&(quantity==='magnitude'?plane.real.map((row,j)=>row.map((v,i)=>Math.hypot(v,plane.imaginary[j][i]))):plane[quantity]);
  return <details onToggle={e=>setOpen(e.currentTarget.open)}><summary>Inspect the direct 3D electromagnetic field</summary>
    {open&&(error?<p role="alert">{error}</p>:plane&&values?<section aria-label="Direct mask field">
      <label>Ey display<select value={quantity} onChange={e=>setQuantity(e.target.value as typeof quantity)}>
        <option value="real">Real part</option><option value="imaginary">Imaginary part</option><option value="magnitude">Magnitude</option></select></label>
      <CalibrationField field={{description:'Full two-coupler mask · incident left lower · z = 0 µm',component:'Ey '+quantity,
        horizontal_axis:'x',vertical_axis:'y',horizontal_um:plane.x_um,vertical_um:plane.y_um,values,
        source_shape:plane.acquisition.native_shape_xy,peak_abs:plane.native_peak,wavelength_um:plane.acquisition.wavelength_um}}/>
      <p>The field is divided by the measured forward incident mode amplitude. The display uses every second native x and y sample. All 12 complex port coefficients for this input were remeasured.</p>
      <button className="studio-action" onClick={()=>saveCircuitJson(plane,'measured-circuit-field.json')}>Download complex field samples</button>
    </section>:<p role="status">Reading the native field samples…</p>)}
  </details>;
}
