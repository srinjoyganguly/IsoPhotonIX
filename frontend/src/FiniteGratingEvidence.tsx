import { useMemo, useState } from 'react';
import { CalibrationField, type FieldPlane } from './CalibrationField';

type FieldCrop = Omit<FieldPlane,'values'|'description'> & {
  source_arrays_sha256:string;source_array:string;dx_um:number;dz_um:number;sample_y_um:number;units:string;payload:string;
};

type Comparison = {
  wavelength_um:number[]; local_power:number[]; vendor_power:number[]; delta_pp:number[];
  valid_bins:boolean[]; vendor_power_pass:boolean[]; mean_abs_pp:number;
  cells:number; steps:number[]; cuda_seconds:number[]; crop_pass:boolean[];
  mesh_pair:null|{coarse:number;power_pass:boolean[];reflection_pass:(boolean|null)[];guide_phase_pass:(boolean|null)[]};
  vendor_guide_increment_rms_rad:number|null; field_crop?:FieldCrop|null;
};

export type FiniteGratingRoute = {
  geometry:string; domain:string; material:string; resolution:number; arrays_sha256:string; measured:Comparison;
};

function counted(entries:(boolean|null)[]) {
  const qualified=entries.filter(x=>x!==null);
  return qualified.length ? `${qualified.filter(Boolean).length}/${qualified.length}` : 'unresolved';
}

const sources = {
  tidy3d:{name:'Tidy3D',device:'Straight grating',url:'https://www.flexcompute.com/tidy3d/examples/notebooks/GratingCoupler/'},
  lumerical:{name:'Ansys Lumerical',device:'Curved grating',url:'https://optics.ansys.com/hc/en-us/articles/360042305334-Grating-coupler'},
};

function RecordedGratingField({crop}:{crop:FieldCrop}) {
  const field=useMemo(()=>{
    const bytes=Uint8Array.from(atob(crop.payload),ch=>ch.charCodeAt(0));
    const view=new DataView(bytes.buffer);
    const nx=crop.horizontal_um.length;
    if(bytes.length!==4*nx*crop.vertical_um.length) throw new Error('Incomplete measured grating field.');
    const values=crop.vertical_um.map((_,j)=>crop.horizontal_um.map((_,i)=>view.getFloat32(4*(j*nx+i),true)));
    return {...crop,values,description:`Signed real Ey on the illuminated teeth at y = ${crop.sample_y_um} µm. Sample spacing is ${(1000*crop.dx_um).toFixed(2)} nm in x and ${(1000*crop.dz_um).toFixed(2)} nm in z. Field amplitudes use ${crop.units}.`};
  },[crop]);
  return <details className="fiber-field"><summary>Inspect measured Ey field</summary>
    <CalibrationField field={field}/>
    <p>Source archive SHA-256 <code>{crop.source_arrays_sha256}</code></p>
  </details>;
}

export function FiniteGratingEvidence({routes,onConfigure}:{routes:FiniteGratingRoute[];onConfigure:(r:FiniteGratingRoute)=>void}) {
  const [selected,setSelected]=useState('');
  if (!routes.length) return null;
  const route=routes.find(r=>r.arrays_sha256===selected) || routes[0];
  const data=route.measured, pair=data.mesh_pair;
  const source=sources[route.geometry as keyof typeof sources];
  const label=(r:FiniteGratingRoute)=>`${sources[r.geometry as keyof typeof sources].device} · ${r.resolution} cells/µm · ${r.material==='residual-depth-only'?'residual film control':'direct material integration'}`;
  return <section aria-label="Measured finite grating comparison">
    <h3>Finite-grating power comparison</h3>
    <label>Recorded grating <select value={route.arrays_sha256} onChange={e=>setSelected(e.target.value)}>
      {routes.map(r=><option key={r.arrays_sha256} value={r.arrays_sha256}>{label(r)}</option>)}
    </select></label>
    <p>{source.name} and IsoPhotonIX measure coupling into the fundamental guide mode. {counted(data.vendor_power_pass)} samples agree within ±2 percentage points. The mean absolute difference is {data.mean_abs_pp.toFixed(2)} points.</p>
    <table className="fiber-evidence-table">
      <caption>Incident power coupled into the guide</caption>
      <thead><tr><th scope="col">λ (nm)</th><th scope="col">Local</th><th scope="col">{source.name}</th><th scope="col">Difference (pp)</th></tr></thead>
      <tbody>{data.wavelength_um.map((w,i)=><tr key={w}>
        <th scope="row">{Math.round(1000*w)}</th><td>{data.valid_bins[i]?(100*data.local_power[i]).toFixed(2)+'%':'Unresolved'}</td>
        <td>{(100*data.vendor_power[i]).toFixed(2)}%</td><td>{data.valid_bins[i]?(data.delta_pp[i]>0?'+':'')+data.delta_pp[i].toFixed(2):'—'}</td>
      </tr>)}</tbody>
    </table>
    {pair&&<p>From {pair.coarse} to {route.resolution} cells/µm, {counted(pair.power_pass)} power differences met 1 pp, {counted(pair.reflection_pass)} complex return differences met 0.005 and {counted(pair.guide_phase_pass)} guide phases met 0.10 rad.</p>}
    <p>{data.vendor_guide_increment_rms_rad===null?'Tidy3D publishes a guide-power figure with ±0.08 dB digitization uncertainty here. External phase and reflection are unavailable.':
      `The RMS difference between successive guide-phase increments is ${data.vendor_guide_increment_rms_rad.toFixed(3)} rad. The filed Ansys fiber mode is flagged unverified, so its absolute phase is unresolved.`} <a href={source.url} target="_blank" rel="noreferrer">Published {source.name} example</a></p>
    <p>{data.cells.toLocaleString()} cells · {data.steps.map(n=>n.toLocaleString()).join(' + ')} reference and device steps · {data.cuda_seconds.map(n=>n.toFixed(2)).join(' + ')} elapsed CUDA seconds. Aperture checks passed at {counted(data.crop_pass)} wavelengths.</p>
    {data.field_crop&&<RecordedGratingField key={route.arrays_sha256} crop={data.field_crop}/>}
    <button type="button" className="button secondary compact" onClick={()=>onConfigure(route)}>Use these grating settings</button>
  </section>;
}
