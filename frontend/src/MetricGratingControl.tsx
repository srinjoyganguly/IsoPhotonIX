import { useState } from 'react';
import { request } from './api';
import { NonuniformStripField } from './NonuniformStripField';
import { VendorMetricGratings } from './VendorMetricGratings';

type Complex = { real:number[]; imag:number[] };
type Stage = { raw_sha256:string;cells:number; steps:number; synchronized_step_seconds:number; bitwise_equal_arrays:number; upper_z_colocated_um:number;output_x_lower_edge_um:number };
type Evidence = {
  compact:{wavelength_um:number[];guide_power:number[];s11:Complex;s21:Complex;role:{reference:Stage;device:Stage}};
  focusing:{quadrature:{nm:number;max_absolute_area_fraction_error:number}[];nominal_radial_periods:number;centerline_periods_inside_filed_nonabsorbing_domain:number};
};

function complex(value:Complex,i:number){
  const re=value.real[i],im=value.imag[i];
  return `${re.toFixed(4)} ${im<0?'−':'+'} ${Math.abs(im).toFixed(4)}i`;
}

export function MetricGratingControl(){
  const [data,setData]=useState<Evidence|null>(null);
  const [error,setError]=useState('');
  const [loading,setLoading]=useState(false);
  async function load(){
    if(data||loading)return;
    setLoading(true);setError('');
    try{setData(await request<Evidence>('/api/benchmarks/metric-gratings'));}
    catch(reason){setError(reason instanceof Error?reason.message:String(reason));}
    finally{setLoading(false);}
  }
  return <details className="fiber-field" onToggle={e=>{if(e.currentTarget.open)void load();}}>
    <summary>Inspect nonuniform mesh controls</summary>
    {loading&&<p role="status">Loading physical measurements…</p>}
    {error&&<p role="alert">{error} <button type="button" onClick={()=>void load()}>Retry</button></p>}
    {data&&<>
      <h4>Eight-tooth straight grating</h4>
      <p>FDTDX 0.6.3 on local CPU. The finite-width control has a 3 µm taper and a 40 nm local interface mesh. The published Tidy3D design has twenty teeth and a 50 µm taper.</p>
      <p>{data.compact.role.device.cells.toLocaleString()} cells. The reference ran {data.compact.role.reference.steps.toLocaleString()} steps in {data.compact.role.reference.synchronized_step_seconds.toFixed(1)} s and the device ran {data.compact.role.device.steps.toLocaleString()} steps in {data.compact.role.device.synchronized_step_seconds.toFixed(1)} s.</p>
      <p>Signed return at z = {data.compact.role.device.upper_z_colocated_um.toFixed(3)} µm and guide transmission at x = {data.compact.role.device.output_x_lower_edge_um.toFixed(3)} µm. The independent strip receiver uses a positive central Ey.</p>
      <div className="table-scroll"><table aria-label="Compact rectilinear grating measurements">
        <thead><tr><th>λ (nm)</th><th>Guide power</th><th>S11</th><th>S21</th></tr></thead>
        <tbody>{data.compact.wavelength_um.map((w,i)=><tr key={w}><th>{Math.round(1000*w)}</th><td>{(100*data.compact.guide_power[i]).toFixed(3)}%</td><td>{complex(data.compact.s11,i)}</td><td>{complex(data.compact.s21,i)}</td></tr>)}</tbody>
      </table></div>
      <p>Independent Python and notebook runs reproduced all {data.compact.role.reference.bitwise_equal_arrays+data.compact.role.device.bitwise_equal_arrays} native arrays bit for bit.</p>
      <NonuniformStripField/>
      <a className="button secondary compact" href="/api/benchmarks/metric-gratings/compact-40/replay.zip" download>Download compact Python and notebook</a>
      <h4>Curved Ansys geometry</h4>
      <p>The focusing device uses a tilted step-index fiber and {data.focusing.nominal_radial_periods} nominal radial periods. The filed nonabsorbing simulation region contains {data.focusing.centerline_periods_inside_filed_nonabsorbing_domain.toFixed(2)} centerline periods. Independent integration checked the silicon areas at {data.focusing.quadrature.map(row=>row.nm).join(' and ')} nm. The recorded Ansys power and signed phase comparisons remain in the grating selector above.</p>
      <VendorMetricGratings/>
    </>}
  </details>;
}
