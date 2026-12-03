import {useState} from 'react';

type Cut = {
  incoming:string; outgoing:string; x_um:number; z_um:number; y_um:number[]; port_center_y_um:number;
  Ey_relative:[number,number][][]; archive_sha256:string;
};
export type PortCuts = {
  wavelength_um:number[]; rows:Cut[]; common_reference_peak:number[]; resolution:number;
};

export function HierarchyPortField({cuts,input,output}:{cuts:PortCuts;input:string;output:string}) {
  const [band,setBand]=useState(1);
  const [fraction,setFraction]=useState(.5);
  const row=cuts.rows.find(r=>r.incoming===input&&r.outgoing===output);
  if(!row)return null;
  const samples=row.Ey_relative[band],ys=row.y_um;
  const index=Math.round(fraction*(ys.length-1));
  const peak=Math.max(1,...cuts.rows.flatMap(r=>r.Ey_relative[band].flat().map(Math.abs)));
  const limit=Math.ceil(peak*4)/4;
  const left=52,right=490,top=18,bottom=145;
  const x=(y:number)=>left+(y-ys[0])*(right-left)/(ys[ys.length-1]-ys[0]);
  const v=(value:number)=>bottom-(value+limit)/(2*limit)*(bottom-top);
  const line=(part:number)=>samples.map((pair,i)=>x(ys[i])+','+v(pair[part])).join(' ');
  const y=ys[index],field=samples[index];
  return <section aria-label="Measured transverse port field">
    <h4>Transverse electric field</h4>
    <label>Field wavelength
      <select value={band} onChange={e=>setBand(Number(e.target.value))}>{cuts.wavelength_um.map((wave,i)=>
        <option key={wave} value={i}>{wave.toFixed(6)} µm</option>)}</select>
    </label>
    <p>Total E<sub>y</sub> at x = {row.x_um.toFixed(2)} µm, z = {row.z_um.toFixed(5)} µm. All ports use the same straight-reference amplitude scale at each wavelength.</p>
    <svg role="img" aria-label="Real and imaginary transverse electric field across the receiving port" viewBox="0 0 515 183" style={{width:'100%',maxWidth:'42rem',height:'auto'}}>
      <rect x={x(row.port_center_y_um-.25)} y={top} width={x(row.port_center_y_um+.25)-x(row.port_center_y_um-.25)} height={bottom-top} fill="currentColor" opacity=".07"/>
      <path d={'M'+left+' '+top+'V'+bottom+'H'+right+'M'+left+' '+v(0)+'H'+right} stroke="currentColor" fill="none" opacity=".5"/>
      <g fill="currentColor" fontSize="12">{[-limit,0,limit].map(n=><text key={n} x={left-5} y={v(n)+4} textAnchor="end">{n}</text>)}
        {[ys[0],row.port_center_y_um,ys[ys.length-1]].map(n=><text key={n} x={x(n)} y={bottom+18} textAnchor="middle">{n.toFixed(2)}</text>)}
        <text x={(left+right)/2} y="180" textAnchor="middle">Transverse position y (µm)</text></g>
      <polyline data-field-curve="real" points={line(0)} fill="none" stroke="#2794c9" strokeWidth="2"/>
      <polyline data-field-curve="imaginary" points={line(1)} fill="none" stroke="#c76721" strokeWidth="2" strokeDasharray="5 3"/>
      <line x1={x(y)} x2={x(y)} y1={top} y2={bottom} stroke="currentColor" opacity=".55" strokeDasharray="2 4"/>
      <circle cx={x(y)} cy={v(field[0])} r="3.2" fill="#2794c9"/>
      <circle cx={x(y)} cy={v(field[1])} r="3.2" fill="#c76721"/>
    </svg>
    <p>Solid blue shows the real field. Dashed orange shows the imaginary field. Shading marks the silicon core.</p>
    <label>Inspect field sample
      <input type="range" min="0" max={ys.length-1} step="1" value={index} onChange={e=>setFraction(Number(e.target.value)/(ys.length-1))}/>
    </label>
    <output data-port-field-sample>y {y.toFixed(5)} µm · Re {field[0].toPrecision(6)} · Im {field[1].toPrecision(6)}</output>
  </section>;
}
