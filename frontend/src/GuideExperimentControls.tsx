import {useEffect,useRef,useState} from 'react';

type Source = {
  kind:'guided-mode'|'electric-dipole'; x_um:number; y_um:number; z_um:number; amplitude:number;
  band?:number|null; direction?:1|-1|null; component?:'Ex'|'Ey'|'Ez'|null;
};
type Boundary='pml'|'periodic';
export type GuidePoint={x_um:number;y_um:number;z_um:number};
export type GuideExperiment={field_probes_um?:GuidePoint[];sources:Source[];monitor_x_um:number[];bands:number[];y_boundary:Boundary;z_boundary:Boundary};
const launch=(kind:Source['kind'],x:number):Source=>({
  kind,x_um:x,y_um:0,z_um:0,amplitude:1,...(kind==='guided-mode'?{band:1,direction:1 as const}:{component:'Ey' as const}),
});
export const basicExperiment=():GuideExperiment=>({
  sources:[launch('guided-mode',-2)],monitor_x_um:[-.5,.5],bands:[1],y_boundary:'pml',z_boundary:'pml',
});

function Numbers({label,values,change}:{label:string;values:number[];change:(v:number[])=>void}){
  const [text,setText]=useState(values.join(', '));
  useEffect(()=>{
    const represented=text.split(',').map(p=>p.trim()===''?NaN:Number(p));
    if(values.length!==represented.length||values.some((v,i)=>!Object.is(v,represented[i])))setText(values.join(', '));
  },[values,text]);
  return <label>{label}<input value={text} onChange={e=>{
    const value=e.target.value;setText(value);const pieces=value.split(',');
    change(pieces.map(p=>p.trim()===''?NaN:Number(p)));
  }}/></label>;
}
export function GuidePointControls({probes,updateProbes}:{probes:GuidePoint[];updateProbes:(v:GuidePoint[])=>void}){
  return <fieldset><legend>3D field probes</legend>
    {probes.map((point,i)=><fieldset key={i}><legend>Field probe {i+1}</legend><div className="field-grid">
      {(['x_um','y_um','z_um'] as const).map(k=><label key={k}>Probe {i+1} {k[0].toUpperCase()} (µm)
        <input type="number" required step="any" value={Number.isFinite(point[k])?point[k]:''} onChange={e=>
          updateProbes(probes.map((old,j)=>j===i?{...old,[k]:e.target.valueAsNumber}:old))}/></label>)}</div>
      <button type="button" className="studio-action" onClick={()=>updateProbes(probes.filter((_,j)=>j!==i))}>Remove field probe {i+1}</button>
    </fieldset>)}
    {probes.length<4&&<button type="button" className="studio-action" onClick={()=>updateProbes([...probes,{x_um:0,y_um:0,z_um:0}])}>Add field probe</button>}
  </fieldset>;
}
export function GuideExperimentControls({value,onChange}:{value:GuideExperiment;onChange:(v:GuideExperiment)=>void}){
  const sources=value.sources;
  const probes=value.field_probes_um??[];
  const updateProbes=(field_probes_um:GuidePoint[])=>onChange({...value,field_probes_um});
  const replace=(i:number,s:Source)=>onChange({...value,sources:sources.map((old,j)=>j===i?s:old)});
  return <fieldset><legend>Sources and modal receivers</legend>
    {sources.map((s,i)=><fieldset key={i}><legend>Source {i+1}</legend>
      <label>Excitation<select value={s.kind} onChange={e=>replace(i,launch(e.target.value as Source['kind'],s.x_um))}>
        <option value="guided-mode">Guided mode</option><option value="electric-dipole">Electric dipole</option>
      </select></label>
      <div className="field-grid">{(s.kind==='electric-dipole'?['x_um','y_um','z_um'] as const:['x_um'] as const).map(k=>
        <label key={k}>{k[0].toUpperCase()} (µm)<input type="number" step="any" required value={Number.isFinite(s[k])?s[k]:''}
          onChange={e=>replace(i,{...s,[k]:e.target.valueAsNumber})}/></label>)}
        <label>Signed amplitude<input type="number" required step="any" min="-10" max="10" value={Number.isFinite(s.amplitude)?s.amplitude:''}
          onChange={e=>replace(i,{...s,amplitude:e.target.valueAsNumber})}/></label></div>
      {s.kind==='guided-mode'?<div className="field-grid"><label>Mode band<select value={s.band??1}
        onChange={e=>replace(i,{...s,band:Number(e.target.value)})}>{[1,2,3,4].map(n=><option key={n}>{n}</option>)}</select></label>
        <label>Propagation<select value={s.direction??1} onChange={e=>replace(i,{...s,direction:Number(e.target.value) as 1|-1})}>
          <option value="1">+X</option><option value="-1">−X</option></select></label></div>
        :<label>Electric component<select value={s.component??'Ey'} onChange={e=>replace(i,{...s,component:e.target.value as Source['component']})}>
          {['Ex','Ey','Ez'].map(k=><option key={k}>{k}</option>)}</select></label>}
      {sources.length>1&&<button type="button" className="studio-action" onClick={()=>onChange({...value,sources:sources.filter((_,j)=>j!==i)})}>Remove source {i+1}</button>}
    </fieldset>)}
    {sources.length<4&&<button type="button" className="studio-action" onClick={()=>onChange({...value,sources:[...sources,launch('electric-dipole',-1.5)]})}>Add source</button>}
    <Numbers label="Monitor X positions (µm, comma-separated)" values={value.monitor_x_um} change={v=>onChange({...value,monitor_x_um:v})}/>
    <GuidePointControls probes={probes} updateProbes={updateProbes}/>
    <Numbers label="Measured bands (1–4, comma-separated)" values={value.bands} change={v=>onChange({...value,bands:v})}/>
    <div className="field-grid">{(['y_boundary','z_boundary'] as const).map(k=><label key={k}>{k[0].toUpperCase()} boundaries
      <select value={value[k]} onChange={e=>onChange({...value,[k]:e.target.value as Boundary})}>
        <option value="pml">Absorbing PML</option><option value="periodic">Periodic, zero Bloch phase</option></select></label>)}</div>
  </fieldset>;
}
type Mode={band:number;distinct_within_requested_bands:boolean;branches:{sign:number;neff:number;real:number;imag:number;power:number}[]};
export function GuidePortResults({data}:{data:unknown}){
  if(!Array.isArray(data)||!data.length)return null;
  const format=(v:number)=>Number.isFinite(v)?v.toPrecision(4):'—';
  return <section><h3>Directional modal powers</h3>
    {(data as {x_um:number;total_flux:number;selected_signed_modal_flux:number;modes:Mode[]}[]).map(p=><details key={p.x_um} open>
      <summary>X = {p.x_um} µm · net flux {format(p.total_flux)}</summary>
      <table><thead><tr><th>Band</th><th>Direction</th><th>Index</th><th>Amplitude (real, imag)</th><th>Power</th></tr></thead>
        <tbody>{p.modes.flatMap(m=>m.branches.map(b=><tr key={m.band+'-'+b.sign}><td>{m.band}{m.distinct_within_requested_bands?'':' (degenerate)'}</td>
          <td>{b.sign>0?'+X':'−X'}</td><td>{format(b.neff)}</td><td>{format(b.real)}, {format(b.imag)}</td><td>{format(b.power)}</td></tr>))}</tbody></table>
      <p>Net power in selected modes {format(p.selected_signed_modal_flux)}.</p></details>)}
    <p>Coefficients use the applied source amplitude. The results archive includes the complex tangential E and H fields at each receiver.</p>
  </section>;
}

type PointRow={position_um:number[];spectral_poynting_real?:number[];spectral_poynting_imag?:number[];spectral_poynting_relative_residual?:number|null;native_frequency_real:number[];native_frequency_imag:number[];peak_magnitude:number[];
  dft_vector_relative_residual:number|null;dft_check_qualified:boolean;preview_min:number[][];preview_max:number[][]};
const pointComponents=['Ex','Ey','Ez','Hx','Hy','Hz'];
const valueText=(x:number|null)=>x==null?'—':x.toPrecision(4);

function ProbeCard({point,bins,index}:{point:PointRow;bins:number[][];index:number}){
  const [component,setComponent]=useState(1);
  const canvas=useRef<HTMLCanvasElement>(null);
  const mins=point.preview_min[component],maxes=point.preview_max[component];
  const peak=Math.max(...maxes.map(Math.abs),...mins.map(Math.abs));
  const last=bins[bins.length-1][1];
  useEffect(()=>{
    const context=canvas.current?.getContext('2d');
    if(!context)return;
    const width=640,height=152,mid=height/2;
    context.clearRect(0,0,width,height);
    context.strokeStyle='#8094a8';context.beginPath();context.moveTo(0,mid);context.lineTo(width,mid);context.stroke();
    const y=(v:number)=>mid-v/(peak||1)*(mid-5);
    context.strokeStyle='#147b91';context.lineWidth=1.5;context.beginPath();
    for(let i=0;i<bins.length;i++){
      const x=width*(bins[i][0]+bins[i][1])/(2*(last||1));
      context.moveTo(x,y(mins[i]));context.lineTo(x,y(maxes[i]));
    }
    context.stroke();
  },[bins,mins,maxes,peak,last]);
  return <details open><summary>Field probe {index+1} · ({point.position_um.join(', ')}) µm</summary>
    <label>Trace component<select value={component} onChange={e=>setComponent(Number(e.target.value))}>
      {pointComponents.map((name,i)=><option key={name} value={i}>{name}</option>)}</select></label>
    <canvas ref={canvas} width={640} height={152} style={{width:'100%',maxWidth:640,height:152}}
      aria-label={'Measured '+pointComponents[component]+' signed time envelope'} role="img"/>
    <p>Signed real field range in {bins.length} time bins · 0–{valueText(last)} fs · vertical scale ±{valueText(peak)}</p>
    <table><thead><tr><th>Field</th><th>Peak |field|</th><th>DFT real</th><th>DFT imaginary</th></tr></thead>
      <tbody>{pointComponents.map((name,i)=><tr key={name}><td>{name}</td><td>{valueText(point.peak_magnitude[i])}</td>
        <td>{valueText(point.native_frequency_real[i])}</td><td>{valueText(point.native_frequency_imag[i])}</td></tr>)}</tbody></table>
    {point.spectral_poynting_real&&point.spectral_poynting_imag&&<details><summary>Local spectral energy flow</summary>
      <table><thead><tr><th>Axis</th><th>Real flow</th><th>Imaginary flow</th></tr></thead>
        <tbody>{['X','Y','Z'].map((axis,i)=><tr key={axis}><td>{axis}</td>
          <td>{valueText(point.spectral_poynting_real![i])}</td><td>{valueText(point.spectral_poynting_imag![i])}</td></tr>)}</tbody></table>
      <p>½ E × H* at this point in solver phasor units. The real component gives signed local energy flow.
        Relative difference from the time-trace calculation {valueText(point.spectral_poynting_relative_residual??null)}.</p>
    </details>}
    <p>Independent time-trace DFT comparison {point.dft_check_qualified?'passed':'unresolved'} · relative vector difference {valueText(point.dft_vector_relative_residual)}.</p>
  </details>;
}

export function GuidePointResults({rows,times}:{rows:unknown;times:unknown}){
  if(!Array.isArray(rows)||!rows.length||!Array.isArray(times)||!times.length)return null;
  return <section><h3>Measured point fields</h3>{(rows as PointRow[]).map((point,index)=>
    <ProbeCard key={point.position_um.join(',')} point={point} bins={times as number[][]} index={index}/>)}
    <p>The results archive includes the signed E/H time traces, recorded time coordinates and complex phasors for each probe.</p>
  </section>;
}
