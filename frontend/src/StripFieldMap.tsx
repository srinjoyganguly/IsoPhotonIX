import {useEffect,useMemo,useRef,useState} from 'react';
import {StripLineCut} from './StripLineCut';
import {fieldBounds,fieldColor,paletteFor} from './fieldPalette';
import type {StripFieldResult} from './StripVectorModes';

const display=(n:number)=>Number(n.toPrecision(6)).toString();
function unitFor(q:string){
  if(q.endsWith('_phase'))return 'rad';
  if(q==='epsilon')return 'dimensionless';
  if(q==='power_x')return 'normalized power/µm²';
  return 'unit-forward-power normalization';
}
function savedScale(key:string){
  try{const v=localStorage.getItem(key);return v!==null&&Number.isFinite(Number(v))&&Number(v)>0?v:'';}
  catch{return '';}
}
export function StripFieldMap({data,label,job}:{data:StripFieldResult;label:string;job:string}){
  const canvas=useRef<HTMLCanvasElement>(null),[outline,setOutline]=useState(false);
  const [iy,setY]=useState(Math.floor(data.y_um.length/2)),[iz,setZ]=useState(Math.floor(data.z_um.length/2));
  const nx=data.y_um.length,nz=data.z_um.length,y=Math.min(iy,nx-1),z=Math.min(iz,nz-1);
  const kind=paletteFor(data.quantity),key='isophotonix.strip.scale.'+data.quantity;
  const [initial]=useState(()=>savedScale(key)),[fixed,setFixed]=useState(initial!==''),[input,setInput]=useState(initial);
  const limit=Number(input),valid=!fixed||Number.isFinite(limit)&&limit>0;
  const [lo,hi]=fieldBounds(kind,data.native_min,data.native_max,fixed&&valid?limit:undefined);
  const colors=useMemo(()=>Array.from({length:257},(_,i)=>fieldColor(kind,i/256)),[kind]);
  const swatches=colors.filter((_,i)=>i%8===0).map(c=>'rgb('+c.join(' ')+')');
  function save(value:string){
    try{if(value==='')localStorage.removeItem(key);else localStorage.setItem(key,value);}catch{/* The display still works for this visit. */}
  }
  useEffect(()=>{
    const ctx=canvas.current?.getContext('2d');if(!ctx)return;
    if(!valid){ctx.clearRect(0,0,nx,nz);return;}
    const image=ctx.createImageData(nx,nz);
    for(let j=0;j<nz;j++)for(let i=0;i<nx;i++){
      const v=data.field[j][i],k=4*((nz-1-j)*nx+i);
      const rgb=v===null?[48,48,48]:colors[Math.max(0,Math.min(256,Math.round((v-lo)/(hi-lo)*256)))];
      image.data[k]=rgb[0];image.data[k+1]=rgb[1];image.data[k+2]=rgb[2];image.data[k+3]=255;
    }
    ctx.putImageData(image,0,0);
  },[data,nx,nz,valid,lo,hi,colors]);
  const sample=data.field[z][y],unit=unitFor(data.quantity);
  const object=data.metadata.config.geometry.objects.find(o=>o.id===data.metadata.config.core_object_id)!;
  const dx=data.y_um[1]-data.y_um[0],dz=data.z_um[1]-data.z_um[0];
  const boxStyle={left:100*((-object.size.y/2-data.y_um[0])/dx+.5)/nx+'%',
    top:100*(1-((object.size.z/2-data.z_um[0])/dz+.5)/nz)+'%',
    width:100*object.size.y/(dx*nx)+'%',height:100*object.size.z/(dz*nz)+'%'};
  return <figure className="strip-mode-map"><figcaption>{label} · {unit}</figcaption>
    <div className="strip-map-frame"><canvas ref={canvas} width={nx} height={nz} role="img" aria-label={'Measured transverse '+label}
      style={{aspectRatio:String(data.metadata.config.geometry.domain.y/data.metadata.config.geometry.domain.z)}}
      onPointerDown={e=>{const r=e.currentTarget.getBoundingClientRect();setY(Math.max(0,Math.min(nx-1,Math.floor((e.clientX-r.left)/r.width*nx))));setZ(Math.max(0,Math.min(nz-1,nz-1-Math.floor((e.clientY-r.top)/r.height*nz))));}}/>
    {outline&&<span aria-hidden="true" className="strip-core-outline" style={boxStyle}/>}</div>
    <label><input type="checkbox" checked={outline} onChange={e=>setOutline(e.target.checked)}/> Show designed core boundary</label>
    <p>y increases to the right. z increases upward. Display stride y × z · {data.display_stride.join(' × ')}.</p>
    {valid&&<div aria-label="Field colour scale" className="strip-mode-legend">
      <div style={{background:'linear-gradient(to right,'+swatches.join(',')+')'}}/>
      <div><span>{display(lo)}</span><span>{display((lo+hi)/2)}</span><span>{display(hi)}</span></div>
    </div>}
    {kind!=='cyclic'&&<div className="field-grid"><label>Colour scale<select value={fixed?'fixed':'native'} onChange={e=>{
      const next=e.target.value==='fixed';setFixed(next);if(next){const v=String(Math.max(Math.abs(data.native_min??0),Math.abs(data.native_max??0))||1);setInput(v);save(v);}else save('');
    }}><option value="native">Native range</option><option value="fixed">Fixed across runs</option></select></label>
    {fixed&&<label>Scale maximum<input type="number" min="0" step="any" value={input} onChange={e=>{
      setInput(e.target.value);const n=Number(e.target.value);if(Number.isFinite(n)&&n>0)save(e.target.value);
    }}/></label>}</div>}
    {!valid&&<p role="alert">Enter a positive finite scale maximum.</p>}
    {fixed&&valid&&kind!=='cyclic'&&<p>Values outside the scale use its endpoint colours. The numerical cursor retains the measured value.</p>}
    {data.phase_support&&<p>Grey marks amplitudes at or below {display(data.phase_support.relative_amplitude_floor)} of the peak vector magnitude. {data.phase_support.resolved_nodes.toLocaleString()} of {data.phase_support.total_nodes.toLocaleString()} native nodes resolve phase. The dominant electric component at its peak defines zero phase.</p>}
    <div className="field-grid"><label>y sample<input type="range" min={0} max={nx-1} value={y} onChange={e=>setY(Number(e.target.value))}/></label>
    <label>z sample<input type="range" min={0} max={nz-1} value={z} onChange={e=>setZ(Number(e.target.value))}/></label></div>
    <output aria-label="Physical field sample" data-value={sample??'unresolved'}>y {display(data.y_um[y])} µm · z {display(data.z_um[z])} µm · {sample===null?'Phase unresolved':display(sample)+' · '+unit}</output>
    <p>Native range {data.native_min===null||data.native_max===null?'unresolved':display(data.native_min)+' to '+display(data.native_max)}.</p>
    <StripLineCut job={job} quantity={data.quantity} y={data.y_um[y]} z={data.z_um[z]}/>
  </figure>;
}
