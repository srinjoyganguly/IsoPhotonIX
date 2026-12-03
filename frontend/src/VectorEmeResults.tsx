import {VectorEmeEvidence} from './VectorEmeEvidence';
import {useEffect,useRef,useState} from 'react';
import {request} from './api';
type Data={x_um:number;y_um:number[];z_um:number[];electric_intensity:number[][];wavelength_um:number[];power_rt:number[][][];
  S_re:number[][][];S_im:number[][][];effective_indices:number[][][][];qualified:boolean;
  status:{wavelength_um:number;gates:Record<string,boolean>;native_continuity_residuals:number[][]}[]};

export function VectorEmeResults({id}:{id:string}){
  const [section,setSection]=useState(0),[channel,setChannel]=useState(0),[fraction,setFraction]=useState(.5);
  const [data,setData]=useState<Data>(),[error,setError]=useState(''),ref=useRef<HTMLCanvasElement>(null);
  useEffect(()=>{let live=true;setError('');
    request<Data>('/api/jobs/'+id+'/vector-eme?section='+section+'&channel='+channel+'&fraction='+fraction)
      .then(d=>{if(live)setData(d);}).catch(e=>{if(live){setError(e.message);setData(undefined);}});return()=>{live=false;};
  },[id,section,channel,fraction]);
  useEffect(()=>{if(!data||!ref.current)return;const canvas=ref.current,ctx=canvas.getContext('2d');if(!ctx)return;
    const ny=data.y_um.length,nz=data.z_um.length;canvas.width=ny;canvas.height=nz;
    const image=ctx.createImageData(ny,nz),peak=data.electric_intensity.reduce((p,row)=>Math.max(p,...row),0);
    for(let z=0;z<nz;z++)for(let y=0;y<ny;y++){const f=peak?Math.sqrt(data.electric_intensity[z][y]/peak):0;
      const o=4*((nz-z-1)*ny+y);image.data.set([Math.round(12+230*f),Math.round(21+161*f),Math.round(42+61*f),255],o);}
    ctx.putImageData(image,0,0);
  },[data]);
  return <section className="studio-card" aria-label="Full-vector scattering results"><h3>Full-vector scattering and fields</h3>
    {error&&<p role="alert">{error}</p>}{data?<><p role="status">{data.qualified?'Native mode and interface checks passed.':'Qualification withheld. Inspect the wavelength checks.'}</p>
      <div className="field-grid"><label>Field section<select value={section} onChange={e=>setSection(+e.target.value)}>{data.effective_indices[0].map((_,i)=><option key={i} value={i}>{i+1}</option>)}</select></label>
      <label>Incident channel<select value={channel} onChange={e=>setChannel(+e.target.value)}>{data.power_rt[0].map((_,i,a)=><option key={i} value={i}>{i<a.length/2?'Left':'Right'} mode {1+i%(a.length/2)}</option>)}</select></label>
      <label>Position along section<select value={fraction} onChange={e=>setFraction(+e.target.value)}>{[0,.25,.5,.75,1].map(v=><option key={v} value={v}>{100*v}%</option>)}</select></label></div>
      <figure><canvas ref={ref} aria-label="Native vector-mode electric intensity" style={{width:'min(100%, 420px)',imageRendering:'pixelated'}}/>
      <figcaption>Electric intensity on the y–z plane at x = {data.x_um.toFixed(3)} µm. y and z increase right and up. Brightness follows electric amplitude.</figcaption></figure>
      <table><thead><tr><th>λ (µm)</th><th>Reflected power</th><th>Transmitted power</th><th>Checks</th></tr></thead><tbody>
      {data.wavelength_um.map((w,i)=>{const failed=Object.keys(data.status[i].gates).filter(k=>!data.status[i].gates[k]);return <tr key={w}><td>{w}</td><td>{data.power_rt[i][channel][0].toPrecision(5)}</td><td>{data.power_rt[i][channel][1].toPrecision(6)}</td><td>{failed.length?failed.join(', '):'Passed'}</td></tr>;})}</tbody></table>
      <a href={'/api/jobs/'+id+'/vector-eme?section='+section+'&channel='+channel+'&fraction='+fraction} download="full-vector-response.json">Download complex scattering and field data</a>
    </>:!error&&<p role="status">Reading measured modes and scattering…</p>}
    <VectorEmeEvidence/>
  </section>;
}
