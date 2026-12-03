import {VectorEmeEvidence} from './VectorEmeEvidence';
import {useEffect,useRef,useState} from 'react';
import {request} from './api';
type NativePort={residual:number;pml_intensity_fraction:number;open_port_identity?:{tangential_EH_overlap:number;rejected_initial_poles:unknown[]}};
type Data={x_um:number;y_um:number[];z_um:number[];electric_intensity:number[][];wavelength_um:number[];power_rt:number[][][];
  input_channel:number;reference_planes_x_um:number[];field_reference:string;S_re:number[][][];S_im:number[][][];effective_indices:number[][][][];qualified:boolean;
  tracking?:{ambiguous:boolean[]}[][];status:{wavelength_um:number;gates:Record<string,boolean>;native_continuity_residuals:number[][];modes:NativePort[][]}[]};

export function VectorEmeResults({id}:{id:string}){
  const [section,setSection]=useState(0),[channel,setChannel]=useState(0),[fraction,setFraction]=useState(.5);
  const [chosenOutput,setChosenOutput]=useState<number|null>(null);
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
      <label>Incident channel<select value={channel} onChange={e=>{setChannel(+e.target.value);setChosenOutput(null);}}>{data.power_rt[0].map((_,i,a)=><option key={i} value={i}>{i<a.length/2?'Left':'Right'} mode {1+i%(a.length/2)}</option>)}</select></label>
      <label>Position along section<select value={fraction} onChange={e=>setFraction(+e.target.value)}>{[0,.25,.5,.75,1].map(v=><option key={v} value={v}>{100*v}%</option>)}</select></label></div>
      <figure><canvas ref={ref} aria-label="Native vector-mode electric intensity" style={{width:'min(100%, 420px)',imageRendering:'pixelated'}}/>
      <figcaption>Electric intensity on the y–z plane at x = {data.x_um.toFixed(3)} µm. y and z increase right and up. Brightness follows electric amplitude.</figcaption></figure>
      <table><thead><tr><th>λ (µm)</th><th>Reflected power</th><th>Transmitted power</th><th>Checks</th></tr></thead><tbody>
      {data.wavelength_um.map((w,i)=>{const failed=Object.keys(data.status[i].gates).filter(k=>!data.status[i].gates[k]);return <tr key={w}><td>{w}</td><td>{data.power_rt[i][channel][0].toPrecision(5)}</td><td>{data.power_rt[i][channel][1].toPrecision(6)}</td><td>{failed.length?failed.join(', '):'Passed'}</td></tr>;})}</tbody></table>
      <details className="vector-evidence" aria-label="Signed scattering amplitudes">
        <summary>Signed scattering amplitudes</summary>
        <p>Reference planes at x = {data.reference_planes_x_um.join(' and ')} µm. S<sub>out,in</sub> relates one outgoing mode to the selected incident mode.</p>
        <label>Outgoing channel<select value={chosenOutput??(channel+data.power_rt[0].length/2)%data.power_rt[0].length}
          onChange={e=>setChosenOutput(Number(e.target.value))}>{data.power_rt[0].map((_,i,a)=><option key={i} value={i}>
          {i<a.length/2?'Left':'Right'} mode {1+i%(a.length/2)}</option>)}</select></label>
        <div className="vector-evidence-table" role="region" aria-label="Complex scattering by wavelength" tabIndex={0}><table>
          <thead><tr><th>λ (µm)</th><th>Re(S)</th><th>Im(S)</th><th>|S|²</th><th>Phase (rad)</th><th>Input continuity residual</th></tr></thead>
          <tbody>{data.wavelength_um.map((wave,i)=>{
            const count=data.S_re[i].length,out=chosenOutput??(channel+count/2)%count;
            const real=data.S_re[i][out][channel],imag=data.S_im[i][out][channel],p=real*real+imag*imag;
            const residual=Math.max(0,...data.status[i].native_continuity_residuals.map(r=>r[channel]));
            const waveData=data.status[i],pcount=count/2;
            const endpoint=(c:number)=>{const terminal=c<pcount?0:waveData.modes.length-1,index=c%pcount;
              const mode=waveData.modes[terminal][index],tracked=data.tracking?.[i]?.[terminal]?.ambiguous[index];
              return {mode,ok:mode.residual<=1e-7&&mode.pml_intensity_fraction<=.005&&!tracked};};
            const src=endpoint(channel),dst=endpoint(out);
            const reciprocalResidual=Math.max(0,...waveData.native_continuity_residuals.map(r=>r[out]));
            const qualified=residual<=.10&&reciprocalResidual<=.10&&src.ok&&dst.ok;
            return <tr key={wave}><th scope="row">{wave}</th><td data-s-real>{real.toPrecision(8)}</td><td data-s-imag>{imag.toPrecision(8)}</td>
              <td>{p.toPrecision(6)}</td><td data-s-phase>{p===0?'Undefined':qualified?Math.atan2(imag,real).toFixed(7):'Withheld'}</td><td>{(100*residual).toFixed(3)}%</td></tr>;
          })}</tbody></table></div><p>{data.field_reference} Phase is withheld when excitation from either selected port fails interface continuity or its native field checks.</p>
        {data.status.some(w=>w.modes.some(section=>section.some(mode=>mode.open_port_identity)))&&<p>Absorbing-boundary poles were rejected. The open terminal fields were identified by overlap with physical modes independently computed on the same material grid. The downloadable results include overlaps and rejected indices.</p>}
      </details>
      <a href={'/api/jobs/'+id+'/vector-eme?section='+section+'&channel='+channel+'&fraction='+fraction} download="full-vector-response.json">Download complex scattering and field data</a>
    </>:!error&&<p role="status">Reading measured modes and scattering…</p>}
    <VectorEmeEvidence/>
  </section>;
}
