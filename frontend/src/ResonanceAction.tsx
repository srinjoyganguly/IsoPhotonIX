import { lazy, Suspense, useRef, useState } from 'react';

export interface PowerTrace {
  schema:'isophotonix-power-spectrum'; schema_version:1;
  wavelength_um?:number[]; frequency_thz?:number[]; power:(number|null)[];
  valid_bin?:(boolean|null)[]; source:Record<string,string>;
}
const Inspector=lazy(()=>import('./ResonanceInspector').then(m=>({default:m.ResonanceInspector})));

export function ResonanceAction({trace,jobId}:{trace?:PowerTrace;jobId?:string}) {
  const [open,setOpen]=useState(false);
  const button=useRef<HTMLButtonElement>(null);
  return <><button ref={button} className="studio-action" onClick={()=>setOpen(true)}>Inspect spectral resonances</button>
    {open&&<Suspense fallback={<p role="status">Opening spectrum inspector…</p>}><Inspector trace={trace} jobId={jobId} onClose={()=>{
      setOpen(false);requestAnimationFrame(()=>button.current?.focus());
    }}/></Suspense>}</>;
}
