import {useEffect, useState} from 'react';
import {request} from './api';
import {CircuitLeadPhase} from './CircuitLeadPhase';
import {saveCircuitJson} from './circuitModel';

type Bound={cells:number;aperture_um:number};
type Axis={nominal_cells:number;meep_fourier_cells:number;smaller_or_equal:Bound;larger_or_equal:Bound};
type Grid={axes:Axis[];resolution_cells_per_um:number};
type Measured={wavelength_um:number[];independent_fem:Record<string,number[]>;native_indices:Record<string,number[]>};

export function PortSampling(){
  const [open,setOpen]=useState(false),[mesh,setMesh]=useState('52'),[width,setWidth]=useState('2'),[height,setHeight]=useState('2.5');
  const [grid,setGrid]=useState<Grid>(),[evidence,setEvidence]=useState<Measured>(),[error,setError]=useState('');
  useEffect(()=>{
    if(!open)return;
    let current=true;
    request<Measured>('/api/hierarchy/example/lead-modes').then(r=>{if(current)setEvidence(r);})
      .catch(e=>{if(current)setError(e.message);});
    return ()=>{current=false;};
  },[open]);
  useEffect(()=>{
    if(!open)return;
    let current=true;
    setError('');setGrid(undefined);
    const numbers=[mesh,width,height].map(Number);
    if(numbers.some(n=>!Number.isFinite(n)||n<=0))return;
    const query=new URLSearchParams({resolution:mesh,width_um:width,height_um:height});
    request<Grid>('/api/hierarchy/port-grid?'+query).then(r=>{if(current)setGrid(r);})
      .catch(e=>{if(current)setError(e.message);});
    return ()=>{current=false;};
  },[open,mesh,width,height]);
  return <details onToggle={e=>setOpen(e.currentTarget.open)}><summary>Inspect Meep port sampling</summary>
    {open&&<section aria-label="Transverse port sampling">
      <p>Meep rounds each transverse mode grid to a size suitable for its Fourier transform. Check the resulting counts before choosing a port aperture.</p>
      <div className="circuit-fields">{([
        ['Resolution (cells/µm)',mesh,setMesh],['Port width (µm)',width,setWidth],['Port height (µm)',height,setHeight]
      ] as const).map(([name,value,change])=><label key={name}>{name}<input type="number" step="any" min="0" value={value} onChange={e=>change(e.target.value)}/></label>)}</div>
      {error&&<p role="alert">{error}</p>}
      {grid&&<><div className="circuit-table" tabIndex={0}><table aria-label="Native transverse grid"><thead><tr><th>Axis</th><th>Requested cells</th><th>Meep cells</th><th>Aligned widths (µm)</th></tr></thead>
        <tbody>{grid.axes.map((a,i)=><tr key={i}><th scope="row">{i===0?'Width':'Height'}</th><td>{Number(a.nominal_cells.toFixed(4))}</td><td>{a.meep_fourier_cells}</td>
          <td>{Number(a.smaller_or_equal.aperture_um.toFixed(6))} to {Number(a.larger_or_equal.aperture_um.toFixed(6))}</td></tr>)}</tbody></table></div>
        <button className="studio-action" onClick={()=>saveCircuitJson(grid,'port-grid.json')}>Download port grid</button></>}
      {evidence&&<><p>For the measured 500 × 250 nm circuit lead at 1550 nm and 52 cells/µm, adjusting the port aperture changed the mode index from {evidence.native_indices['native-52-52'][1].toFixed(6)} to {evidence.native_indices['aperture-52-100-128'][1].toFixed(6)}. Independent finite elements gave {evidence.independent_fem['fem-14-4.0'][1].toFixed(6)}.</p>
        <button className="studio-action" onClick={()=>saveCircuitJson(evidence,'measured-lead-dispersion.json')}>Download measured guide modes</button></>}
      <CircuitLeadPhase/>
    </section>}
  </details>;
}
