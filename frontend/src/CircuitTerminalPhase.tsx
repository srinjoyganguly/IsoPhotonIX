import {useEffect, useState} from 'react';
import {request} from './api';
import {saveCircuitJson} from './circuitModel';

type Row = {raw_delta_rad:number;straight_referenced_delta_rad:number;eligible:boolean;passes:boolean|null};
type Terminal = {phase_tolerance_rad:number;ports:{incoming:string;outgoing:string;wavelength_um:number;comparisons:Record<string,Row>}[];
  summary:Record<string,{eligible:number;passing:number;maximum_rad:number}>};

const comparisons:Record<string,string> = {
  cross_engine_20:'Meep and FDTDX at 20 cells/µm',cross_engine_16:'Meep and FDTDX at 16 cells/µm',
  meep_mesh:'Meep across meshes',fdtdx_mesh:'FDTDX across meshes'
};

export function CircuitTerminalPhase({launch,wave}:{launch:string;wave:number}) {
  const [result,setResult]=useState<Terminal>();
  const [error,setError]=useState('');
  const [comparison,setComparison]=useState('cross_engine_20');
  useEffect(()=>{
    let active=true;
    request<Terminal>('/api/hierarchy/example/terminal-phase').then(r=>{if(active)setResult(r);})
      .catch(e=>{if(active)setError(e.message);});
    return ()=>{active=false;};
  },[]);
  if(error)return <p role="alert">{error}</p>;
  if(!result)return <p role="status">Loading terminal references…</p>;
  const scope=result.summary[comparison];
  const ports=result.ports.filter(p=>p.incoming===launch&&Math.abs(p.wavelength_um-wave)<1e-9);
  return <section aria-label="Measured terminal phase"><h4>Phase relative to a 19 µm straight guide</h4>
    <p>Each solver measured the straight guide at the same two terminal planes as the cascaded couplers. Compare the raw device phase difference with the difference after dividing each device transmission by its own straight-guide transfer.</p>
    <label>Terminal comparison<select value={comparison} onChange={e=>setComparison(e.target.value)}>
      {Object.entries(comparisons).map(([key,label])=><option key={key} value={key}>{label}</option>)}</select></label>
    <div className="circuit-table" tabIndex={0}><table aria-label="Straight-referenced terminal phases"><thead><tr>
      <th>Output</th><th>Raw difference (rad)</th><th>Straight-referenced (rad)</th><th>Within {result.phase_tolerance_rad} rad</th></tr></thead>
      <tbody>{ports.map(p=>{const v=p.comparisons[comparison];return <tr key={p.outgoing}><th scope="row">{p.outgoing.replace('_',' ')}</th>
        <td>{v.raw_delta_rad.toFixed(5)}</td><td>{v.straight_referenced_delta_rad.toFixed(5)}</td><td>{v.eligible?(v.passes?'Passed':'Open'):'Withheld'}</td></tr>;})}</tbody></table></div>
    <p>{scope.passing} of {scope.eligible} qualified samples meet the relative-phase tolerance across the registered launches and wavelengths. Maximum absolute difference {scope.maximum_rad.toFixed(5)} rad.</p>
    <button type="button" className="studio-action" onClick={()=>saveCircuitJson(result,'terminal-phase.json')}>Download measured terminal phases</button>
  </section>;
}
