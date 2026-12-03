import {useEffect,useState} from 'react';
import {request} from './api';

type Axis = {parameter:string;objects:string[];values:number[];unit:string};
type Outcome = {score:number;coordinates:number[];limiting_wavelength_um:number;job_id:string};
type Result = {channel:string;terminal:boolean;passed:number;failed:number;unresolved:number;
  best_measured:Outcome|null;refined_axes:Axis[]|null;
  process_uncertainty:{confidence_interval:number[];point_estimate:number|null}|null};
const number=(v:number)=>Number(v.toPrecision(6)).toString();
export function DesignObjective({id,query,onRefine}:{id:string;query:string;onRefine:(axes:Axis[])=>void}){
  const [objective,setObjective]=useState('maximize-minimum'),[threshold,setThreshold]=useState('0.25');
  const [result,setResult]=useState<Result>(),[error,setError]=useState('');
  useEffect(()=>{
    let active=true;setResult(undefined);setError('');
    if(threshold.trim()===''||!Number.isFinite(Number(threshold))||Number(threshold)<0){setError('Enter a finite, nonnegative power threshold.');return;}
    const timer=setTimeout(()=>{
      request<Result>('/api/analysis/project-sweeps/'+id+'/objective?'+query+'&objective='+objective+'&threshold='+encodeURIComponent(threshold))
        .then(v=>{if(active)setResult(v);}).catch(e=>{if(active)setError(String(e));});
    },180);
    return()=>{active=false;clearTimeout(timer);};
  },[id,query,objective,threshold]);
  const best=result?.best_measured,interval=result?.process_uncertainty?.confidence_interval;
  return <section className="design-objective" aria-label="Measured design objective"><h4>Design objective</h4>
    <div className="diffraction-controls"><label>Band objective<select value={objective} onChange={e=>setObjective(e.target.value)}>
      <option value="maximize-minimum">Maximize the lowest power</option><option value="minimize-maximum">Minimize the highest power</option></select></label>
      <label>Acceptance threshold (power fraction)<input type="number" min="0" step="any" value={threshold} onChange={e=>setThreshold(e.target.value)}/></label></div>
    {error&&<p className="studio-error" role="alert">{error}</p>}
    {result&&<><p>{result.passed} met the threshold across all measured wavelengths · {result.failed} failed · {result.unresolved} unresolved</p>
      {best&&<dl className="study-summary"><div><dt>Best measured coordinates</dt><dd>{best.coordinates.map(number).join(' × ')}</dd></div>
        <div><dt>Limiting {result.channel} power</dt><dd data-design-score={best.score}>{number(best.score)}</dd></div>
        <div><dt>Limiting wavelength</dt><dd>{number(best.limiting_wavelength_um)} µm</dd></div></dl>}
      {interval&&<p data-tolerance-interval={interval.join(',')}>95% exact binomial interval under the specified independent uniform variations: {number(100*interval[0])}%–{number(100*interval[1])}%.</p>}
      {result.refined_axes&&<button className="studio-action" onClick={()=>onRefine(result.refined_axes!)}>Refine around best measured design</button>}
      <a className="studio-action" href={'/api/analysis/project-sweeps/'+id+'/objective?'+query+'&objective='+objective+'&threshold='+encodeURIComponent(threshold)} download="measured-design-objective.json">Download objective and uncertainty</a>
    </>}
  </section>;
}
