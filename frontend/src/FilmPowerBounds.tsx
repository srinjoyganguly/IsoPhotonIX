import {useState} from 'react';
import './filmPowerBounds.css';

type Interval = [number, number];
type Quantity = 'A' | 'R' | 'T' | 'internal_power';
type Limits = Record<Quantity,Interval>;
type Decision = {
  possible_k:{joint_interval:Interval|null};
  robust_k:{joint_interval:Interval|null};
  minimum_power_gaps:Record<Quantity,number>;
};
export type PublishedBounds = {rows:{
  wavelength_nm:number;
  independent_of_oxide_calibration:boolean;
  schinke_295K:Limits;
  schinke_temperature_envelope:Limits;
  jellison:Limits;
  at_295K:Decision;
  temperature_envelope:Decision;
}[]};

const quantities:Record<Quantity,string> = {
  A:'Absorptance', R:'Reflectance', T:'Transmittance', internal_power:'Internal power ratio'
};
const percent = (x:number) => Number((100*x).toPrecision(4))+'%';
const range = ([lo,hi]:Interval) => percent(lo)+' – '+percent(hi);
const gapText = (x:number) => x>0 ? Number((100*x).toPrecision(3))+' pp' : 'Overlap';

export function FilmPowerBounds({bounds,thickness}:{bounds:PublishedBounds;thickness:number}) {
  const [q,choose] = useState<Quantity>('A');
  const [vary,temperature] = useState(false);
  const data = bounds.rows.map(row=>{
    const result = vary ? row.temperature_envelope : row.at_295K;
    return {
      wavelength:row.wavelength_nm, independent:row.independent_of_oxide_calibration,
      s:(vary ? row.schinke_temperature_envelope : row.schinke_295K)[q],
      j:row.jellison[q], gap:result.minimum_power_gaps[q],
      possible:!!result.possible_k.joint_interval, robust:!!result.robust_k.joint_interval
    };
  });
  const independent = data.filter(row=>row.independent);
  const possible = independent.filter(row=>row.possible).length;
  const robust = independent.filter(row=>row.robust).length;
  const [selected,select] = useState(independent[0]?.wavelength ?? data[0].wavelength);
  const current = data.find(row=>row.wavelength===selected) ?? data[0];
  // The two studies share an absolute power scale. Leave zero in view
  // and round the maximum outward to an easily readable tick.
  const peak = Math.max(...data.flatMap(row=>[row.s[1],row.j[1]]));
  const unit = 10**Math.floor(Math.log10(peak || 1))/2;
  const max = Math.min(1,Math.max(unit,Math.ceil(peak/unit)*unit));
  function mark([lo,hi]:Interval,second=false) {
    return <span className={second?'fp-interval fp-second':'fp-interval'}
      style={{left:lo/max*100+'%',width:(hi-lo)/max*100+'%'}}/>;
  }
  return <section className="film-power" aria-label="Predicted film power">
    <div className="fp-head"><h3>Film power bounds</h3><span>{thickness} µm · air on both sides</span></div>
    <div className="fp-choose">
      <label>Power quantity<select value={q} onChange={e=>choose(e.target.value as Quantity)}>
        {Object.entries(quantities).map(([key,title])=><option key={key} value={key}>{title}</option>)}
      </select></label>
      <label>Schinke temperature<select value={vary?'range':'fixed'} onChange={e=>temperature(e.target.value==='range')}>
        <option value="fixed">295 K</option><option value="range">293–303 K</option>
      </select></label>
    </div>
    <div className="fp-legend"><span>Schinke</span><span>Jellison</span></div>
    <div className="fp-axis" aria-hidden="true"><span>λ (nm)</span><div>{[0,.25,.5,.75,1].map(f=>
      <span key={f} style={{left:f*100+'%'}}>{percent(max*f)}</span>)}</div><span>Min. gap</span></div>
    <div className="fp-plot" role="group" aria-label={quantities[q]+' at each wavelength'}>
      {data.map(row=><button type="button" key={row.wavelength} aria-pressed={current===row}
        aria-label={row.wavelength+' nm'+(row.independent?'':' calibration')+', Schinke '+range(row.s)+
          ', Jellison '+range(row.j)+', '+gapText(row.gap)}
        onClick={()=>select(row.wavelength)}>
        <span>{row.wavelength}{!row.independent&&<sup>*</sup>}</span>
        <span className="fp-track" aria-hidden="true">{mark(row.s)}{mark(row.j,true)}</span>
        <span className={row.gap?'fp-separated':''}>{gapText(row.gap)}</span>
      </button>)}
    </div>
    <div className="fp-readout" aria-live="polite">
      <strong>{current.wavelength} nm{!current.independent?' · calibration':''}</strong>
      <span>Schinke {range(current.s)}</span><span>Jellison {range(current.j)}</span>
    </div>
    <p aria-live="polite">The {quantities[q].toLowerCase()} bounds are disjoint at {independent.filter(d=>d.gap>0).length} of {independent.length} independent wavelengths.
      {' '}At {possible} of {independent.length} wavelengths the two sources allow a common <i>k</i> for some values within the reported limits.
      {' '}At {robust} of {independent.length} it meets the tolerances throughout both intervals.</p>
    <p>* 800 nm was used for oxide calibration. Gaps are in percentage points (pp). Overlap alone does not establish agreement.</p>
    <p>Only the reported extinction limits vary{vary?', including Schinke’s temperature sensitivity':''}. Each real index and the thickness stay fixed.
      {' '}{q==='internal_power'?'Internal power excludes interface reflections.':'These predictions include interference in the film.'}</p>
  </section>;
}
