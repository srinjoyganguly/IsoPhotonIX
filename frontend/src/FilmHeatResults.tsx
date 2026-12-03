import { useState } from 'react';

export type HeatResult = {
  qualified: boolean; reasons: string[]; wavelength_um: number;
  integrated_absorptance: number; flux_absorptance: number; absolute_power_residual: number;
  absorbed_w_m2: number; outward_face_flux_w_m2?: number[]; heat_balance_w_m2?: number;
  z_um: number[]; face_z_um: number[]; generation_w_m3: number[];
  mid_temperature_k?: number[]; face_temperature_k?: number[]; flux_plus_z_w_m2?: number[];
};
const fmt = (v: number) => Number(v.toPrecision(7)).toString();

export function FilmHeatResults({ data }: { data: HeatResult }) {
  const [metric, setMetric] = useState<'heat' | 'temperature'>('heat');
  const temperature = metric === 'temperature' && data.qualified && !!data.face_temperature_k;
  const x = temperature ? data.face_z_um : data.z_um;
  const y = temperature ? data.face_temperature_k! : data.generation_w_m3;
  const lower = Math.min(...y), upper = Math.max(...y);
  const px = (v: number) => 92 + 474 * (v - x[0]) / (x[x.length - 1] - x[0] || 1);
  const py = (v: number) => 130 - 104 * (v - lower) / (upper - lower || 1);
  const line = x.map((v, i) => (i ? 'L' : 'M') + px(v) + ' ' + py(y[i])).join(' ');
  return <section className="film-heat-results" aria-label="Optical absorption and steady temperature">
    <h3>Optical absorption and steady temperature</h3>
    <p>At {fmt(data.wavelength_um)} µm, the spatial field measurement gives {fmt(data.integrated_absorptance)} absorbed.
      Independent face flux gives {fmt(data.flux_absorptance)}. The absolute difference is {fmt(data.absolute_power_residual)}.</p>
    {!data.qualified && <p role="status" className="studio-error">Temperature withheld. {data.reasons.join('. ')}.</p>}
    <label>Spatial observable<select value={temperature ? 'temperature' : 'heat'} onChange={e => setMetric(e.target.value as 'heat' | 'temperature')}>
      <option value="heat">Local heat generation (W/m³)</option>
      {data.qualified && <option value="temperature">Steady temperature (K)</option>}
    </select></label>
    <svg className="film-measured-plot" viewBox="0 0 620 174" role="img" aria-label={temperature ? 'Predicted steady temperature through film' : 'Measured harmonic-field heat generation through film'}>
      <path className="axis" d="M90 24V132H568"/>
      <path fill="none" stroke="currentColor" strokeWidth="2" d={line}/>
      <text x="86" y="28" textAnchor="end">{fmt(upper)}</text><text x="86" y="133" textAnchor="end">{fmt(lower)}</text>
      <text x="92" y="154">{fmt(x[0])}</text><text x="328" y="161" textAnchor="middle">Film z (µm)</text><text x="566" y="154" textAnchor="end">{fmt(x[x.length - 1])}</text>
    </svg>
    {data.qualified && data.mid_temperature_k && data.face_temperature_k && data.outward_face_flux_w_m2 &&
      <dl className="study-summary"><div><dt>Peak sampled temperature</dt><dd>{fmt(Math.max(...data.mid_temperature_k, ...data.face_temperature_k))} K</dd></div>
        <div><dt>Absorbed optical power</dt><dd>{fmt(data.absorbed_w_m2)} W/m²</dd></div>
        <div><dt>Heat leaving front / rear</dt><dd>{data.outward_face_flux_w_m2.map(fmt).join(' / ')} W/m²</dd></div>
      </dl>}
    <p className="studio-muted">Temperature uses one-dimensional steady conduction, a constant thermal conductivity and prescribed face temperatures.</p>
  </section>;
}
