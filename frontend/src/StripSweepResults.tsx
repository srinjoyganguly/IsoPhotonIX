export type StripMeasurement = {
  family:string; wavelength_um:number; resolution:number; n_eff:number; mode_area_um2:number;
  edge_intensity_fraction:number; qualified:boolean; qualification_reasons:string[];
};
export type StripMeshReport = {
  criteria:{relative_neff:number;relative_area:number}; status:string;
  pairs:{coarse_resolution:number; fine_resolution:number; signed_relative_neff:number|null;
    signed_relative_area:number|null;status:string}[];
};
type Row = {index:number; coordinates:number[];status:string;error:string|null;mode?:StripMeasurement};
const value = (n:number) => Number(n.toPrecision(7)).toString();
const percent = (n:number|null) => n===null?'Unresolved':value(n*100)+'%';

export function StripSweepResults({cases,axes,mesh}:{cases:Row[];axes:{parameter:string;unit:string}[];mesh?:StripMeshReport|null}) {
  return <section aria-label="Strip sweep results">
    <div className="diffraction-table" role="region" tabIndex={0} aria-label="Measured vector modes">
      <table><caption>Native strip modes</caption>
        <thead><tr><th>{axes.map(a=>a.parameter+' ('+a.unit+')').join(' × ')}</th><th>Mode</th><th>Effective index</th>
          <th>Area (µm²)</th><th>Edge intensity</th><th>Qualification</th></tr></thead>
        <tbody>{cases.map(c=><tr key={c.index}><th>{c.coordinates.map(value).join(' × ')}</th>
          {c.mode?<><td>{c.mode.family}</td><td>{value(c.mode.n_eff)}</td><td>{value(c.mode.mode_area_um2)}</td>
            <td>{percent(c.mode.edge_intensity_fraction)}</td>
            <td>{c.mode.qualified?'Qualified':'Unqualified · '+c.mode.qualification_reasons.map(v=>v.replaceAll('_',' ')).join(', ')}</td></>:
            <td colSpan={5}>{c.error||c.status}</td>}</tr>)}</tbody>
      </table>
    </div>
    {mesh&&<><h5>Adjacent mesh changes</h5>
      <p role="status">Mesh check · {mesh.status}. Limits are {percent(mesh.criteria.relative_neff)} for index and {percent(mesh.criteria.relative_area)} for area. Each signed change uses the finer result as its denominator.</p>
      <div className="diffraction-table" role="region" tabIndex={0} aria-label="Adjacent mesh changes"><table>
        <thead><tr><th>Cells/µm</th><th>Index change</th><th>Area change</th><th>Pair check</th></tr></thead>
        <tbody>{mesh.pairs.map(p=><tr key={p.coarse_resolution}><th>{p.coarse_resolution} → {p.fine_resolution}</th>
          <td>{percent(p.signed_relative_neff)}</td><td>{percent(p.signed_relative_area)}</td><td>{p.status}</td></tr>)}</tbody>
      </table></div></>}
  </section>;
}
