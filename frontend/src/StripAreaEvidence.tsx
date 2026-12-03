import {useState} from 'react';

type Row={grid_resolution:number;grid_yz:number[];area_um2:number[];neff_real:number[];relative_step:number[]|null;relative_to_published:number[]};
export type StripAreaRecord={published_area_um2:number[];mpb_area_um2:number[];order:string[];rows:Row[];local_version:string;
  thresholds:{last_two_adjacent_mesh_relative:number;relative_to_published:number};fine_gates:{two_consecutive_area_changes:boolean[];finest_area_vs_published:boolean[]};
  conforming_fem:Record<'quasi_TE'|'quasi_TM',{full_area_um2:number;last_mesh_relative_change:number;window_and_triangulation_relative_change:number;
    relative_to_printed:number;printed_one_percent_pass:boolean;one_sided_mpb_um2?:number;relative_to_one_sided_mpb?:number}>;
  observation_grid:{default_samples:{source:number;point_area_um2:number[];conserved_area_um2:number[]}[];passes:boolean[];relative_change:number[]};
  interface_observation:{modes:Record<string,{observations:{boundary_nodes:number;area_um2:Record<string,number>}[]}>;
    gates:Record<string,{signed_equal_field_vs_printed:number;printed_equal_field_pass:boolean}>};
  lossless_minus_complex_area_um2:number[];subpixel_smoothing_active:boolean};
const fmt=(n:number)=>Number(n.toPrecision(7)).toString();
const pct=(n:number)=>fmt(100*n)+'%';

export function StripAreaEvidence({e}:{e:StripAreaRecord}){
  const [mode,setMode]=useState(1);
  const fine=e.rows[e.rows.length-1],published=e.published_area_um2[mode],mpb=e.mpb_area_um2[mode];
  const independent=e.conforming_fem[mode===0?'quasi_TE':'quasi_TM'];
  return <details aria-label="Native strip mode-area evidence">
    <summary>Inspect the strip mode-area discrepancy</summary>
    <p>The published example and both local solvers use a 500 × 220 nm silicon strip in silica at 1.55 µm. The local mode area uses all three electric-field components and each transverse cell’s physical area.</p>
    <label>Strip polarization<select value={mode} onChange={ev=>setMode(Number(ev.target.value))}>{e.order.map((n,i)=><option key={n} value={i}>{n}</option>)}</select></label>
    <p><strong>Published {fmt(published)} µm²</strong> · Local MPB {fmt(mpb)} µm² ({pct(Math.abs(mpb-published)/published)} difference). Finest local Tidy3D {fmt(fine.area_um2[mode])} µm² ({pct(fine.relative_to_published[mode])} difference).</p>
    <div style={{overflowX:'auto'}}><table className="benchmark-ref-table"><caption>{e.order[mode]} · Tidy3D {e.local_version}, local CPU</caption>
      <thead><tr><th>Grid setting</th><th>Area (µm²)</th><th>Change from prior grid</th><th>Difference from published</th></tr></thead>
      <tbody>{e.rows.map(r=><tr key={r.grid_resolution}><th scope="row">{r.grid_resolution}</th><td data-strip-area={r.grid_resolution}>{fmt(r.area_um2[mode])}</td><td>{r.relative_step?pct(r.relative_step[mode]):'—'}</td><td>{pct(r.relative_to_published[mode])}</td></tr>)}</tbody>
    </table></div>
    <p role="status">{e.fine_gates.two_consecutive_area_changes[mode]?'Passed':'Open'} · two final mesh changes within {pct(e.thresholds.last_two_adjacent_mesh_relative)}. {e.fine_gates.finest_area_vs_published[mode]?'Passed':'Open'} · published area within {pct(e.thresholds.relative_to_published)}.</p>
    <section aria-label="Independent conforming Maxwell solution"><h4>Independent finite-element result</h4>
      <p>Full electric-field area <strong>{fmt(independent.full_area_um2)} µm²</strong>. Refining the mesh changed it by {pct(Math.abs(independent.last_mesh_relative_change))}.
        Enlarging the window and reversing the mesh changed it by {pct(Math.abs(independent.window_and_triangulation_relative_change))}.</p>
      {independent.one_sided_mpb_um2!=null&&<p>The interface-resolved MPB area is {fmt(independent.one_sided_mpb_um2)} µm². The two independent methods differ by {pct(Math.abs(independent.relative_to_one_sided_mpb!))}.</p>}
      <p>{independent.printed_one_percent_pass?'Within':'Outside'} the 1% printed-example tolerance. Signed difference {pct(independent.relative_to_printed)}.</p></section>
    <section aria-label="Interface observation of the strip"><h4>What the printed grid samples</h4>
      <p>The default observation grid places {e.interface_observation.modes[mode?'quasi_TM':'quasi_TE'].observations[0].boundary_nodes} points on the silicon boundary, where the normal electric field changes abruptly.</p>
      <div style={{overflowX:'auto'}}><table aria-label="Field held fixed across observations"><thead><tr><th>Local field grid</th><th>Field sampled on grid 15 (µm²)</th><th>Conserved field moments (µm²)</th></tr></thead>
        <tbody>{e.observation_grid.default_samples.map(r=><tr key={r.source}><th scope="row">{r.source}</th><td>{fmt(r.point_area_um2[mode])}</td><td>{fmt(r.conserved_area_um2[mode])}</td></tr>)}</tbody></table></div>
      <p>The two sampled estimates differ by {pct(e.observation_grid.relative_change[mode])}. The registered 1% observation check is {e.observation_grid.passes[mode]?'satisfied':'open'}.</p>
      <p>On the independently simulated finite-element field, averaging the electric field from adjacent quadrants at those same sample points gives <strong>{fmt(e.interface_observation.modes[mode?'quasi_TM':'quasi_TE'].observations[0].area_um2.equal_field)} µm²</strong>.
        The relative difference from the printed example is {pct(e.interface_observation.gates[mode?'quasi_TM':'quasi_TE'].signed_equal_field_vs_printed)}. This sampled value and the physical area integrated across the interface are distinct observables.</p>
    </section>
    <p>The local SDK used {e.subpixel_smoothing_active?'subpixel averaging':'the base solver without subpixel averaging'}. At grid 90, removing material loss on the identical grid changed area by {fmt(e.lossless_minus_complex_area_um2[mode])} µm². The published output provides scalar values. Its solver version, interface treatment and underlying fields remain unknown.</p>
  </details>;
}
