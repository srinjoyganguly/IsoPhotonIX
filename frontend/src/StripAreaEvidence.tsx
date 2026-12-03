import {useState} from 'react';

type Row={grid_resolution:number;grid_yz:number[];area_um2:number[];neff_real:number[];relative_step:number[]|null;relative_to_published:number[]};
export type StripAreaRecord={published_area_um2:number[];mpb_area_um2:number[];order:string[];rows:Row[];local_version:string;
  thresholds:{last_two_adjacent_mesh_relative:number;relative_to_published:number};fine_gates:{two_consecutive_area_changes:boolean[];finest_area_vs_published:boolean[]};
  conforming_fem:Record<'quasi_TE'|'quasi_TM',{full_area_um2:number;last_mesh_relative_change:number;window_and_triangulation_relative_change:number;
    relative_to_printed:number;printed_one_percent_pass:boolean;one_sided_mpb_um2?:number;relative_to_one_sided_mpb?:number}>;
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
    <p>The local SDK used {e.subpixel_smoothing_active?'subpixel averaging':'the base solver without subpixel averaging'}. At grid 90, removing material loss on the identical grid changed area by {fmt(e.lossless_minus_complex_area_um2[mode])} µm². The published output provides scalar values. Its solver version, interface treatment and underlying fields remain unknown.</p>
  </details>;
}
