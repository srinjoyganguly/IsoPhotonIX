import {useState} from 'react';

type Row={grid_resolution:number;grid_yz:number[];area_um2:number[];neff_real:number[];relative_step:number[]|null;relative_to_published:number[]};
export type StripAreaRecord={published_area_um2:number[];mpb_area_um2:number[];order:string[];rows:Row[];local_version:string;
  thresholds:{last_two_adjacent_mesh_relative:number;relative_to_published:number};fine_gates:{two_consecutive_area_changes:boolean[];finest_area_vs_published:boolean[]};
  lossless_minus_complex_area_um2:number[];subpixel_smoothing_active:boolean};
const fmt=(n:number)=>Number(n.toPrecision(7)).toString();
const pct=(n:number)=>fmt(100*n)+'%';

export function StripAreaEvidence({e}:{e:StripAreaRecord}){
  const [mode,setMode]=useState(1);
  const fine=e.rows[e.rows.length-1],published=e.published_area_um2[mode],mpb=e.mpb_area_um2[mode];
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
    <p>The local SDK used {e.subpixel_smoothing_active?'subpixel averaging':'the base solver without subpixel averaging'}. At grid 90, removing material loss on the identical grid changed area by {fmt(e.lossless_minus_complex_area_um2[mode])} µm². The published output provides scalar values. Its solver version, interface treatment and underlying fields remain unknown.</p>
  </details>;
}
