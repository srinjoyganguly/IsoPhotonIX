import {useEffect, useState} from 'react';
import {request} from './api';
import './vectorEmeEvidence.css';

type Gates=Record<string,boolean|null>;
type Direction={pol:string;widths_nm:number[]};
type Step=Direction&{plane_coefficients:Record<string,number[]>;uncertainty_amplitude:number;signed_through_phase_delta_rad:number;geometry:string;mesh:number;meep_R:number;mpb_R:number;eme_R:number;port_phase_rad:number;junction_phase_rad:number;gates:Gates};
type OpenStep=Direction&{eme_R:number;apertures:{aperture_um:number;mpb_R:number}[];gates:Gates};
type Guide={neff_by_extinction:number[][];field_status:string;method:string;mesh:number;span_um:number;offset_cells:number;neff:number;mode_assigned_alpha_per_um:number|null;identity:number|null;loss_error:number|null;index_error:number|null};
type Weak={window_um:number;width_um:number;native_n:number[];tidy_n:number[];EH_overlap:number;native_continuity:number;scattering_phase_status:string};
type RadiationRow={window_um:number;auxiliary:number;third_left:number|null;third_right:number|null;status:string};
type LaunchRow={width_nm:number;real_n:number;overlap:number;admitted:boolean;straight_purity:number|null;straight_through:number|null;straight_ok:boolean|null};
type SourceMesh={width_nm:number;mesh:number;span_um:number;aperture_um:number;real_n:number;light_line_surplus:number;E_H_overlap:number;admitted:boolean};
type RefinedWeak={
  sector_radiation?:{campaign:string;span_um:number;admitted:number[];new_modes:number;residual:number[];bound:number[];original_auxiliary:number}[];
  reciprocity?:{method:string;aperture_um:number|null;raw_complex_difference:number;weighted_relative_difference:number;weighted_phase_rad:number}[];
  lower_bounds?:{mesh:number;span_um:number;pml_um:number;auxiliary:number;bounds:number[];outer_cladding:number[];pml_fraction:number[];matching_weak_sector?:(number|null)[]}[];
  straights:{width_nm:number;steps:number;cpu_seconds:number;through_power:number;native_purity:number;qualified:boolean}[];
  junction:{half_length_um:number;width_nm:number;continuity:number;complex_through_mesh_change:number;continuity_pass:boolean}[];
  scattering:{input_width_nm:number;meep_T:number;eme_T:number;meep_R:number;eme_R:number;reflection_floor:number;signed_phase_difference_rad:number;qualified:boolean;criteria:Gates}[];
};
type Cluster={mesh:number;offset_cells:number;extinction:number;best_candidate:number;upper_bound:number;rotation_excluded:boolean};
type Evidence={cluster_modes?:Cluster[];refined_weak?:RefinedWeak;source_mesh?:SourceMesh[];third_launch?:LaunchRow[];radiation?:RadiationRow[];weak_modes:Weak[];pending_full_domain_modes:{resolution:number;grid_offset_cells:number;completed_extinction_stages?:number;measured_single_stages?:{identity_pass:boolean;overlaps:number[]}[]}[];periodic:Step[];open:OpenStep[];pending_matched:unknown[];tidy:Guide[];excluded_port:string;
  flux_calibrated:(Direction&{mesh:number;span_um:number;field_T:number;calibrated_T:number;mpb_T:number})[]};
const endpoint='/api/modes/vector-eme/benchmarks';
const power=(n:number)=>n.toExponential(3);
const complex=(v:number[])=>v[0].toPrecision(5)+(v[1]<0?' − ':' + ')+Math.abs(v[1]).toPrecision(5)+'i';
const decimal=(n:number|null,digits=4)=>n===null?'—':n.toFixed(digits);
const percent=(n:number|null)=>n===null?'—':(100*n).toFixed(2)+'%';
const widths=(r:{widths_nm:number[]})=>r.widths_nm.join(' → ');
const gateNames:Record<string,string>={straight:'straight reference',late:'duration',mesh_and_window:'mesh and window',
  through_power:'through power',through_phase:'port phase',reflect_resolved:'reflection above noise',reflect_complex:'complex reflection',
  reflect_relative:'relative reflection',identities:'field identity',straight_through:'straight transmission',straight_backward:'backward launch',
  native_launch_fraction:'guided fraction',aperture:'aperture',weak_r_resolved:'reflection above noise',weak_r_abs:'complex reflection',weak_r_relative:'relative reflection'};
const failed=(gates:Gates)=>Object.entries(gates).filter(([,v])=>v!==true).map(([k,v])=>(gateNames[k]??k)+(v===null?' (pending)':'')).join(', ')||'Passed';

export function VectorEmeEvidence(){
  const [opened,setOpened]=useState(false),[data,setData]=useState<Evidence>(),[error,setError]=useState('');
  const [pol,setPol]=useState('TE'),[geometry,setGeometry]=useState('Matched material'),[method,setMethod]=useState('Single index target');
  useEffect(()=>{
    if(!opened||data)return;
    let current=true;
    setError('');
    request<Evidence>(endpoint).then(value=>{if(current)setData(value);}).catch(e=>{if(current)setError(e.message);});
    return ()=>{current=false;};
  },[opened,data]);
  const rows=data?.periodic.filter(r=>r.pol===pol&&r.geometry===geometry)??[];
  const openRows=data?.open.filter(r=>r.pol===pol)??[];
  const guides=data?.tidy.filter(r=>r.method===method)??[];
  return <details className="vector-evidence" aria-label="Independent waveguide evidence" onToggle={e=>setOpened(e.currentTarget.open)}>
    <summary>Measured agreement with Meep and Tidy3D</summary>
    {opened&&!data&&(error?<p role="alert">{error}</p>:<p role="status">Reading local measurements…</p>)}
    {opened&&data&&<>
      <h4>Silicon width step at 1.55 µm</h4>
      <p>A 220 nm high core changes between 500 and 460 nm in uniform oxide. Both solvers use reference planes 1.25 µm from the junction. Each Meep direction has its own straight-guide reference.</p>
      <div className="vector-evidence-controls">
        <label>Step polarization<select value={pol} onChange={e=>setPol(e.target.value)}><option value="TE">Quasi-TE</option><option value="TM">Quasi-TM</option></select></label>
        <label>Meep geometry<select value={geometry} onChange={e=>setGeometry(e.target.value)}><option>Matched material</option><option>Prism and block</option></select></label>
      </div>
      <p>{geometry==='Matched material'?'The same continuous material function defines the device and reference. Their sampled terminal and central core maps agreed at both primary meshes.':'The original native prism and rectangular reference gave different permittivity at some terminal cells.'}</p>
      <div className="vector-evidence-table" role="region" aria-label="Periodic step measurements" tabIndex={0}><table>
        <caption>Periodic 3 µm transverse cell · 64-mode EME</caption>
        <thead><tr><th>Cells/µm</th><th>Width (nm)</th><th>Meep R · E/H</th><th>Meep R · MPB</th><th>EME R</th><th>Through phase Δ · ports / junction (rad)</th><th>Unmet checks</th></tr></thead>
        <tbody>{rows.map(r=><tr key={r.mesh+'-'+widths(r)}><td>{r.mesh}</td><th scope="row">{widths(r)}</th><td>{power(r.meep_R)}</td><td data-step-mpb>{power(r.mpb_R)}</td>
          <td>{power(r.eme_R)}</td><td>{decimal(r.port_phase_rad)} / {decimal(r.junction_phase_rad)}</td><td>{failed(r.gates)}</td></tr>)}</tbody></table></div>
      {geometry==='Matched material'&&data.pending_matched.length>0&&<p role="status">Some material-matched groups are still awaiting a published measurement.</p>}
      <p>R is reflected power in the incident mode. Meep reports both a signed electric/magnetic field projection and native MPB mode decomposition. The junction phase removes independently measured propagation in the leads.</p>
      <details><summary>Signed reference-plane coefficients</summary>
        <p>The electric field at the center of each straight reference sets the modal phase. The repeatability floor is measured in reflection amplitude.</p>
        <div className="vector-evidence-table" role="region" aria-label="Measured signed modal amplitudes" tabIndex={0}><table>
          <thead><tr><th>Cells/µm</th><th>Width (nm)</th><th>Meep r</th><th>EME r</th><th>Meep t</th><th>EME t</th><th>Δφ(t), rad</th><th>r floor</th></tr></thead>
          <tbody>{rows.map(r=><tr key={r.mesh+'-'+widths(r)}><td>{r.mesh}</td><th scope="row">{widths(r)}</th>
          {['measured_plane_r','EME_plane_r','measured_plane_t','EME_plane_t'].map(key=><td key={key}>{complex(r.plane_coefficients[key])}</td>)}
          <td>{decimal(r.signed_through_phase_delta_rad,5)}</td><td>{power(r.uncertainty_amplitude)}</td></tr>)}</tbody></table></div>
      </details>
      {geometry==='Matched material'&&data.flux_calibrated.some(v=>v.pol===pol)&&<details><summary>Through-power normalization</summary>
        <div className="vector-evidence-table" role="region" aria-label="Through-power normalization" tabIndex={0}><table><caption>Straight-guide power calibration per end</caption>
        <thead><tr><th>Cells/µm</th><th>Cell (µm)</th><th>Width (nm)</th><th>Field T</th><th>Calibrated T</th><th>Native MPB T</th></tr></thead><tbody>
        {data.flux_calibrated.filter(r=>r.pol===pol).map(r=><tr key={r.mesh+'-'+r.span_um+widths(r)}><td>{r.mesh}</td><td>{r.span_um}</td><th scope="row">{widths(r)}</th>
        <td>{decimal(r.field_T,6)}</td><td>{decimal(r.calibrated_T,6)}</td><td>{decimal(r.mpb_T,6)}</td></tr>)}</tbody></table></div></details>}
      <h4>Open 6 µm transverse cell</h4>
      {openRows.length>0?<><p>The 24-cell/µm test uses 0.5 µm transverse absorbers. The three columns compare square monitor apertures in the same cell. Open EME uses three retained modes.</p>
        <div className="vector-evidence-table" role="region" aria-label="Open step measurements" tabIndex={0}><table><caption>Meep native modal reflection and open EME</caption><thead><tr>
        <th>Width (nm)</th>{openRows[0].apertures.map(a=><th key={a.aperture_um}>{a.aperture_um} µm R</th>)}<th>EME R</th><th>Unmet checks</th></tr></thead><tbody>
        {openRows.map(r=><tr key={widths(r)}><th scope="row">{widths(r)}</th>{r.apertures.map(a=><td key={a.aperture_um} data-open-r>{power(a.mpb_R)}</td>)}<td>{power(r.eme_R)}</td><td>{failed(r.gates)}</td></tr>)}</tbody></table></div>
        </>:<p>The independent absorber and aperture comparison is awaiting a published measurement.</p>}
      <p>{data.excluded_port}</p>
      <h4>Absorption in the open silicon guide</h4>
      <p>The local Tidy3D CPU mode solver used the same 500 × 220 nm core and 0.4 µm absorbers. The material-induced power attenuation α compares core extinction coefficients of 0 and 0.001. Assigning α to the target mode requires both measured fields to identify it. The default local geometry used point-sampled dielectric boundaries.</p>
      <label>Mode selection<select value={method} onChange={e=>setMethod(e.target.value)}>{Array.from(new Set(data.tidy.map(r=>r.method))).map(m=><option key={m}>{m}</option>)}</select></label>
      <div className="vector-evidence-table" role="region" aria-label="Local Tidy3D measurements" tabIndex={0}><table>
        <caption>Quasi-TM comparison · normalized E/H overlap must reach 0.95</caption>
        <thead><tr><th>Cells/µm</th><th>Cell (µm)</th><th>Grid offset (cells)</th><th>Candidate Re(nₑff)</th><th>Mode α (µm⁻¹)</th><th>Minimum E/H overlap</th><th>Field identity</th><th>Native Δn / Δα</th></tr></thead>
        <tbody>{guides.map(r=><tr key={r.mesh+'-'+r.span_um+'-'+r.offset_cells}><th scope="row">{r.mesh}</th><td>{r.span_um}</td><td>{r.offset_cells}</td><td>{decimal(r.neff,6)}</td>
          <td data-mode-attenuation>{r.mode_assigned_alpha_per_um===null?r.field_status:decimal(r.mode_assigned_alpha_per_um,7)}</td><td data-field-overlap>{decimal(r.identity)}</td><td data-field-status>{r.field_status}</td><td>{r.field_status==='Withheld'?'Withheld':percent(r.index_error)+' / '+percent(r.loss_error)}</td></tr>)}</tbody></table></div>
      <p>{method==='Single index target'?'The 28-cell/µm index-targeted solution is orthogonal to the native quasi-TM field. Its index and loss differences compare different modes.':method==='Mirror-symmetry tracking'?'The solver uses the physical quasi-TM mirror symmetries of the centered core. The neutral-grid control checks its mode against the full-domain solution.':method==='Shared interface tensor'?'The two independent Maxwell solvers use the same analytical subcell material rule. Every complex diagonal permittivity sample was verified before propagation. This control isolates numerical solver differences.':'Tracking ranks four independently solved modes by measured field overlap. Grid offsets move the sampling lines while the physical silicon dimensions stay fixed.'} A dash indicates an unavailable same-mesh comparison or field-identity test.</p>
      {method==='Field tracking'&&data.pending_full_domain_modes?.length>0&&<p role="status">{data.pending_full_domain_modes.map(r=>{
        const field=r.measured_single_stages?.[0];
        return <span key={r.resolution+'-'+r.grid_offset_cells}>{r.resolution} cells/µm · {r.completed_extinction_stages??0}/2 extinction runs recorded.
          {field&&!field.identity_pass&&' The completed run missed the target field. Its best E/H overlap was '+Math.max(...field.overlaps).toFixed(6)+'.'} </span>;
      })}</p>}
      {method==='Field tracking'&&Boolean(data.cluster_modes?.length)&&<details><summary>Could a different combination of the four fields recover the guide mode?</summary>
        <p>The upper bound allows arbitrary linear combinations of all four candidates, with electric and magnetic fields combined independently. A value below 0.95 excludes recovery within this set. The calculation uses the original 2 × 1.2 µm physical comparison aperture.</p>
        <div className="vector-evidence-table" role="region" aria-label="Four-mode field bounds" tabIndex={0}><table><caption>Measured basis-independent E/H overlap limits</caption>
          <thead><tr><th>Cells/µm</th><th>Offset (cells)</th><th>Core extinction</th><th>Best candidate</th><th>Upper bound</th><th>Guide recovery</th></tr></thead>
          <tbody>{data.cluster_modes!.map(r=><tr key={[r.mesh,r.offset_cells,r.extinction].join('/')}><th scope="row">{r.mesh}</th><td>{r.offset_cells}</td><td>{r.extinction}</td>
            <td>{decimal(r.best_candidate,6)}</td><td data-field-bound>{decimal(r.upper_bound,6)}</td><td>{r.rotation_excluded?'Excluded':'Compatible'}</td></tr>)}</tbody></table></div>
      </details>}
      <details><summary>Signed complex propagation indices</summary>
        <p>Each pair uses the exp(iβx − iωt) convention. The measured change in Im(nₑff) removes residual lossless boundary leakage when calculating material attenuation.</p>
        <div className="vector-evidence-table" role="region" aria-label="Measured complex indices" tabIndex={0}><table><thead><tr>
          <th>Cells/µm</th><th>Cell (µm)</th><th>Offset (cells)</th><th>Im(nₑff), k = 0</th><th>Im(nₑff), k = 0.001</th><th>Field identity</th>
        </tr></thead><tbody>{guides.map(r=><tr key={r.mesh+'-'+r.span_um+'-'+r.offset_cells}><th scope="row">{r.mesh}</th><td>{r.span_um}</td><td>{r.offset_cells}</td>
          <td>{power(r.neff_by_extinction[0][1])}</td><td>{power(r.neff_by_extinction[1][1])}</td><td>{r.field_status}</td></tr>)}</tbody></table></div>
      </details>
      {data.weak_modes?.length>0&&<details><summary>Independent near-cutoff port identification</summary>
        <p>IsoPhotonIX and local Tidy3D measured the weak third guide mode. The junction continuity check determines whether its scattering phase is qualified.</p>
        <div role="region" aria-label="Measured near-cutoff port fields" className="vector-evidence-table" tabIndex={0}><table><thead><tr>
          <th>Core (nm)</th><th>Window (µm)</th><th>IsoPhotonIX nₑff</th><th>Tidy3D nₑff</th><th>E/H overlap</th><th>Continuity error</th><th>Phase</th>
        </tr></thead><tbody>{data.weak_modes.map(r=><tr key={r.width_um+'-'+r.window_um}><th scope="row">{Math.round(r.width_um*1000)}</th>
          <td>{r.window_um}</td><td>{complex(r.native_n)}</td><td>{complex(r.tidy_n)}</td><td data-weak-overlap>{r.EH_overlap.toFixed(6)}</td>
          <td>{percent(r.native_continuity)}</td><td>{r.scattering_phase_status}</td></tr>)}</tbody></table></div>
      </details>}
      {Boolean(data.radiation?.length)&&<details><summary>Radiation basis and third-mode continuity</summary>
        <p>Three physical terminal modes were fixed while additional computed modes were included at the junction. The continuity limit is 10% for each incident direction.</p>
        <div role="region" aria-label="Measured radiation basis convergence" className="vector-evidence-table" tabIndex={0}><table>
          <thead><tr><th>Window (µm)</th><th>Extra modes</th><th>Left incidence</th><th>Right incidence</th><th>Result</th></tr></thead>
          <tbody>{data.radiation!.map(r=><tr key={r.window_um+'-'+r.auxiliary}><th scope="row">{r.window_um}</th><td>{r.auxiliary}</td>
            <td data-radiation-left>{r.third_left===null?'—':percent(r.third_left)}</td><td>{r.third_right===null?'—':percent(r.third_right)}</td><td>{r.status}</td></tr>)}</tbody>
        </table></div>
      </details>}
      {Boolean(data.third_launch?.length)&&<details><summary>Independent Meep source and propagation checks</summary>
        <p>Both launches target the same third port field. A guided source needs a phase index above the silica light line of 1.457737. The 5 µm aperture straight-run power tolerance is 2% and the minimum modal fraction is 98%.</p>
        <div role="region" aria-label="Independent guided source admission" className="vector-evidence-table" tabIndex={0}><table>
          <thead><tr><th>Width (nm)</th><th>Source nₑff</th><th>Field overlap</th><th>Source</th><th>Output modal fraction</th><th>Straight power</th></tr></thead>
          <tbody>{data.third_launch!.map(r=><tr key={r.width_nm}><th scope="row">{r.width_nm}</th><td>{r.real_n.toFixed(6)}</td><td>{r.overlap.toFixed(6)}</td>
            <td data-native-launch>{r.admitted?'Admitted':'Withheld'}</td><td>{percent(r.straight_purity)}</td><td>{percent(r.straight_through)}{r.straight_ok===false?' · failed':''}</td></tr>)}</tbody>
        </table></div>
      </details>}
      {Boolean(data.source_mesh?.length)&&<details><summary>Native source mesh and aperture</summary>
        <p>The signed index difference from bulk silica shows which side of cutoff each measured source occupies.</p>
        <div role="region" aria-label="Measured native source cutoff" className="vector-evidence-table" tabIndex={0}><table>
          <thead><tr><th>Width (nm)</th><th>Cells/µm</th><th>Aperture (µm)</th><th>Index above silica</th><th>Field overlap</th><th>Launch</th></tr></thead>
          <tbody>{data.source_mesh!.map(r=><tr key={r.width_nm+'-'+r.mesh+'-'+r.span_um}><th scope="row">{r.width_nm}</th><td>{r.mesh}</td>
            <td>{r.aperture_um}</td><td data-light-line-difference>{r.light_line_surplus.toFixed(6)}</td><td>{r.E_H_overlap.toFixed(6)}</td><td>{r.admitted?'Admitted':'Withheld'}</td></tr>)}</tbody>
        </table></div>
      </details>}
      {Boolean(data.refined_weak?.straights.length)&&<details><summary>Matched 3D third-mode step at 32 cells/µm</summary>
        <p>The native Meep straight guides test input purity and transmitted power before the width change. Both methods use the same physical planes 1.25 µm from the step. A local field-continuity residual above 10% keeps a channel unqualified.</p>
        <div role="region" aria-label="Refined Meep straight controls" className="vector-evidence-table" tabIndex={0}><table>
          <thead><tr><th>Width (nm)</th><th>Meep steps</th><th>CPU time (s)</th><th>Output mode fraction</th><th>Straight power</th><th>Control</th></tr></thead>
          <tbody>{data.refined_weak!.straights.map(r=><tr key={r.width_nm}><th scope="row">{r.width_nm}</th><td>{r.steps}</td><td>{r.cpu_seconds.toFixed(1)}</td>
            <td>{percent(r.native_purity)}</td><td data-fine-through>{percent(r.through_power)}</td><td>{r.qualified?'Passed':'Failed'}</td></tr>)}</tbody>
        </table></div>
        {Boolean(data.refined_weak!.junction.length)&&<div role="region" aria-label="Matched open EME junction" className="vector-evidence-table" tabIndex={0}><table>
          <thead><tr><th>Input width (nm)</th><th>Plane distance (µm)</th><th>24→32 mesh |Δt|</th><th>E/H discontinuity</th></tr></thead>
          <tbody>{data.refined_weak!.junction.map(r=><tr key={r.width_nm+'-'+r.half_length_um}><th scope="row">{r.width_nm}</th>
            <td>{r.half_length_um}</td><td>{decimal(r.complex_through_mesh_change,5)}</td><td data-fine-continuity>{percent(r.continuity)}</td></tr>)}</tbody>
        </table></div>}
        {Boolean(data.refined_weak!.lower_bounds?.length)&&<details><summary>Smallest possible field mismatch in each basis</summary>
          <p>Two independent matrix calculations give the smallest discontinuity possible with the measured outgoing fields. A result above 10% means that changing their amplitudes alone cannot qualify the port.</p>
          <div role="region" aria-label="Measured lower bounds on field mismatch" className="vector-evidence-table" tabIndex={0}><table>
            <thead><tr><th>Cells/µm</th><th>Window (µm)</th><th>Extra modes</th><th>Symmetry-matched extras (500 / 460 nm)</th><th>500 nm input</th><th>460 nm input</th><th>Outer cladding share (500 / 460 nm)</th></tr></thead>
            <tbody>{data.refined_weak!.lower_bounds!.map(r=><tr key={r.mesh+'-'+r.span_um+'-'+r.auxiliary}><th scope="row">{r.mesh}</th><td>{r.span_um}</td>
              <td>{r.auxiliary}</td><td>{r.matching_weak_sector?.map(n=>n??'—').join(' / ')??'—'}</td><td data-basis-lower-left>{percent(r.bounds[0])}</td><td>{percent(r.bounds[1])}</td>
              <td>{percent(r.outer_cladding[0])} / {percent(r.outer_cladding[1])}</td></tr>)}</tbody>
          </table></div>
        </details>}
        {Boolean(data.refined_weak!.scattering.length)&&<div role="region" aria-label="Bilateral third-mode measurements" className="vector-evidence-table" tabIndex={0}><table>
          <thead><tr><th>Input width (nm)</th><th>Meep T</th><th>EME T</th><th>Meep R</th><th>EME R</th><th>Reflection amplitude floor</th><th>Diagnostic Δphase (rad)</th><th>Qualification</th></tr></thead>
          <tbody>{data.refined_weak!.scattering.map(r=><tr key={r.input_width_nm}><th scope="row">{r.input_width_nm}</th>
            <td>{percent(r.meep_T)}</td><td>{percent(r.eme_T)}</td><td>{power(r.meep_R)}</td><td>{power(r.eme_R)}</td>
            <td>{power(r.reflection_floor)}</td><td>{decimal(r.signed_phase_difference_rad,5)}</td><td data-fine-scattering>{r.qualified?'Passed':'Withheld'}</td></tr>)}</tbody>
        </table></div>}
        {Boolean(data.refined_weak!.sector_radiation?.length)&&<details><summary>Additional measured modes with the weak port symmetry</summary>
          <p>The 500 and 460 nm terminals each use their own finite-height Maxwell solve. Only independently resolved outgoing fields that meet the original absorber, flux and overlap checks enter this comparison.</p>
          <div role="region" aria-label="Symmetry-selected radiation convergence" className="vector-evidence-table" tabIndex={0}><table>
            <thead><tr><th>Search</th><th>Window (µm)</th><th>Original extras</th><th>New admitted (500 / 460 nm)</th><th>New per side</th><th>E/H mismatch (500 / 460 nm)</th><th>Smallest possible (500 / 460 nm)</th></tr></thead>
            <tbody>{data.refined_weak!.sector_radiation!.map(r=><tr key={r.campaign+'-'+r.span_um+'-'+r.new_modes}><th scope="row">{r.campaign}</th><td>{r.span_um}</td><td>{r.original_auxiliary}</td>
              <td>{r.admitted.join(' / ')}</td><td>{r.new_modes}</td><td data-targeted-residual>{r.residual.map(percent).join(' / ')}</td><td>{r.bound.map(percent).join(' / ')}</td></tr>)}</tbody>
          </table></div>
        </details>}
        {Boolean(data.refined_weak!.reciprocity?.length)&&<details><summary>Forward and reverse transmission in reciprocal port units</summary>
          <p>Each direction is weighted by the unconjugated electric and magnetic surface integral of its output mode. The relative difference is invariant under independent port-phase changes.</p>
          <div role="region" aria-label="Measured reciprocal transmission" className="vector-evidence-table" tabIndex={0}><table>
            <thead><tr><th>Method</th><th>Aperture (µm)</th><th>Raw |Δt|</th><th>Weighted relative difference</th><th>Weighted Δphase (rad)</th></tr></thead>
            <tbody>{data.refined_weak!.reciprocity!.map(r=><tr key={r.method+'-'+r.aperture_um}><th scope="row">{r.method}</th><td>{r.aperture_um??'Full grid'}</td>
              <td>{power(r.raw_complex_difference)}</td><td data-reciprocal-residual>{power(r.weighted_relative_difference)}</td><td>{decimal(r.weighted_phase_rad,5)}</td></tr>)}</tbody>
          </table></div>
        </details>}
      </details>}
      <a href={endpoint+'?archive=true'} download="vector-waveguide-evidence.zip">Download measured records and offline Python / notebook review</a>
    </>}
  </details>;
}
