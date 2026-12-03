"""Score wider planar BeamZ fields against independent Meep, including a null-noise floor."""
import argparse
import json
from pathlib import Path

import numpy as np

from backend.beamz_planar_results import read_arrays
from scripts.analyze_beamz_planar import digest, matrix
from scripts.measure_beamz_wide import CASES, MESHES

ROOT=Path(__file__).resolve().parents[1]


def score(folder):
    protocol=ROOT/'docs/verification/beamz-wide-weak-protocol.json'
    primary=json.loads((ROOT/'docs/verification/beamz-planar-protocol.json').read_text())['primary_gates']
    rows={}; pairs={}
    for mesh in MESHES:
        for kind in CASES:
            directory=folder/f'{kind}-r{mesh}'
            cfg=json.loads((directory/'config.json').read_text())
            meta=json.loads((directory/'metadata.json').read_text())
            if meta['config']!=cfg or cfg['device']!='cpu' or not np.isclose(meta['geometry_summary']['width_um'],1.5):
                raise ValueError('Native BeamZ receipt differs from the widened CPU design.')
            d=read_arrays(directory,cfg,meta)
            q=matrix(directory,mesh)
            length,index=CASES[kind]
            for side in ('straight_receipt','gap_receipt'):
                marker=q[side]
                if marker['width_um']!=1.5 or marker['mesh']!=mesh or marker['gap_um']!=(length if side=='gap_receipt' else 0.) or marker['fill_index']!=(index if side=='gap_receipt' else None):
                    raise ValueError('Independent source geometry or mesh differs from the registered device.')
            T,R=d['transmission'],d['reflection']
            a,b=q['t'],q['r']
            tdelta=abs(T)**2-abs(a)**2
            rdelta=abs(R)**2-abs(b)**2
            phase_delta=np.angle(T*a.conj())
            valid=d['valid_bin']
            late=d['late_change']
            # Register reflection at the common Meep electric plane, as in the original fixture.
            separation=cfg['output_plane_x_um']-cfg['input_plane_x_um']
            phi=np.angle(d['reference_through'])
            order=np.rint((2*np.pi*d['analytic_neff']*separation/d['wavelength_um']-phi)/(2*np.pi))
            beta=(phi+2*np.pi*order)/separation
            reflected=R*np.exp(1j*beta/mesh)
            eligible=valid & d['reflection_phase_valid'] & (abs(b)**2>.001)
            comparisons={key:np.asarray(value).tolist() for key,value in {
                'T_BeamZ':abs(T)**2,'T_Meep':abs(a)**2,'R_BeamZ':abs(R)**2,'R_Meep':abs(b)**2,
                'abs_r_BeamZ':abs(R),'abs_r_Meep':abs(b),'delta_T':tdelta,'delta_R':rdelta,
                'delta_abs_r':abs(R)-abs(b),'through_phase_delta_rad':phase_delta,
                'backward_phase_mask':eligible,'late_BeamZ':late,
                'native_projection_valid':valid,'modal_fit_residual':d['maximum_residual']}.items()}
            comparisons['reflection_phase_delta_rad']=[float(p) if ok else None for p,ok in
                zip(np.angle(reflected*b.conj()),eligible)]
            checks={
                'both_time_windows':bool(np.all(late<=.002) and q['late']<=.002),
                'eligible_modes':bool(np.all(valid)),
                'power_vs_meep':bool(np.all(abs(tdelta)<=primary['gap_finest_vs_independent_meep_abs_power'])
                                     and np.all(abs(rdelta)<=primary['gap_finest_vs_independent_meep_abs_power'])),
                'through_phase_vs_meep':bool(np.all(abs(phase_delta)<=primary['gap_finest_vs_independent_meep_through_phase_rad']))}
            if mesh==max(MESHES):
                checks['straight_phase']=bool(np.all(abs(d['reference_phase_error_rad'])<=primary['straight_finest_max_phase_error_rad']))
                checks['straight_power']=bool(np.all(abs(abs(d['reference_through'])**2-1)<=primary['straight_power_tolerance']))
                checks['straight_Ez_vs_mode']=bool(np.all(abs(d['center_modal_difference_rad'])<=primary['reference_through_modal_vs_pointfield_phase_rad']))
            if kind=='null':
                checks['null_r_floor']=bool(max(np.max(abs(b)),np.max(abs(R)))<=.001)
            if kind=='weak':
                checks['weak_abs_r_matches']=bool(np.all(abs(abs(R)-abs(b))<=.003))
            through=[(float(v.real),float(v.imag)) for v in T]
            rows[kind,mesh]=dict(design=kind,cells_per_um=mesh,wavelength_um=d['wavelength_um'].tolist(),
                native_arrays_sha256=digest(directory/'arrays.npz'),config_sha256=digest(directory/'config.json'),
                cells=meta['geometry_summary']['cells'],timings=meta['timings'],versions=meta['versions'],
                independent_meep={k:q[k] for k in ('straight_receipt','gap_receipt','late')},
                through_complex=through,**comparisons,checks=checks)
        weak,null=rows['weak',mesh],rows['null',mesh]
        for solver in ('BeamZ','Meep'):
            noise=np.maximum(null[f'abs_r_{solver}'],weak['late_BeamZ'] if solver=='BeamZ' else weak['independent_meep']['late'])
            weak[f'{solver}_five_times_noise_floor']=(5*noise).tolist()
            weak['checks'][f'{solver}_weak_detection']=bool(np.all(np.array(weak[f'abs_r_{solver}'])>5*noise))
    for kind in CASES:
        coarse,fine=(rows[kind,n] for n in MESHES)
        t0,t1=(np.array(row['through_complex']) for row in (coarse,fine))
        dt=np.angle((t1[:,0]+1j*t1[:,1])*(t0[:,0]-1j*t0[:,1]))
        dp=max(np.max(abs(np.array(coarse[k])-fine[k])) for k in ('T_BeamZ','R_BeamZ'))
        pairs[kind]=dict(max_abs_power_change=float(dp),through_phase_delta_rad=dt.tolist(),pass_mesh=bool(
            dp<=primary['gap_mesh_absolute_power_difference'] and np.all(abs(dt)<=primary['gap_mesh_through_phase_difference_rad'])))
    return dict(protocol_sha256=digest(protocol),native_solver='Explicit BeamZ JAX CPU and separate Meep/MPB CPU.',
        scope='Finite, lossless, scalar xy waveguides invariant along z. The backward phase floor is 0.001 in power. Cartesian projections can detect weaker amplitudes after control and independently measured time-window floors.',
        rows=list(rows.values()),mesh_pairs=pairs,
        all_registered_checks_pass=all(all(row['checks'].values()) for row in rows.values()) and all(row['pass_mesh'] for row in pairs.values()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path);p.add_argument('output',type=Path)
    args=p.parse_args()
    out=score(args.folder)
    with args.output.open('x') as f:json.dump(out,f,indent=2,allow_nan=False);f.write('\n')
    for row in out['rows']:
        print(row['design'],row['cells_per_um'],row['checks'])
