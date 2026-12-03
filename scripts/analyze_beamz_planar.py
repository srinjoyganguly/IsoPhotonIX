"""Compare saved BeamZ measurements with independent native Meep and open-slab dispersion."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from backend.beamz_planar_results import read_arrays


def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def matrix(directory,r):
    ref,dev=[np.load(directory/('meep-'+role+'-r'+str(r)+'.npz')) for role in ('straight','gap')]
    a,b=ref['coefficients'],dev['coefficients'];incident=a[:,0,:,0]
    t=b[:,1,:,0]/incident;reflect=(b[:,0,:,1]-a[:,0,:,1])/incident;straight=a[:,1,:,0]/incident
    point=ref['center_ez'][:,1]/ref['center_ez'][:,0]
    out=dict(r=reflect[-1],t=t[-1],straight=straight[-1],center=point[-1],late=float(max(np.max(abs(v[0]-v[1])) for v in (t,reflect,straight))))
    for role in ('straight','gap'):
        p=directory/('meep-'+role+'-r'+str(r)+'.npz');meta=json.loads(p.with_suffix('.json').read_bytes())
        assert digest(p)==meta['sha256']
        out[role+'_receipt']=meta
    ref.close();dev.close();return out


def analyze(folder):
    rows=[];data={};transfers={}
    for kind,ref in [('straight','meep'),('gap','meep'),('extended-gap','meep-extended'),('small-gap','meep-small'),('patterned',None)]:
        for r in (24,48):
            p=folder/(kind+'-r'+str(r));m=json.loads((p/'metadata.json').read_bytes());cfg=m['config']
            a=read_arrays(p,cfg,m);s=m['geometry_summary'];key=(kind,r);data[key]=a
            record=dict(design=kind,resolution=r,shape_xy=s['grid_xy'],timings=m['timings'],archive_sha256=digest(p/'arrays.npz'),
                configuration_sha256=digest(p/'config.json'),wavelength_um=a['wavelength_um'].tolist(),valid=a['valid_bin'].tolist(),
                native_field_frames=a['device_frame_times_fs'].tolist(),native_modal_planes_x_um=m['amplitude_planes_x_um'],
                electric_sampling_planes_x_um=s['planes_x_um'],T=(abs(a['transmission'])**2).tolist(),R=(abs(a['reflection'])**2).tolist(),
                through_complex=[[v.real,v.imag] for v in a['transmission']],reflection_complex=[[v.real,v.imag] for v in a['reflection']],
                reconstruction_residual=a['maximum_residual'].tolist(),maximum_condition=a['maximum_condition'].tolist(),late_change=a['late_change'].tolist(),
                straight_phase_error_rad=a['reference_phase_error_rad'].tolist(),straight_power_error=(abs(a['reference_through'])**2-1).tolist(),
                straight_point_vs_mode_phase_rad=a['center_modal_difference_rad'].tolist())
            if ref:
                measured=matrix(folder/ref,r);L=s['planes_x_um'][1]-s['planes_x_um'][0]
                branch=np.rint((2*np.pi*a['analytic_neff']*L/a['wavelength_um']-np.angle(a['reference_through']))/(2*np.pi))
                beta=(np.angle(a['reference_through'])+2*np.pi*branch)/L
                T,R=(measured['straight'],np.zeros_like(measured['t'])) if kind=='straight' else (measured['t'],measured['r'])
                use=np.abs(R)**2>.001
                native_phase=np.angle(a['reflection'][use]/R[use])
                translated_phase=np.angle(a['reflection'][use]*np.exp(1j*beta[use]/r)/R[use])
                record['independent_meep']={k:measured[k] for k in ('straight_receipt','gap_receipt','late')}
                record['independent_meep'].update(T=(abs(T)**2).tolist(),R=(abs(R)**2).tolist(),
                    beamz_minus_meep_T=(abs(a['transmission'])**2-abs(T)**2).tolist(),beamz_minus_meep_R=(abs(a['reflection'])**2-abs(R)**2).tolist(),
                    through_phase_difference_rad=np.angle(a['transmission']/T).tolist(),reflection_comparison_bins=np.flatnonzero(use).tolist(),
                    native_reflection_phase_difference_rad=native_phase.tolist(),measured_straight_beta_per_um=beta.tolist(),
                    electric_plane_reflection_phase_difference_rad=translated_phase.tolist())
            rows.append(record)
        coarse,fine=data[kind,24],data[kind,48];t0,t1=coarse['transmission'],fine['transmission'];r0,r1=coarse['reflection'],fine['reflection']
        transfers[kind]=dict(power_change=max(np.max(abs(abs(t1)**2-abs(t0)**2)),np.max(abs(abs(r1)**2-abs(r0)**2))),
            max_through_phase_rad=np.max(abs(np.angle(t1/t0))),both_meshes_projection_qualified=bool(np.all(coarse['valid_bin']&fine['valid_bin'])))
    for r in (24,48):
        p=data['patterned',r];q=data['small-gap',r]
        changed=int(np.count_nonzero(abs(p['device_epsilon']-q['device_epsilon'])>1e-6))
        record=next(x for x in rows if x['design']=='patterned' and x['resolution']==r)
        record['patterned_control']=dict(changed_dielectric_cells=changed,relative_l2_Ez_frames=float(np.linalg.norm(p['device_frames']-q['device_frames'])/np.linalg.norm(q['device_frames'])),
            maximum_through_power_change=float(np.max(abs(abs(p['transmission'])**2-abs(q['transmission'])**2))))
        if changed<=0 or record['patterned_control']['relative_l2_Ez_frames']<=.001:raise ValueError('Native patterned design did not affect the dielectric and propagated fields.')
    protocols=[ROOT/'docs/verification'/name for name in ('beamz-planar-protocol.json','beamz-planar-aperture-protocol.json','beamz-planar-small-gap-protocol.json')]
    gates=json.loads(protocols[0].read_bytes())['primary_gates']
    by_design={}
    def check_peak(values,limit):
        measured=float(np.max(np.abs(values),initial=0))
        return {'measured':measured,'limit':limit,'pass':measured<=limit}
    for kind,mesh in transfers.items():
        selected=[row for row in rows if row['design']==kind]
        fine=next(row for row in selected if row['resolution']==48)
        tests={'all_native_projections':{'pass':mesh['both_meshes_projection_qualified']},
               'straight_phase':check_peak(fine['straight_phase_error_rad'],gates['straight_finest_max_phase_error_rad']),
               'straight_power':check_peak(fine['straight_power_error'],gates['straight_power_tolerance']),
               'straight_point_vs_mode':check_peak(fine['straight_point_vs_mode_phase_rad'],gates['reference_through_modal_vs_pointfield_phase_rad']),
               'mesh_power':check_peak(mesh['power_change'],gates['gap_mesh_absolute_power_difference']),
               'mesh_through_phase':check_peak(mesh['max_through_phase_rad'],gates['gap_mesh_through_phase_difference_rad'])}
        other=fine.get('independent_meep')
        if other:
            tests['meep_through_phase']=check_peak(other['through_phase_difference_rad'],gates['gap_finest_vs_independent_meep_through_phase_rad'])
            tests['meep_T']=check_peak(other['beamz_minus_meep_T'],gates['gap_finest_vs_independent_meep_abs_power'])
            tests['meep_R']=check_peak(other['beamz_minus_meep_R'],gates['gap_finest_vs_independent_meep_abs_power'])
        by_design[kind]={'pass':all(value['pass'] for value in tests.values()),'checks':tests,'independent_meep_available':bool(other)}
    return dict(schema='isophotonix-beamz-planar-physics-v1',protocols={p.name:digest(p) for p in protocols},
        qualification_by_design=by_design,
        native_execution='BeamZ 0.6.2 JAX CPU in separate environment. Material construction, mode solving and modal decomposition include host work. Independent Meep 1.35 FDTD and overlap monitor.',
        phase='Native BeamZ left-launched fundamental model uses +x, exp(+i beta x-i omega t). Compared native r to Meep at physically equivalent reference planes using r_beamz * exp(i beta dx); beta is obtained from measured straight transmission and the known open-slab phase branch, without a fitted offset. The r24/r48 residual phase after that physical correction is reported even where the projected model itself is unqualified.',
        scope='Left-launched planar fundamental transfer. Two-port reciprocity, arbitrary higher-order radiation channels, commercial device phase and finite-height 3D equivalence are outside these results.',
        mesh_comparisons=transfers,rows=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);p.add_argument('receipt',type=Path);a=p.parse_args()
    report=analyze(a.folder);a.receipt.write_text(json.dumps(report,indent=2,allow_nan=False)+chr(10));print(report['mesh_comparisons'])
