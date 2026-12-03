"""Evaluate real two-sided EME spectra, modal/mesh/segmentation convergence, exact limits and independent FDTD."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.eme_project import example_eme,physical
from backend.eme_engine import solve_wavelength


def summary(values,limit):
    peak=float(np.max(np.abs(values),initial=0))
    return {'maximum':peak,'limit':limit,'pass':peak<=limit}


def difference(a,b,power_gate,phase_gate):
    eligible=(abs(a)**2>.001)&(abs(b)**2>.001)
    return {'power':summary(abs(a)**2-abs(b)**2,power_gate),'nonweak_phase_rad':summary(np.angle(a[eligible]/b[eligible]),phase_gate),
            'eligible_phase_count':int(eligible.sum()),'weak_phase_count':int((~eligible).sum())}


def exact(w,kind):
    k0=2*np.pi/w;left=np.sqrt((1.5*k0)**2-(np.pi/4)**2);right=np.sqrt(((2. if kind=='fresnel' else 1.5)*k0)**2-(np.pi/4)**2)
    r=(left-right)/(left+right);t=2*np.sqrt(left*right)/(left+right)
    return np.array([[r*np.exp(2j*left),t*np.exp(1j*(left+right))],[t*np.exp(1j*(left+right)),-r*np.exp(2j*right)]])


def qualify(folder):
    folder.mkdir(parents=True,exist_ok=True)
    protocol=ROOT/'docs/verification/planar-eme-protocol.json';limits=json.loads(protocol.read_bytes());num=limits['numerical_gates'];ind=limits['meep_gates']
    comparisons=[];rec={};scat={};t0=time.perf_counter()
    for kind,count in [('uniform',1),('fresnel',1),('step',1),('taper',2),('taper',4),('taper',8),('taper',16)]:
        spec=example_eme(kind,count).model_dump();waves=spec['wavelength_um']
        for mesh in (24,48,96):
            for keep in (4,12,24,48):
                cfg={**spec,'resolution':mesh,'mode_count':keep};s=physical(cfg)
                sub=time.perf_counter()
                d=[solve_wavelength(s,w) for w in waves]
                elapsed=time.perf_counter()-sub;matrix=np.stack([v['s'] for v in d])
                key=(kind,count,mesh,keep);scat[key]=matrix
                row={'case':kind,'physical_taper_segments':count if kind=='taper' else None,'resolution':mesh,'retained_modes':keep,
                     'wavelength_um':waves,'s_real':matrix.real.tolist(),'s_imag':matrix.imag.tolist(),
                     'phase_valid':[(not v['reasons']) & (np.abs(v['s'])**2>.001) for v in d],
                     'pass_by_bin':[not v['reasons'] for v in d],'reasons':[v['reasons'] for v in d],
                     'maximum_interface_jump':max(float(np.max(v['interface_relative_jump'],initial=0)) for v in d),
                     'maximum_fundamental_reciprocity':max(v['reciprocity'] for v in d),
                     'maximum_all_channel_flux_error':max(np.max(v['all_channel_power_error']) for v in d),
                     'maximum_condition':max(v['condition'] for v in d),'retained_epoch_cpu_s':elapsed}
                row['phase_valid']=[mask.tolist() for mask in row['phase_valid']]
                if kind in ('uniform','fresnel'):
                    analytic=np.array([exact(w,kind) for w in waves])
                    row['exact_signed_complex']=summary(matrix-analytic,num['exact_uniform_and_fresnel_max_signed_complex'])
                meep=folder/'meep'/(kind+'-'+str(count)+'-r'+str(mesh)+'.json')
                if meep.is_file() and keep in (24,48):
                    measured=json.loads(meep.read_bytes())
                    for acquisition in measured['native_stages']:
                        for k in ('reference','device'):
                            receipt=acquisition[k]
                            candidates=[f for f in (folder/'meep').glob('*.npz') if f.with_suffix('.json').is_file() and json.loads(f.with_suffix('.json').read_bytes()).get('npz_sha256')==receipt['npz_sha256']]
                            if len(candidates)!=1 or hashlib.sha256(candidates[0].read_bytes()).hexdigest()!=receipt['npz_sha256']:
                                raise ValueError('Independent native DFT source was not recovered and checksum-verified.')
                    target=np.array(measured['s_real'])+1j*np.array(measured['s_imag'])
                    cmp=difference(matrix,target,ind['max_abs_power_difference_at_matched_fine_mesh'],ind['max_nonweak_wrapped_phase_difference_rad'])
                    cmp['native_time_window_pass']=all(measured['valid'])
                    cmp['native_evidence_sha256']=hashlib.sha256(meep.read_bytes()).hexdigest()
                    cmp['native_s_real']=measured['s_real'];cmp['native_s_imag']=measured['s_imag'];cmp['native_late_change']=measured['late_change']
                    cmp['native_field_sha256']=[{k:r[k]['npz_sha256'] for k in ('reference','device')} for r in measured['native_stages']]
                    row['meep']=cmp
                rec[key]=row
        fine=rec[kind,count,96,48]
        basis=difference(scat[kind,count,96,24],scat[kind,count,96,48],num['basis_24_to_48_power_change'],num['basis_24_to_48_nonweak_phase_rad'])
        mesh=difference(scat[kind,count,48,48],scat[kind,count,96,48],num['mesh_r48_to_r96_power_change'],num['mesh_r48_to_r96_nonweak_phase_rad'])
        comparisons.append({'case':kind,'segments':count,'r96_k48_eligibility':fine['pass_by_bin'],'mesh':mesh,'basis':basis})
    segmentation=[]
    for low,high in [(2,4),(4,8),(8,16)]:
        cmp=difference(scat['taper',low,96,48],scat['taper',high,96,48],num['mesh_r48_to_r96_power_change'],num['mesh_r48_to_r96_nonweak_phase_rad'])
        segmentation.append({'lower':low,'higher':high,'physical_geometry_changes':True,**cmp})
    # Complete basis on a small mesh separates a perfectly matched finite operator from its transverse discretization.
    cfg=example_eme().model_dump();cfg.update(resolution=12,mode_count=47)
    full=solve_wavelength(physical(cfg),1.55,True)
    modes=full['beta'];above=(modes.real>0).sum(axis=1)
    return {'schema':'isophotonix-planar-eme-measured-comparison-v1','protocol_sha256':hashlib.sha256(protocol.read_bytes()).hexdigest(),
            'procedure':'scripts/qualify_planar_eme.py','native_reference_procedure':'scripts/measure_planar_eme_meep.py',
            'cpu_wall_s':time.perf_counter()-t0,'boundary':'PEC y = ±2 µm, x reference planes ±1 µm, z invariant',
            'physics':'Complex coefficients from separately power-normalized fundamental modes incident from both ports. Higher propagating wall-confined modes and decaying modes explicitly retained. Weak phase comparisons require power >0.001 in both codes.',
            'full_basis_control':{'resolution':12,'transverse_unknowns':47,'retained_modes':47,'propagating_counts':above.tolist(),
                                  'evanescent_counts':(47-above).tolist(),'max_interface_jump':float(np.max(full['interface_relative_jump'])),
                                  'max_flux_error':float(np.max(full['all_channel_power_error']))},
            'matched_geometry_comparisons':comparisons,'physical_segmentation_comparisons':segmentation,'records':list(rec.values())}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);p.add_argument('receipt',type=Path);args=p.parse_args()
    report=qualify(args.folder);args.receipt.write_text(json.dumps(report,indent=2,allow_nan=False)+chr(10))
    print('Measured cases:',len(report['records']),'full basis:',report['full_basis_control'])
