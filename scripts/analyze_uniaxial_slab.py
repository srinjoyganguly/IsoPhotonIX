"""Recover the full native complex Jones channels and compare both polarizations to an independent slab."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from polarized_slab import slab_jones

ROOT=Path(__file__).resolve().parents[1]


def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def split(a):
    a=np.asarray(a)
    return {'real':a.real.tolist(),'imag':a.imag.tolist()}


def native_case(folder,case):
    raw=[];wave=None;max_unif=0.;timing={};hashes={}
    flux_r=[];flux_t=[];valid=[];drift_all=[]
    for pol,name in enumerate(('Ex','Ey')):
        group=folder/name
        with np.load(group/'vacuum.npz',allow_pickle=False) as ref, np.load(group/(case['name']+'.npz'),allow_pickle=False) as dev:
            hashes[name]={key:digest(p) for key,p in [('vacuum',group/'vacuum.npz'),('slab',group/(case['name']+'.npz'))]}
            wave=ref['wavelength_um'];assert np.array_equal(wave,dev['wavelength_um'])
            f=dev['final_dft'];empty=ref['final_dft']
            incident=empty[0,:,pol];through=empty[1,:,pol]
            drift=np.max(np.maximum(abs(f-dev['early_dft']),abs(empty-ref['early_dft']))
                        /np.maximum(abs(empty[:,:,pol,None]),1e-30),axis=(0,2))
            strong=(abs(incident)**2>1e-6*np.max(abs(incident)**2))&(abs(through)**2>1e-6*np.max(abs(through)**2))
            valid.append(strong & (drift<=1e-5) & np.all(ref['flux']>0,axis=0))
            drift_all.append(drift.tolist())
            k=2*np.pi/wave
            # The raw reference is observed at z=-1 and +1 um. Slab faces are ±0.5 um.
            r=(f[0]-empty[0])/incident[:,None]*np.exp(-2j*k*.5)[:,None]
            t=f[1]/through[:,None]*np.exp(1j*k*1.)[:,None]
            raw.append((r,t))
            flux_r.append(-dev['flux'][0]/ref['flux'][0]);flux_t.append(dev['flux'][1]/ref['flux'][1])
            for label,record in [('slab',dev),('vacuum',ref)]:
                timing[name+'_'+label]={k:record[k].item() for k in ('steps','elapsed_fs','wall_seconds')}
                max_unif=max(max_unif,float(record['transverse_dft_max_abs_deviation']))
    r=np.stack([x[0] for x in raw],axis=-1);t=np.stack([x[1] for x in raw],axis=-1)
    return wave,r,t,np.array(flux_r).T,np.array(flux_t).T,np.array(valid).all(axis=0),drift_all,timing,hashes,max_unif


def evaluate(state,protocol,*,meshes=None):
    cfg=json.loads(protocol.read_bytes());q=cfg['slab'];g=q['gates']
    meshes=meshes or q['meshes_cells_per_um']
    evidence={'schema':'isophotonix-uniaxial-slab-result','schema_version':1,'protocol_sha256':digest(protocol),
              'native':json.loads((state/'settings.json').read_bytes()),'meshes':{},'scope':'Numerical ideal slab in vacuum. Native complex Ex/Ey and total flux versus analytical Jones/transfer amplitudes.'}
    for mesh in meshes:
        mesh_rows={};matrices={}
        for case in q['cases']:
            wave,r,t,fR,fT,valid,drift,stages,hashes,unif=native_case(state/f'r{mesh}',case)
            re,te=slab_jones(case['ordinary'],case['extraordinary'],case['polar'],case['azimuth'],1.,wave)
            s,sref=np.stack([r,t]),np.stack([re,te])
            strong=(abs(s)**2>.005)&(abs(sref)**2>.005)
            weakphase=abs(np.angle(s*sref.conj()))
            errors=abs(s-sref);delta_p=abs(abs(s)**2-abs(sref)**2)
            Rp=(abs(r)**2).sum(axis=1);Tp=(abs(t)**2).sum(axis=1)
            phase_err=float(weakphase[strong].max()) if strong.any() else None
            closure=max(float(abs(Rp+Tp-1).max()),float(abs(fR+fT-1).max()))
            reciprocity=float(abs(s[:,:,0,1]-s[:,:,1,0]).max())
            flux_delta=float(np.maximum(abs(Rp-fR),abs(Tp-fT)).max())
            aligned=case['name'] in ('isotropic','aligned')
            cross_power=float(np.maximum(abs(s[:,:,0,1])**2,abs(s[:,:,1,0])**2).max()) if aligned else None
            checks={'sources_qualified':bool(valid.all()),'complex_amplitudes':bool(errors.max()<=g['maximum_complex_amplitude_error']),
                'absolute_power':bool(delta_p.max()<=g['maximum_power_error']),
                'strong_phase':phase_err is not None and phase_err<=g['maximum_wrapped_phase_error_rad_when_both_powers_above_0_005'],
                'power_closure':closure<=g['maximum_energy_closure_error'],'flux_matches_jones':flux_delta<=g['maximum_total_flux_minus_jones_power'],
                'reciprocal_jones':reciprocity<=g['maximum_transpose_reciprocity_amplitude']}
            if aligned:checks['aligned_or_isotropic_conversion']=cross_power<=g['maximum_isotropic_or_aligned_cross_power']
            index=np.unravel_index(np.argmax(errors),errors.shape)
            row={'case':case,'gates':checks,'qualified':all(checks.values()),'valid_bin':valid.tolist(),
                 'wavelength_um':wave.tolist(),'maximum_complex_error':float(errors.max()),'maximum_absolute_power_error':float(delta_p.max()),
                 'maximum_phase_error_rad':phase_err,'strong_phase_count':int(strong.sum()),'weak_phase_count':int((~strong).sum()),
                 'worst_complex_channel':{'block':('r','t')[index[0]],'wavelength_um':float(wave[index[1]]),
                     'out':('Ex','Ey')[index[2]],'in':('Ex','Ey')[index[3]]},
                 'maximum_energy_error':closure,'maximum_flux_jones_difference':flux_delta,'maximum_transpose_error':reciprocity,
                 'maximum_spurious_cross_power':cross_power,'transverse_plane_spread_raw_dft':unif,'spectral_relative_drift':drift,
                 'native_timing':stages,'raw_sha256':hashes}
            row.update(measured_r=split(r),measured_t=split(t),analytical_r=split(re),analytical_t=split(te),
                    measured_flux_R=fR.tolist(),measured_flux_T=fT.tolist())
            mesh_rows[case['name']]=row;matrices[case['name']]=s
        a,b=matrices['diagonal_positive'],matrices['diagonal_negative']
        cross=float(np.maximum(abs(a[:,:,1,0]+b[:,:,1,0]),abs(a[:,:,0,1]+b[:,:,0,1])).max())
        co=float(np.maximum(abs(a[:,:,0,0]-b[:,:,0,0]),abs(a[:,:,1,1]-b[:,:,1,1])).max())
        evidence['meshes'][str(mesh)]={'cases':mesh_rows,'signed45_cross_antisymmetry_error':cross,'signed45_copolar_difference':co,
            'all_gates_passed':all(r['qualified'] for r in mesh_rows.values()) and cross<=g['maximum_signed45_cross_antisymmetry_amplitude']
            and co<=g['maximum_signed45_copolar_difference_amplitude']}
    evidence['primary_finest_mesh_pass']=evidence['meshes'][str(meshes[-1])]['all_gates_passed']
    return evidence


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--state',required=True,type=Path);p.add_argument('-o','--output',required=True,type=Path)
    p.add_argument('--protocol',type=Path,default=ROOT/'docs/verification/uniaxial-material-protocol.json')
    p.add_argument('--refinement',action='store_true',help='Use registered extra meshes and the constitutive sampling from the same directory.')
    args=p.parse_args()
    if args.refinement:
        extra=ROOT/'docs/verification/uniaxial-refinement-protocol.json'
        data=evaluate(args.state,args.protocol,meshes=json.loads(extra.read_bytes())['meshes_cells_per_um'])
        data['supplemental_finest_mesh_pass']=data.pop('primary_finest_mesh_pass')
        data['refinement_protocol_sha256']=digest(extra)
        samples={}
        for path in sorted(args.state.glob('aligned-constitutive-r*.npz')):
            with np.load(path,allow_pickle=False) as a:
                key=path.stem.rsplit('r',1)[1]
                samples[key]={'native_integrated_effective_occupancy_xyz_um':a['integrated_bulk_fraction_um'].tolist(),
                    'measured_z_interval_um':[float(a['z_um'][0]),float(a['z_um'][-1])],
                    'z_coordinates_um_near_each_face':np.r_[a['z_um'][:7],a['z_um'][-7:]].tolist(),
                    'inverse_epsilon_xyz_near_each_face':np.c_[a['inverse_epsilon'][:,:7],a['inverse_epsilon'][:,-7:]].tolist(),
                    'sha256':digest(path)}
        data['native_aligned_constitutive_sampling']=samples
    else:data=evaluate(args.state,args.protocol)
    with args.output.open('x') as f:json.dump(data,f,indent=2,allow_nan=False);f.write('\n')
