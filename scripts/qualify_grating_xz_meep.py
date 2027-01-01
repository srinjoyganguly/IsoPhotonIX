"""Compare native Meep contour and modal measurements with the registered CUDA coupon."""
import argparse
import hashlib
if __package__:
    from .check_benchmark_manifest import calibration_bytes
else:
    from check_benchmark_manifest import calibration_bytes
import json
from pathlib import Path
import numpy as np
from scripts.measure_grating_xz_meep import FREQUENCIES, WAVES, PROTOCOL, sha

QUANTITIES = ('T','R','up','down','left_net','right_net','imbalance')
PHASES = ('t','r','interior_t','interior_r')


def measured(data, mesh, scale):
    acquisitions = {}
    for state in ('ridge','film','pattern'):
        name = f'{state}-r{mesh}-t{scale}'
        raw = data/(name+'.npz')
        meta = json.loads(raw.with_suffix('.json').read_bytes())
        if sha(raw) != meta['raw_sha256'] or meta['sources'][str(PROTOCOL)] != sha(PROTOCOL):
            raise ValueError('Raw acquisition or protocol mismatch '+name)
        with np.load(raw,allow_pickle=False) as ar:
            arrays = {k:ar[k] for k in ('time','steps','alpha','projection','basis_neff','basis_edge','basis_peak','flux')}
            if not np.array_equal(ar['wavelength_um'],WAVES): raise ValueError('Spectral coordinate mismatch.')
        acquisitions[state] = {'m':meta,**arrays}
    return acquisitions


def positive_phase_beta(flat):
    trans = flat['projection'][:,1,:,0]/flat['projection'][:,0,:,0]
    phase = np.angle(trans); prior = 2*np.pi*FREQUENCIES*flat['basis_neff'][0]*7
    phase += 2*np.pi*np.rint((prior-phase)/(2*np.pi))
    order = np.argsort(FREQUENCIES)
    delta = np.diff(phase[:,order])
    ok = np.all((phase>0)&(abs(phase-prior)<np.pi/2),axis=0)
    ok &= np.all((delta>0)&(delta<np.pi))
    return phase/7,ok


def observe(cases):
    flat_checks = {}
    for state in ('ridge','film'):
        obj = cases[state]
        vals = {}
        mpb = obj['alpha']; scalar = obj['projection']
        for label, field in [('mpb',mpb),('signed',scalar)]:
            inc = field[:,0,:,0]
            vals[label+'_through'] = field[:,1,:,0]/inc
            vals[label+'_back'] = field[:,0,:,1]/inc
        norm = abs(mpb[:,0,:,0])**2
        flux = obj['flux']/norm[:,None,:]
        flat_checks[state] = {'valid':np.logical_and.reduce([
            np.all(abs(abs(vals[k])**2-1)<=.02,axis=0) for k in ('mpb_through','signed_through')]+[
            np.all(abs(vals[k])<=.03,axis=0) for k in ('mpb_back','signed_back')]+[
            np.all(abs(flux[:,0]-1)<=.02,axis=0),np.max(abs(vals['signed_through'][:-1]-vals['signed_through'][-1]),axis=0)<=.01,
            np.max(abs(flux[:-1]-flux[-1]),axis=(0,1))<=.02,
            np.max(obj['basis_edge'],axis=0)<.02]), 'incident_flux':flux[-1,0],
            'whole_flux_balance':flux[-1,0]-flux[-1,1]-flux[-1,2]+flux[-1,3],
            'signed_through':vals['signed_through'][-1],'signed_back':vals['signed_back'][-1],
            'mpb_through':vals['mpb_through'][-1],'mpb_back':vals['mpb_back'][-1],
            'edge_energy_fraction':np.max(obj['basis_edge'],axis=0),'native_neff':obj['basis_neff'][0]}
        flat_checks[state]['valid'] &= abs(flat_checks[state]['whole_flux_balance'])<=.02
    device=cases['pattern']; reference=cases['ridge']; quantities={}
    for key, label in [('projection',''),('alpha','mpb_')]:
        d,ref = device[key],reference[key]
        inc = ref[:,0,:,0]
        quantities[label+'t'] = d[:,1,:,0]/inc
        # Meep MPB chooses an independent phase for each eigensolve. Use its modal powers
        # as a secondary diagnostic. The signed overlap fixes branch phase for both ports.
        quantities[label+'r'] = (d[:,0,:,1]-ref[:,0,:,1])/inc
    native_incident=abs(reference['alpha'][:,0,:,0])
    native_return=abs(device['alpha'][:,0,:,1])
    native_background=abs(reference['alpha'][:,0,:,1])
    quantities['mpb_R_lower']=(abs(native_return-native_background)/native_incident)**2
    quantities['mpb_R_upper']=((native_return+native_background)/native_incident)**2
    norm = native_incident**2
    flux = device['flux']/norm[:,None,:]
    quantities.update(T=abs(quantities['t'])**2,R=abs(quantities['r'])**2,
        mpb_T=abs(quantities['mpb_t'])**2,mpb_R=abs(quantities['mpb_r'])**2,
        left_net=flux[:,0],right_net=flux[:,1],up=flux[:,2],down=-flux[:,3],
        imbalance=flux[:,0]-flux[:,1]-flux[:,2]+flux[:,3])
    beta_r, br=positive_phase_beta(reference); beta_f, bf=positive_phase_beta(cases['film'])
    quantities['interior_t']=quantities['t']*np.exp(-1j*(beta_r+1.04*beta_f))
    quantities['interior_r']=quantities['r']*np.exp(-2j*beta_r)
    diffs={k:np.max(abs(quantities[k][:-1]-quantities[k][-1]),axis=0) for k in (*QUANTITIES,'t','r')}
    checks={'closed_flux':abs(quantities['imbalance'][-1])<=.02,
            'time_flux':np.max([diffs[k] for k in ('up','down','left_net','right_net','imbalance')],axis=0)<=.02,
            'time_amplitude':np.maximum(diffs['t'],diffs['r'])<=.01,
            'flat_ridge':flat_checks['ridge']['valid'],'flat_film':flat_checks['film']['valid'],
            'MPB_signed_agreement':np.maximum.reduce((abs(quantities['T'][-1]-quantities['mpb_T'][-1]),
                                          abs(quantities['R'][-1]-quantities['mpb_R_lower'][-1]),
                                          abs(quantities['R'][-1]-quantities['mpb_R_upper'][-1])))<=.02}
    valid=np.logical_and.reduce(list(checks.values()))
    floor=np.maximum.reduce((np.full(len(WAVES),.03),3*abs(flat_checks['ridge']['signed_back']),
                             3*diffs['r']))
    mask={k:valid & (abs(quantities[k][-1])>(floor if k.endswith('r') else np.maximum(.03,3*diffs['t'])))
          for k in PHASES}
    for k in ('interior_t','interior_r'):mask[k]&=br&bf
    return {'values':{k:arr[-1] for k,arr in quantities.items()},'windows':quantities,
            'flat':flat_checks,'valid':valid,'phase':mask,'checks':checks,'uncertainty':diffs,
            'floor':floor,'beta_ridge_rad_per_um':beta_r[-1],'beta_film_rad_per_um':beta_f[-1],
            'ridge_branch_valid':br,'film_branch_valid':bf}


def compare(a,b):
    valid=a['valid']&b['valid']; result={}
    for name in (*QUANTITIES,*PHASES):
        left,right=a['values'][name],b['values'][name]
        if name in PHASES:
            delta=np.angle(left*right.conj())
            qualified=a['phase'][name]&b['phase'][name]
            lim=.10
        else:
            delta=left-right;qualified=valid;lim=.03
        result[name]={'signed_difference':delta,'joint_valid':qualified,'passes':qualified&(abs(delta)<=lim)}
    return result


def cuda_values(path):
    cuda=json.loads(calibration_bytes(path))
    p=cuda['portable_spectra'];f=Path(p['cache_path'])
    if sha(f)!=p['sha256']:raise ValueError('CUDA spectral archive authentication failed.')
    with np.load(f,allow_pickle=False) as arr:
        i=arr['case'].tolist().index('native')
        if not np.array_equal(WAVES,arr['wavelength_um']):raise ValueError('CUDA wavelengths differ.')
        phase={k:arr[k+'_phase_valid'][i]&np.array(cuda['outer_boundary']['phase_pass'][k+'_phase']) for k in PHASES}
        return {'values':{k:arr[k][i,-1] for k in (*QUANTITIES,*PHASES)},
                'valid':arr['valid'][i]&np.array(cuda['outer_boundary']['power_pass']),'phase':phase}


def encode(obj):
    if isinstance(obj,dict): return {k:encode(v) for k,v in obj.items()}
    if isinstance(obj,np.ndarray):
        if np.iscomplexobj(obj):return dict(real=obj.real.tolist(),imag=obj.imag.tolist())
        return obj.tolist()
    return obj


def summarize(data, cuda, output, partial=False):
    fd=cuda_values(cuda)
    rows={};results={};local={}
    for mesh in (40,60):
        nominal=measured(data,mesh,1);base=observe(nominal);used=1
        repeat=not (np.all(base['checks']['time_flux']) and np.all(base['checks']['time_amplitude']) and
            all(np.max(abs(d['projection'][:-1,1,:,0]/d['projection'][:-1,0,:,0]-
                           d['projection'][-1,1,:,0]/d['projection'][-1,0,:,0]))<=.01 for d in (nominal['ridge'],nominal['film'])))
        stages={v['m']['name']:v['m'] for v in nominal.values()}
        if repeat and (data/f'pattern-r{mesh}-t2.json').exists():
            extended=measured(data,mesh,2);local[mesh]=observe(extended);used=2
            stages.update({v['m']['name']:v['m'] for v in extended.values()})
        else:local[mesh]=base
        if repeat and used==1 and not partial:raise RuntimeError(f'Mesh {mesh} requires the registered 360 um/c acquisitions.')
        vals=local[mesh]
        rows[mesh]={k:v for k,v in vals.items() if k!='windows'}
        rows[mesh].update(selected_scale=used,registered_longer_required=repeat,nominal_checks=base['checks'],
                          acquisitions=stages)
        results[f'FDTDX40_minus_Meep{mesh}']=compare(fd,vals)
    results['Meep40_minus_Meep60']=compare(local[40],local[60])
    report={'schema':1,'protocol_sha256':sha(PROTOCOL),'cuda_receipt_sha256':hashlib.sha256(calibration_bytes(cuda)).hexdigest(),
            'wavelength_um':WAVES,'cases':rows,'comparisons':results,
            'native_modal_power_convention':'Meep MPB alpha has unit-power normalization. The reflected power interval uses the triangle and reverse-triangle inequalities on the native device and matched background amplitudes. This rigorous interval is independent of relative eigenmode gauge. The signed field measurement must agree with both bounds within 0.02. Only canonical signed E/H overlaps are used for cross-solver phases.',
            'raw_reproduction':{'acquisition':'OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. /path/to/meep/bin/python scripts/measure_grating_xz_meep.py --data datasets/grating-xz-meep --mesh MESH --state STATE (each mesh 40 and 60 and each state ridge, film, pattern)',
                                'reduction':'PYTHONPATH=. python scripts/qualify_grating_xz_meep.py --data datasets/grating-xz-meep --cuda docs/verification/grating-xz-sampling.json --output docs/verification/grating-xz-meep.json'},
            'total_native_cpu_worker_wall_s':sum(a['total_wall_s'] for row in rows.values() for a in row['acquisitions'].values()),
            'reference_scope':'Eight-period invariant TE physical coupon. Positive E modal gauge at its measured maximum, native x=-1,+6 um planes; also report straight-phase removal to the tooth boundaries. Independent Meep continuous geometry and MPB, physical four-face flux and E/H projections; FDTDX fields and native modes use a separately implemented method. Neither local coupon measures the commercial full-design fiber overlap.'}
    output.write_text(json.dumps(encode(report),allow_nan=False,separators=(',',':'))+'\n')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True)
    p.add_argument('--cuda',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--allow-pending-extensions',action='store_true')
    a=p.parse_args();summarize(a.data,a.cuda,a.output,a.allow_pending_extensions)
