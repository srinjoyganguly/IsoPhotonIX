"""Independently recompute finite-field and periodic-film qualification from retained native data."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def read(path):return json.loads(path.read_bytes())
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def maximum(a):return float(np.max(np.abs(a)))


def analyze(state,film_state,receipt):
    from backend.thin_film import _sample
    protocol=ROOT/'docs/verification/causal-layout-protocol.json'
    refinement=ROOT/'docs/verification/causal-layout-refinement-protocol.json'
    primary=read(protocol)['control'];threshold=primary['gates']
    grids=primary['resolutions']+[read(refinement)['additional_resolution']]
    rows=[]
    for res in grids:
        meta=read(state/f'periodic-r{res}.json')
        path=state/f'periodic-r{res}.npz'
        if digest(path)!=meta['numerical_sha256']:raise ValueError('Periodic control checksum mismatch.')
        with np.load(path) as raw: d=dict(raw)
        one_job=read(film_state/f'r{res}.json')['job']
        with np.load(film_state/'runs'/one_job/'arrays.npz') as raw:one=dict(raw)
        wave=d['wavelength_um'];n=np.sqrt(2.25+.8*.81**2/(.81**2-wave**-2-1j*.06/wave))
        phase=np.exp(2j*np.pi*n*.5/wave);r01=(1-n)/(1+n);denom=1-r01*r01*phase**2
        fresnel={'r':r01*(1-phase**2)/denom,'t':(1-r01**2)*phase/denom}
        tm=[_sample(w,idx.real,idx.imag,.5,1.,1.) for w,idx in zip(wave,n)]
        tmm={k:np.asarray([complex(*v[k]) for v in tm]) for k in ('r','t')}
        derived={k:abs(d[k])**2 for k in ('r','t')};derived['a']=1-derived['r']-derived['t']
        exact={k:abs(tmm[k])**2 for k in ('r','t')};exact['a']=1-exact['r']-exact['t']
        err={key.upper():maximum(derived[key]-exact[key]) for key in ('r','t','a')}
        err.update(complex_rt=max(maximum(d[k]-tmm[k]) for k in ('r','t')),
            phase_rt_rad=max(maximum(np.angle(d[k]*tmm[k].conj())[(abs(d[k])**2>.01)&(abs(tmm[k])**2>.01)]) for k in ('r','t')),
            analytical_agreement=max(maximum(tmm[k]-fresnel[k]) for k in ('r','t')),
            previous_1d=max(maximum(one[k]-d[k]) for k in ('r','t')),
            flux_vs_modal=max(maximum(derived['r']+d['film_flux'][0]/d['ref_flux'][0]),
                              maximum(derived['t']-d['film_flux'][1]/d['ref_flux'][1])))
        orig=state.parent/f'periodic-r{res}.npz'
        if orig.exists():
            with np.load(orig) as prior:
                err['original_control_repeat']=max(maximum(prior[k].astype(complex)-d[k]) for k in prior.files)
        rows.append(dict(**meta,one_dimensional_job=one_job,valid=int(d['valid'].sum()),max_settling=maximum(d['drift']),
            errors=err,wavelength_um=wave.tolist(),powers={k.upper():v.tolist() for k,v in derived.items()},
            native_complex={k:[[c.real,c.imag] for c in d[k]] for k in ('r','t')}))
    def gates(mesh):
        evaluated=[r for r in rows if r['resolution']<=mesh];fine=evaluated[-1]['errors'];coarse=evaluated[0]['errors']
        return dict(all_bins=all(r['valid']==threshold['qualified_bins_each_mesh'] for r in evaluated),
            powers=max(fine[k] for k in ('R','T','A'))<=threshold['fine_power_RT_A_error'],
            phase=fine['phase_rt_rad']<=threshold['fine_phase_error_rad'],complex=fine['complex_rt']<=threshold['fine_max_complex_rt_ref'],
            refinement=all(fine[k]<coarse[k] for k in ('R','T','A','phase_rt_rad','complex_rt')),
            analytical=max(r['errors']['analytical_agreement'] for r in evaluated)<=threshold['reference_methods_agree'],
            previous_one_dimensional_agreement=fine['previous_1d']<=threshold['one_vs_three_dimensional_complex_error'])
    with np.load(state/'unsmoothed-1d-r128.npz') as sharp,np.load(state/'periodic-r128.npz') as three, np.load(
            film_state/'runs'/read(film_state/'r128.json')['job']/'arrays.npz') as smooth:
        contrasts={'unsmoothed_1d_vs_3d':max(maximum(sharp[k]-three[k]) for k in ('r','t')),
            'unsmoothed_vs_default_averaging_1d':max(maximum(sharp[k]-smooth[k]) for k in ('r','t')),
            'measured_1d_stages':read(state/'unsmoothed-1d-r128.json')}
    finite={};values={}
    for case in ('guide-r16','guide-r24','weak-r24'):
        job=read(state/(case+'.json'))['job'];folder=state/'runs'/job
        m=read(folder/'metadata.json');cfg=m['config'];spec=m['geometry_translation']
        with np.load(folder/'arrays.npz') as a:
            values[case]={'trace':a['probe_electric'],'times':a['probe_times_fs'],'labels':a['design_object_labels'],'eps':a['design_epsilon']}
            finite[case]=dict(job=job,resolution=cfg['resolution'],cells=spec['cells'],grid_shape=spec['grid'],
                time_steps=m['time_steps'],cpu_seconds=m['timings']['total_s'],device=m['actual_device'],
                grid_check=m['material_grid_check'],materials=m['material_probes'],native_cuboids=spec['native_cuboids'],
                cuboid_total_padding_cells=spec['native_cuboid_total_padding_cells'],sample_times=len(a['probe_times_fs']),
                components_peak_abs=abs(a['probe_electric']).max(axis=0).tolist(),field_peak_abs=maximum(a['fields']),
                trace_and_volume_finite=bool(np.isfinite(a['fields']).all() and np.isfinite(a['probe_electric']).all()),
                input_objects=spec['objects'],source_um=m['source']['position_um'],probe_um=m['field_probe']['position_um'],
                sha256={k:digest(folder/k) for k in ('arrays.npz','project.json','config.json','implementation.zip','metadata.json')})
    g,weak=values['guide-r24'],values['weak-r24']
    if not np.array_equal(g['times'],weak['times']):raise ValueError('Control native timestamps differ.')
    relative=float(np.linalg.norm(g['trace']-weak['trace'])/np.linalg.norm(weak['trace']))
    replay=read(receipt.parent/'causal-layout-replay.json')
    fg=dict(target=all(x['device']=='CPU' for x in finite.values()),nonzero_probe=all(min(x['components_peak_abs'])>1e-12 for x in finite.values()),
        volume=all(x['trace_and_volume_finite'] and x['field_peak_abs']>0 for x in finite.values()),
        bulk_epsilon_inf=all(x['grid_check']['maximum_bulk_error']<=1e-5 for x in finite.values()),
        native_poles=all(len(x['materials'])==2 and all(v['complex_error']<1e-5 for v in x['materials']) for x in finite.values())
                     and len({tuple(p['native_epsilon']) for p in finite['guide-r24']['materials']})==2,
        matched_material_layout=np.array_equal(g['labels'],weak['labels']) and np.array_equal(g['eps'],weak['eps']),
        physical_change=relative>=.01,timing=all(x['time_steps']>0 and x['cpu_seconds']>0 for x in finite.values()),
        exports=replay['passed'])
    report=dict(schema='isophotonix-causal-layout-qualification-v1',protocol_sha256=digest(protocol),refinement_protocol_sha256=digest(refinement),
        primary_r128=gates(128),supplemental_r192=gates(192),planar_controls=rows,interface_control=contrasts,
        original_finite_r24_failure={'job':'4788967a353e4da397e9b3f0ee580ec9','maximum_bulk_epsilon_inf_error':.6617647409439087,
          'affected_homogeneous_samples':276,'recovery':'Numerical face cracks in adjacent native cuboids closed with 1e-10 grid cells of total width. Each solid is still compiled from its original cell-centre labels.'},
        finite=finite,finite_gates=fg,guide_vs_weak_probe_relative_l2=relative,replay_sha256=digest(receipt.parent/'causal-layout-replay.json'),
        scope='Native passive isotropic dispersion under an Ey point current. Agreement on an infinite uniform film and material assignment in the finite device do not qualify the finite device scattering matrix.')
    with receipt.open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
    return report
