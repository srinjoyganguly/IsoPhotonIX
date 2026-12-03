"""Audit loaded, escape and intrinsic absorption rates on independently varied DBR devices."""
import hashlib
import json
from pathlib import Path

import numpy as np
from backend.dbr_cavity import outgoing_pole
from backend.cavity_loss import measure_window


def analyze(state,receipt):
    protocol=Path(__file__).resolve().parents[1]/'docs/verification/dbr-loss-protocol.json'
    spec=json.loads(protocol.read_bytes());rows=[];cases={}
    for path in sorted(state.glob('n*-r*.json')):
        meta=json.loads(path.read_bytes());cfg=meta['config'];ref=outgoing_pole(cfg)
        archive=path.with_suffix('.npz')
        if hashlib.sha256(archive.read_bytes()).hexdigest()!=meta['arrays_sha256']:raise ValueError('Native DBR trace checksum mismatch.')
        windows=[];failures=[]
        with np.load(archive) as a:
            for window in spec['runs']['source_free_window_limits_um_c']:
                try:windows.append(measure_window(a,*window))
                except ValueError as e:failures.append(dict(window=window,error=str(e)))
        if len(windows)==3:
            center=windows[1];q=[v['q'] for v in windows]
            error={'frequency_vs_pole_relative':abs(center['frequency_per_um']/ref['frequency_per_um']-1),
                'q_vs_pole_relative':abs(center['q']/ref['q']-1),'relative_window_q_span':(max(q)-min(q))/center['q'],
                'max_window_poynting_balance':max(v['boundary_balance_relative'] for v in windows),
                'max_sum_rates_vs_ringdown_relative':max(v['poynting_vs_pole_rate_relative'] for v in windows)}
        else:error={}
        row={'case':path.stem,'left_pairs':cfg['left_pairs'],'right_pairs':cfg['right_pairs'],'sigma_d_per_um':cfg['sigma_d'],
            'resolution':cfg['resolution'],'cells':meta['grid_cells'],'steps':meta['time_steps'],'cpu_seconds':meta['wall_seconds'],
            'versions':{k:meta[k] for k in ('version','numpy','python')},'implementation_sha256':meta['implementation_sha256'],
            'arrays_sha256':meta['arrays_sha256'],'reference':ref,'measured_windows':windows,'failed_windows':failures,'errors':error}
        rows.append(row);cases[cfg['resolution'],cfg['left_pairs'],cfg['right_pairs'],cfg['sigma_d']]=row
    expected={(r,l,h,.04) for r in spec['runs']['meshes'] for l,h in spec['runs']['mirror_pairs_lossy']}
    expected|={(r,l,h,0.) for r in spec['runs']['lossless_meshes'] for l,h in spec['runs']['mirror_pairs_lossless']}
    if set(cases)!=expected:raise ValueError('The registered mirror/conductivity/grid matrix is incomplete.')
    fine=[x for x in rows if x['resolution']==256];ready=all(not r['failed_windows'] for r in rows)
    gates={'all_passive_modes_resolved':ready};interventions={}
    if ready:
        for output,key,threshold in [
            ('frequency','frequency_vs_pole_relative','fine_relative_pole_frequency_vs_characteristic_matrix_max'),
            ('q_vs_independent_pole','q_vs_pole_relative','fine_relative_pole_q_vs_characteristic_matrix_max'),
            ('window_stability','relative_window_q_span','within_trace_relative_window_q_span_max'),
            ('energy_conservation','max_window_poynting_balance','fine_relative_window_poynting_balance_max'),
            ('sum_partial_rates','max_sum_rates_vs_ringdown_relative','sum_partial_kappas_vs_ringdown_relative_max')]:
            gates[output]=max(v['errors'][key] for v in fine)<=spec['acceptance'][threshold]
        def window(mesh,l,h,sigma):return cases[mesh,l,h,sigma]['measured_windows'][1]
        mesh_diff=max(abs(r['measured_windows'][1]['q']/window(128,r['left_pairs'],r['right_pairs'],r['sigma_d_per_um'])['q']-1) for r in fine)
        gates['mesh_stability']=mesh_diff<=.05
        gates['lossless_absorption_exact_zero']=all(window(256,n,n,0.)['partial_kappa_per_um_c']['absorption']==0 for n in (2,3))
        gates['conductivity_reduces_q']=all(window(256,n,n,.04)['q']<window(256,n,n,0.)['q'] for n in (2,3))
        gates['stronger_front_reduces_its_escape']=all(window(256,3,n,.04)['partial_kappa_per_um_c']['left']<window(256,2,n,.04)['partial_kappa_per_um_c']['left'] for n in (2,3))
        gates['stronger_rear_reduces_its_escape']=all(window(256,n,3,.04)['partial_kappa_per_um_c']['right']<window(256,n,2,.04)['partial_kappa_per_um_c']['right'] for n in (2,3))
        ab,ba=window(256,2,3,.04),window(256,3,2,.04)
        q_reversal=abs(ab['q']/ba['q']-1)
        share_reversal=max(abs(ab['energy_loss_fractions'][k]-ba['energy_loss_fractions'][other]) for k,other in [('left','right'),('right','left'),('absorption','absorption')])
        gates['mirror_reversal_q']=q_reversal<=.02;gates['mirror_reversal_channels']=share_reversal<=.04
        interventions=dict(max_fine_to_medium_relative_q=mesh_diff,asymmetric_mirror_reversal_relative_q=q_reversal,
            mirror_reversal_max_swapped_loss_share=share_reversal)
    report=dict(schema='isophotonix-dbr-cavity-qualification-v1',scope=spec['stage'],protocol_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest(),
        runs=rows,gates={k:bool(v) for k,v in gates.items()},interventions=interventions)
    encoded=json.dumps(report,allow_nan=False,indent=2)+'\n'
    with receipt.open('x') as f:f.write(encoded)
    return report
