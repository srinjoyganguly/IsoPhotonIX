"""Run the preregistered train-only refinement and evaluate the frozen models on complete, independent optical controls."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.geometry_draft import evaluate_material
from backend.material_fit import fit_table
from backend.material_fit_refinement import fit_table_refined

PROTOCOL=ROOT/'docs/verification/material-fit-refinement-protocol.json'
PROTOCOL_SHA256='925e66fab87cef780c6b079ae70b09912f0ebd816d1f6a6b8522cefd0ddf3d2a'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def forced_response(wavelengths):
    wave=np.asarray(wavelengths)
    optical=[];maximum=0.
    for w in wave:
        f=1/w;response=2.25;closed=2.25
        for resonance,damping,strength in [(1.75,.085,1.8),(2.65,.18,.7)]:
            matrix=[[-1j*f,-1.],[resonance**2,damping-1j*f]]
            polarization=np.linalg.solve(matrix,[0.,strength*resonance**2])[0]
            response+=polarization
            closed+=strength*resonance**2/(resonance**2-f**2-1j*damping*f)
        maximum=max(maximum,float(abs(response-closed)))
        optical.append(np.sqrt(response))
    data=np.asarray(optical)
    return data.real,data.imag,maximum


def grade_external(material,table,limits,relative_floor):
    waves=table['wavelength_um']
    data=[evaluate_material(material,w) for w in waves]
    n,k=np.asarray(table['n']),np.asarray(table['k'])
    fn=np.asarray([row['n'] for row in data]);fk=np.asarray([row['k'] for row in data])
    rel=k>relative_floor
    errors={'max_abs_n':float(np.max(abs(fn-n))),'max_abs_k':float(np.max(abs(fk-k))),
            'max_relative_k':float(np.max(abs(fk[rel]/k[rel]-1))) if rel.any() else None}
    checks={key:None if val is None else bool(val<=limits[key]) for key,val in errors.items()}
    return {'errors':errors,'limits':limits,'checks':checks,'passed':all(x for x in checks.values() if x is not None),
            'relative_k_floor':relative_floor,'samples':[{'wavelength_um':float(w),'observed_n':float(n[i]),'fit_n':float(fn[i]),
                'observed_k':float(k[i]),'fit_k':float(fk[i]),'eligible_relative_k':bool(rel[i])} for i,w in enumerate(waves)]}


def coincident_observations(left,right,limits):
    """Interpret a transfer mismatch using only exactly shared published wavelengths."""
    index={w:k for w,k in zip(left['wavelength_um'],left['k'])}
    def interval(k):
        tol=limits['max_abs_k']
        if k>1e-4:tol=min(tol,k*limits['max_relative_k'])
        return [max(0.,k-tol),k+tol]
    records=[]
    for w,k in zip(right['wavelength_um'],right['k']):
        if w not in index:continue
        a,b=interval(index[w]),interval(k)
        records.append({'wavelength_um':w,'Schinke_k':index[w],'Jellison_k':k,'Schinke_k_acceptance':a,
                        'Jellison_k_acceptance':b,'shared_admissible_k_exists':max(a[0],b[0])<=min(a[1],b[1])})
    return records


def measure():
    if sha(PROTOCOL)!=PROTOCOL_SHA256:raise ValueError('The preregistered refinement and gates changed.')
    if hasattr(os,'sched_setaffinity'):os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    root=ROOT/'examples/material-fit'
    parent=json.loads((ROOT/'docs/verification/material-fit-protocol.json').read_bytes())
    tables=['silicon-295K','green-control','silicon-disjoint-control']
    records={};primary=None
    for name in tables:
        path=root/(name+'.json');table=json.loads(path.read_bytes())
        if name in tables[:2]:
            if sha(path)!=parent['primary_sha256' if name==tables[0] else 'cross_publication_sha256']:raise ValueError('Changed published optical table.')
        elif sha(path)!='06c0c91a52027a4cc643c38c9a44585fb6e15871257333c8a6d5c295f91b059b':
            raise ValueError('Changed disjoint-band control.')
        records[name]={}
        for weighting in ('absolute','absolute-and-relative'):
            request={'table':table,'weighting':weighting,'max_poles':2}
            baseline=fit_table(request);tick=perf_counter();refined=fit_table_refined(request);seconds=perf_counter()-tick
            if not np.isclose(refined['refinement']['initial_dictionary_training_sum_squares'],baseline['weighted_training_sum_squares'],rtol=1e-8,atol=1e-12):
                raise ValueError('Registered starting dictionary or original training weights changed.')
            records[name][weighting]={'transcription_sha256':table['transcription_sha256'],'file_sha256':sha(path),
                'temperature_K':table['temperature_K'],'limits':refined['limits'],'baseline':{'qualified':baseline['qualified'],'checks':baseline['checks'],
                'training_sum_squares':baseline['weighted_training_sum_squares'],'held_out_errors':baseline['held_out_errors']},
                'refined':{k:refined[k] for k in ('qualified','checks','weighted_training_sum_squares','normalized_design_condition','held_out_errors','refinement','material')},
                'held_out_samples':[r for r in refined['samples'] if r['held_out']],'one_core_wall_seconds':seconds}
            print(name,weighting,'train',refined['weighted_training_sum_squares'],'held',refined['checks'],flush=True)
            if name==tables[0] and weighting=='absolute-and-relative':primary=refined
    external_file=ROOT/'docs/verification/material-fit-independent-silicon.json';external=json.loads(external_file.read_bytes())
    published=grade_external(primary['material'],external,primary['limits'],1e-4)
    published['posthoc_coincident_observations']=coincident_observations(json.loads((root/'silicon-295K.json').read_bytes()),external,primary['limits'])
    published.update(source=external['source'],transcription=external['transcription'],transcription_sha256=external['transcription_sha256'],
        frozen_model_sha256=hashlib.sha256(json.dumps(primary['material'],sort_keys=True).encode()).hexdigest(),
        scope='All in-band Jellison (100) room-temperature observations, 0.80–0.84 µm. Different sample and measurement conditions; no thermal calibration.')
    wn=np.linspace(.65,1.20,29);n,k,err=forced_response(wn)
    wt=(wn[:-1]+wn[1:])/2;nt,kt,e2=forced_response(wt)
    synthetic={'name':'Forced-oscillator dielectric','source':'Independent two-state frequency-domain oscillator equations, registered coefficients.',
               'wavelength_um':wn.tolist(),'n':n.tolist(),'k':k.tolist()}
    fitted=fit_table_refined({'table':synthetic,'weighting':'absolute-and-relative'})
    analytical=grade_external(fitted['material'],{'wavelength_um':wt.tolist(),'n':nt.tolist(),'k':kt.tolist()},
                              {'max_abs_n':.0005,'max_abs_k':.0005,'max_relative_k':.01},0.)
    analytical.update(forced_ODE_vs_closed_form_abs_epsilon_max=max(err,e2),material=fitted['material'],refinement=fitted['refinement'],
                      disjoint_midpoints=len(wt),passivity=fitted['checks']['passivity'])
    analytical['passed'] &= bool(analytical['passivity'] and max(err,e2)<=1e-12)
    return {'schema':'isophotonix-passive-pole-refinement-qualification-v1','preregistered_protocol_sha256':PROTOCOL_SHA256,
            'algorithm_sha256':sha(ROOT/'backend/material_fit_refinement.py'),'fixed_fit_module_sha256':sha(ROOT/'backend/material_fit.py'),
            'numpy':np.__version__,'retrospective_interpolations':records,'unseen_publication':published,
            'independent_forced_oscillator':analytical,
            'classification':'Engineering interpolation gates, independent cross-publication transfer and synthetic verification are distinct. Effective pole identifiability has its own training-only gate. No directly measured film power or temperature trend was used.'}


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('-o','--output',type=Path,required=True);args=ap.parse_args()
    report=measure()
    with args.output.open('x') as stream:json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
