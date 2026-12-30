"""Item 3 test of power bounds against independent E/H matching and volume absorption.

git show fd5a571:backend/material_comparison.py > datasets/si30/material-v1.py
python -m scripts.check_power_si30 datasets/si30/material-v1.py OUTPUT.json.gz
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np

from backend import material_comparison as mc


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT/'docs/verification/power-si30-protocol.json'
BASE = '7e5352d306625dd3aad78702e95c1cf4fd648d4cee731634ca2d84c1bb6715af'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load():
    if sha(PLAN)!='022cadbfeb58f13fa756ecc10fab0a7d04b7fa500f6cd67627d8a82052a4e206':
        raise ValueError('Changed power protocol')
    folder = ROOT/'examples/material-fit'
    paths = dict(short=PLAN.with_name('material-fit-independent-silicon.json'),
                 schinke=folder/'silicon-295K.json',full=folder/'jellison-room-temperature.json')
    if {key:sha(path) for key,path in paths.items()}!=json.loads(PLAN.read_bytes())['inputs']:
        raise ValueError('Changed material tables')
    return {key:json.loads(file.read_bytes()) for key,file in paths.items()}


def direct(n,k,wave,d):
    """Unit incident E and vacuum-normalised H. Place the backward unknown at the exit."""
    z = n+1j*np.asarray(k)
    q = 2*np.pi/wave
    p = np.exp(1j*q*z*d)
    matrix = np.zeros((z.size,4,4),dtype=complex)
    matrix[:] = [[1,-1,0,0],[-1,0,0,0],[0,0,1,-1],[0,0,0,-1]]
    matrix[:,0,2] = -p
    matrix[:,1,1] = -z
    matrix[:,1,2] = z*p
    matrix[:,2,1] = p
    matrix[:,3,1] = z*p
    matrix[:,3,2] = -z
    r,a,b,t = np.linalg.solve(matrix,np.array([-1.,-1.,0.,0.])).T
    # Integrate |E|² through the film analytically, including standing-wave
    # interference. Multiplication by q Im(ε) gives absorbed/incident flux.
    x,y = q*n*d,q*z.imag*d
    travel = np.ones_like(y)
    np.divide(-np.expm1(-2*y),2*y,out=travel,where=y!=0)
    direct = (abs(a)**2+abs(b)**2)*travel
    interference = 2*(a*b.conj()).real*np.exp(-y)*np.sinc(x/np.pi)
    absorbed = q*d*(z*z).imag*(direct+interference)
    return np.array([abs(r)**2,abs(t)**2,absorbed,abs(p)**2])


def audit(wavelength_nm,film,d):
    wave = wavelength_nm/1000
    lo,hi = film['k_interval']
    k = np.linspace(lo,hi,1025)
    n = film['n']
    values = direct(n,k,wave,d)
    if not np.isfinite(values).all():
        raise ValueError('Invalid boundary solve')
    energy = float(abs(values[:3].sum(axis=0)-1).max())
    centre = mc.film_flux(complex(n,k[512]),wave,d)
    centre_error = float(np.max(abs(values[:3,512]-list(centre.values()))))
    edges = np.array([film[key] for key in ('R','T','A','internal_power')])
    ext = np.column_stack((values.min(axis=1),values.max(axis=1)))
    slack = (ext-edges)*[1,-1]
    over = max(0.,float(-slack.min()))
    under = float(slack.max())
    ok = max(energy,centre_error,over)<=1e-11 and under<=1e-4
    return dict(energy=energy,centre=centre_error,escape=over,slack=under,
                partition=film['subintervals'],passed=ok)


def compatible(old,new):
    if isinstance(old,dict):
        return all(k in new and compatible(v,new[k]) for k,v in old.items())
    if isinstance(old,list):
        return len(old)==len(new) and all(map(compatible,old,new))
    return old==new


def run(baseline):
    if sha(baseline)!=BASE:
        raise ValueError('Exact archived module from fd5a571 required')
    tables = load()
    previous = runpy.run_path(str(baseline))['compare_optical_tables']
    short,full,s = (tables[tag] for tag in ('short','full','schinke'))
    def grid(table):
        return set(zip(*[table[k] for k in ('wavelength_um','n','k')]))
    match = len(grid(short)&grid(full))
    stable = True
    cases = []
    gaps = {}
    for d in (.05,.5,1.,8.,40.):
        reports = []
        for j in (short,full):
            for reverse in (False,True):
                left,right,step_a,step_b = (j,s,.001,1e-7) if reverse else (s,j,1e-7,.001)
                kw = dict(left=left,right=right,thickness_um=d,k_step_left=step_a,k_step_right=step_b)
                result = mc.compare_optical_tables(**kw)
                stable &= compatible(previous(**kw),result)
                reports.append(result['published_bounds'])
        stable &= all(report==reports[0] for report in reports[1:])
        gaps[d] = []
        for row in reports[0]['rows']:
            nm = row['wavelength_nm']
            for tag in ('jellison','schinke_295K','schinke_temperature_envelope'):
                cases.append(dict(wavelength_nm=nm,source=tag,thickness_um=d,**audit(nm,row[tag],d)))
            for condition in ('at_295K','temperature_envelope'):
                pair = row[condition]
                gaps[d].append(dict(wavelength_nm=nm,condition=condition,
                        possible=pair['possible_k']['joint_interval'],robust=pair['robust_k']['joint_interval'],
                        **pair['minimum_power_gaps']))
    passed = bool(stable and match==9 and len(cases)==75 and all(c['passed'] for c in cases))
    return dict(plan=sha(PLAN),checker=sha(__file__),implementation=sha(mc.__file__),numpy=np.__version__,
                prior=BASE,unchanged_prior_fields_and_source_order=stable,matching_samples=match,
                passed=passed,k_samples_per_interval=1025,cases=cases,conditional_minimum_gaps=gaps)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('baseline',type=Path)
    p.add_argument('output',type=Path)
    args = p.parse_args()
    result = run(args.baseline)
    with args.output.open('xb') as out:
        out.write(gzip.compress(json.dumps(result,allow_nan=False,separators=(',',':')).encode(),mtime=0))
    print('Overall',result['passed'],'prior',result['unchanged_prior_fields_and_source_order'])
    print(len(result['cases']),{k:max(r[k] for r in result['cases']) for k in ('energy','centre','escape','slack')})
    raise SystemExit(0 if result['passed'] else 1)
