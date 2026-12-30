"""Audit the specimen boundary and rerun a shorter, explicitly retrospective fit.

python -m scripts.wafer_si30 WANG_TABLE.csv ISFH_ARCHIVE.zip OUTPUT.gz
The pinned transcript format is in check_silicon_transfer. Derived quantities
only. No raw transmittance samples or calibration covariances are available.
"""
import csv
from fractions import Fraction as Q
import gzip
from itertools import product
import json
from math import exp, log, sqrt
from pathlib import Path
import sys

import numpy as np

from scripts import forecast_silicon_midpoints as f, score_silicon_midpoints as s

PROTOCOL = f.DOC/'wafer-si30-protocol.json'
PIN = '0e02bea1b33d8810a863e0efa96a4e8d42a0fcb4b1f86659076a1d3383a07675'


def lower(alpha, width, pct):
    """Exact lower bound on the squared relative combined uncertainty.

    z = alpha d, q = R² exp(-2z). The magnitude of the logarithmic T
    sensitivity of alpha is (1-q)/(z (1+q)). Upper-bound q by replacing
    exp(2z) in its denominator by the first three nonnegative terms.
    """
    a,d,u = map(Q,(alpha,width,pct))
    if min(a,d,u)<=0:
        raise ValueError('Positive printed values required')
    half = Q(5) if a>=1000 else Q('.5')
    z0,z1 = (a-half)*d*95/10**6,(a+half)*d*105/10**6
    q = Q('.37')**2/(1+2*z0+2*z0*z0)
    elasticity = (1-q)/(1+q)/z1
    square = 25+9*elasticity**2  # percent squared
    hi = u+Q('.05')
    return dict(minimum_pct=sqrt(square), upper_pct=float(hi), excluded=square>hi**2)


def derivatives(alpha, um, r=.33):
    """Wang equations 2–6 with no Type A term. Compare a direct inversion."""
    d = um*1e-4
    z = alpha*d
    y = exp(-z)
    q = (r*y)**2
    t = y*(1-r)**2/(1-q)
    def invert(d,r,t):
        b = (1-r)**2
        return -log(2*t/(b+sqrt(b*b+4*(r*t)**2)))/d
    x = (1-q)/(1+q)/z
    exact = np.array([-1,x*(2*q/(1-q)-2*r/(1-r)),-x])
    step = 1e-5
    h = np.array([d,r,t])
    check = [(invert(*(h+v))-invert(*(h-v)))/(2*step*alpha) for v in np.diag(h*step)]
    np.testing.assert_allclose(check,exact,atol=1e-8,rtol=0)
    return float(np.linalg.norm(exact*[5,1,3])),float(max(abs(exact-check)))


def transfer(wave,k,u,truth,uncertainty,prior):
    # Remove 830 and 840 before fitting. Inspect only bracketed midpoints.
    w,y,e = wave[:9], k[:9], u[:9]
    targets = w[:-1]+5
    np.testing.assert_array_equal(targets,f.TARGET[:8])
    forecast = f.envelope(w,y,e,targets)['models']
    corners = [f.wang.absorption_models(w,y*(1+e*sign),targets)
               for sign in product((-1,1),repeat=len(y))]
    # Independent QR solve including each corner for the nonlinear k transform.
    design = np.stack([np.ones(len(w)),1000/w],axis=1)
    a,b = np.linalg.qr(design)
    all_y = y*(1+e*np.array([(0,)*9,*product((-1,1),repeat=9)]))
    coefs = np.linalg.solve(b,a.T@np.sqrt(all_y/w).T)
    root = coefs[0]+1000/targets[:,None]*coefs[1]
    if np.min(root)<=0:
        raise ValueError('Nonpositive root branch')
    checks = dict(root_absorption=(root**2*targets[:,None]).T,
                  linear_k=(all_y[:,:-1]+all_y[:,1:])/2)
    output = {}
    for name,arm in forecast.items():
        values = checks[name]
        np.testing.assert_allclose([r[name] for r in corners],values[1:],rtol=0,atol=1e-15)
        np.testing.assert_allclose([arm['k'],arm['low'],arm['high']],
            [values[0],values.min(0),values.max(0)],rtol=0,atol=1e-15)
        score = s.evaluate(truth[:8],uncertainty[:8],arm)
        def within(p,h):
            return np.all(abs(p-h)<=np.minimum(.0005,.15*h),axis=0)
        ends = [truth[:8]*(1+i*uncertainty[:8]) for i in (-1,1)]
        central = within(values[:1],truth[:8])
        fixed = within(values[:1],ends[0])&within(values[:1],ends[1])
        full = within(values,ends[0])&within(values,ends[1])
        for mask,key in ((central,'central_absolute_relative'), (fixed,'both_endpoints'),
                         (full,'training_and_target_endpoints')):
            np.testing.assert_array_equal(mask,np.all(score[key],axis=1))
        old = np.array(prior[name]['k'][:8])
        output[name] = dict(change=(values[0]-old).tolist(),central=central.tolist(),
            fixed=fixed.tolist(),robust=full.tolist(),maximum=score['max_absolute'])
    return output


def run(table,archive):
    plan = json.loads(f.checked(PROTOCOL,PIN))
    old = json.loads(f.checked(f.PLAN,plan['observations']))
    record = f.DOC/'silicon-midpoints.json.gz'
    if f.digest(record)!=plan['archive']:
        raise ValueError('Changed historical comparison')
    shot = f.DOC/'silicon-midpoints-forecast.json.gz'
    packed = json.loads(gzip.decompress(shot.read_bytes()))
    if s.assess(archive,shot)!=json.loads(gzip.decompress(record.read_bytes())):
        raise ValueError('Historical midpoint mismatch')
    wave,k,u,_ = f.wang.read_table(table)
    obs,uncertainty = s.reference(archive,old['isfh'])
    arms = transfer(wave,k,u,obs,uncertainty,packed['single_wafer']['models'])
    rows = []
    worst = 0.
    for row in csv.DictReader(f.checked(table,old['wang']).splitlines()):
        a,p = row['alpha_cm_inverse'],row['expanded_percent']
        for d in ('14.3','110'):
            result = lower(a,d,p)
            nominal,error = derivatives(float(a),float(d))
            worst = max(worst,error)
            if nominal<result['minimum_pct']:
                raise ArithmeticError('Invalid lower bound')
            rows.append(dict(nm=int(row['nm']),um=float(d),type_b_at_R033_pct=nominal,**result))
    return dict(protocol=PIN,script=f.digest(Path(__file__)),forecast=f.digest(Path(f.__file__)),
                scoring=f.digest(Path(s.__file__)),derivative_error=worst,rows=rows,
                midpoint_nm=f.TARGET[:8].tolist(),models=arms)


if __name__=='__main__':
    result = run(*map(Path,sys.argv[1:3]))
    raw = json.dumps(result,allow_nan=False,separators=(',',':')).encode()
    with Path(sys.argv[3]).open('xb') as f_out:
        f_out.write(gzip.compress(raw,mtime=0))
    print([row for row in result['rows'] if row['excluded']])
    print(result['models'])
