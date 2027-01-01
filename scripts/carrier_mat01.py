"""Necessary spectral constraints on an additive passive Drude correction."""
from fractions import Fraction as Q
import gzip
from itertools import combinations, product
import json
from pathlib import Path
import sys

import numpy as np
from scripts import flux_si30 as f

PLAN = f.PLAN.with_name("carrier-mat01-plan.json")
PIN = "30a44fe551b033d9643ada963414db7425267bdeec2e5aa5d508ed99e1ec2d96"
EPS,C = 8.8541878188e-12,299792458
WAVE = (810,820,830,840)
OMEGA = 2*np.pi*C*1e9/np.array(WAVE)
FACTOR = 4*np.pi*C*EPS*1e9


def load():
    if f.sha(PLAN)!=PIN:
        raise ValueError("Registration")
    base = PLAN.parents[2]/"examples/material-fit"
    paths = [PLAN.with_name("silicon-"+s+".json") for s in ("experimental-uncertainty","paired-error-limits")]
    paths.extend((base/"jellison-room-temperature.json",base/"silicon-295K.json"))
    if list(map(f.sha,paths))!=json.loads(PLAN.read_bytes())["files"]:
        raise ValueError("Source")
    first,second,j,s = [json.loads(p.read_bytes(),parse_float=Q) for p in paths]
    rows = []
    for w in WAVE:
        a,b = [next(u for u in seq if u["wavelength_nm"]==w)
               for seq in (first["comparison"]["rows"],second["measurements"])]
        i,h = [u["wavelength_um"].index(Q(w,1000)) for u in (j,s)]
        if not (b["independent_of_oxide_calibration"] and
                j["k"][i]==b["jellison_central_k"]==a["jellison_central_k"]):
            raise ValueError("Source alignment")
        rows.append((j["n"][i],j["k"][i],s["n"][h],a,b))
    return rows


def band(w,n,k,span,initial):
    # Exact rational arithmetic on the finite decimal records for the sign test.
    lo = ((n-Q(".01"))*(k-span)-Q("3.75")*initial[1])/w
    hi = ((n+Q(".01"))*(k+span)-Q("3.60")*initial[0])/w
    corners = []
    for x,y,g,h in product((n-Q(".01"),n+Q(".01")),(k-span,k+span),(3.60,3.75),initial):
        z = complex(x,y)**2-complex(g,h)**2
        corners.append(EPS*2*np.pi*C*1e9/w*z.imag)
    np.testing.assert_allclose([min(corners),max(corners)],np.array([float(lo),float(hi)])*FACTOR,
                               rtol=0,atol=1e-10)
    return lo,hi


def separation(intervals):
    fails = []
    for i,j in combinations(range(4),2):
        a,b = WAVE[i],WAVE[j]
        down = intervals[i][0]-intervals[j][1]
        fast = intervals[j][0]-Q(b*b,a*a)*intervals[i][1]
        for test,difference in zip(("decrease","growth"),(down,fast)):
            if difference>0:
                fails.append([a,b,test,float(difference)*FACTOR])
    bounds = np.array(intervals,float)*FACTOR
    return dict(bounds=bounds,negative=[w for w,u in zip(WAVE,intervals) if u[1]<0],violations=fails)


def spectral(rows):
    records = {}
    for case in ("central","expanded","temperature"):
        both = [[],[]]
        for w,(n,k,_,a,b) in zip(WAVE,rows):
            original = dict(central=[a["schinke_k_from_alpha"]]*2,expanded=a["schinke_k_interval_295K"],
                            temperature=a["conditional_k_envelope_293_to_303K"])[case]
            limits = (min(Q(".0005"),Q(".15")*k),b["jellison_propagated_k_limit"])
            for row,span in zip(both,limits):
                row.append(band(w,n,k,span,original))
        records[case] = list(map(separation,both))
    return records


def response(dc,tau):
    # Direct real current and a separate frequency-domain polarisation.
    current = dc/(1-1j*OMEGA*tau)
    chi = -dc/(EPS*tau*OMEGA*(OMEGA+1j/tau))
    np.testing.assert_allclose(chi,1j*current/(EPS*OMEGA),atol=1e-12,rtol=0)
    return current,chi


def sweep(rows):
    start = np.array([complex(s,a["schinke_k_from_alpha"]) for _,_,s,a,_ in rows])
    target = np.array([complex(n,k) for n,k,_,_,_ in rows])
    width = np.array([float(b["jellison_propagated_k_limit"]) for *_,b in rows])
    rho = np.arange(20,31)[:,None,None]*.0001
    tau = np.arange(1,5001)[None,:,None]*1e-18
    current,chi = response(1/rho,tau)
    value = np.sqrt(start**2+chi)
    z = start**2+1j*current/(EPS*OMEGA)
    n = np.sqrt(.5*(abs(z)+z.real))
    np.testing.assert_allclose(value,n+1j*z.imag/(2*n),atol=1e-12,rtol=0)
    dn,dk = abs(value.real-target.real),abs(value.imag-target.imag)
    nk = (dn<=.01).all(-1)
    eng = ((dk<=.0005)&(dk<=.15*target.imag)).all(-1)
    within = (dk<=width).all(-1)
    best = None
    if within.any():
        i,j = np.unravel_index(np.argmax((width-dk).min(-1)),within.shape)
        best = dict(ohm_cm=rho[i,0,0]*100,fs=tau[0,j,0]*1e15,n=value[i,j].real,k=value[i,j].imag)
    return dict(total=within.size,k=int(eng.sum()),joint=int((eng&nk).sum()),
                reported=int(within.sum()),reported_n=int((within&nk).sum()),example=best)


def mixtures():
    rng = np.random.default_rng(19922015)
    dc = rng.uniform(.1,100.,(512,7,1))
    tau = 10**rng.uniform(-18.,-12.,dc.shape)
    current,chi = response(dc,tau)
    g = EPS*OMEGA*chi.sum(1).imag
    np.testing.assert_allclose(g,current.real.sum(1),atol=1e-12,rtol=0)
    return int(np.sum((np.diff(g,axis=1)>=0).all(1)&
                      (np.diff(g/np.square(WAVE),axis=1)<=0).all(1)))


if __name__=="__main__":
    data = load()
    result = dict(plan=PIN,code=f.sha(__file__),spectra=spectral(data),sweep=sweep(data),controls=mixtures())
    output = json.dumps(result,allow_nan=False,separators=(",",":"),default=lambda x:x.tolist())
    with Path(sys.argv[1]).open("xb") as stream:
        stream.write(gzip.compress(output.encode(),mtime=0))
