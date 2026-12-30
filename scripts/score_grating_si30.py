"""Local evaluation of the plotted black signal, without extending the time range."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import zlib

import numpy as np

from scripts import grating_si30 as f


def trace(pdf):
    # Fixed source only. Object 3 contains Fig. 3 before its caption.
    plan = json.loads((f.DOC/'grating-si30-protocol.json').read_bytes())
    if f.digest(pdf)!=plan['paper']:
        raise ValueError("Different edition")
    x = re.finditer(rb'(\d+) 0 obj[\n\r]*.{1,500}?\bstream[\r\n]+(.*?)endstream',pdf.read_bytes(),re.S)
    b = zlib.decompress(next(u[2] for u in x if u[1]==b'3'))
    if len(b)!=1032962 or b'0 G\n1 J 3.015 w []0 d' not in b[20260:20288]:
        raise ValueError('Missing solid black path')
    ticks = np.cumsum(np.array(re.findall(rb'1 0 0 1 ([.\d]+) [0-9.]+ cm',b[61580:61900])[:7],float))
    if len(ticks)!=7 or not 394<ticks[1]<397 or b'56.584 -20.31 m' not in b[416584:441717]:
        raise ValueError('Time labels changed')
    # Linear calibration from the seven native x positions.
    coord = np.arange(-200,1001,200)
    line = np.poly1d(np.polyfit(ticks,coord,1))
    if max(abs(line(ticks)-coord))>.1:
        raise ValueError('Uneven clock')
    block = b[20288:61580]
    origin = float(block.split()[5])
    xy = np.array(re.findall(rb'([-.\d]+) ([-.\d]+) l\b',block),float)
    x,y = np.vstack([[0,0],xy]).T
    if len(x)!=2587 or not np.all(np.diff(x)>0):
        raise ValueError('Unexpected support')
    return line(x+origin),y


def mean(t,y,a,b):
    if a<t[0] or b>t[-1]:
        return np.nan
    x = np.r_[a,t[(t>a)&(t<b)],b]
    return np.trapezoid(np.interp(x,t,y),x)/(b-a)


def bounds(obs,p):
    # Bound each numerator and positive denominator independently within
    # each conductivity bin, then restore the shared conductivity constraint.
    g = f.means(np.linspace(109,163,1025),p)
    a,b = g[:10],g[10:,None,:]
    low = a[:,1:]-b[:,:,:-1]
    high = a[:,:-1]-b[:,:,1:]
    if low.min()<=0:
        raise ArithmeticError("Inadequate bin width")
    l,h = low[:,1:]/high[:,:1],high[:,1:]/low[:,:1]
    y = obs[:,:,:,None]
    lower = np.nanmax(np.maximum(0,np.maximum(y-h,l-y)),axis=(0,1,2)).min()
    upper = np.nanmax(np.maximum(abs(y-h),abs(l-y)))
    return [float(lower)-1e-12,float(upper)+1e-12]


def score(pdf,record):
    path = f.DOC/'grating-si30-freeze.json'
    if f.digest(path)!='c0c89432978bdb125b2fce959be4e26fbb686f1675bebaf6d548f3d58e1b5245':
        raise ValueError('Forecast binding changed')
    freeze = json.loads(path.read_bytes())
    d = json.loads(record.read_bytes())
    curves = [r['signals'] for r in d['models'].values()]
    if (list(map(int,d['models']))!=[109,136,163,99,108,117] or
        freeze['model']!=f.digest(f.__file__) or d['script']!=freeze['model'] or
        sha256(json.dumps(curves,separators=(',',':')).encode()).hexdigest()!=freeze['curves']
        or not all(r['passed'] for r in d['models'].values())):
        raise ValueError('Unverified forecasts')
    t,y = trace(pdf)
    pre = mean(t,y,-200,-50)
    rise = [t[np.flatnonzero((t>=-25)&(y>=pre+q*(y.max()-pre)))[0]] for q in (.1,.5,1)]
    obs = np.array([f.profiles(np.array([mean(t,y,a+s,a+s+w) for a,w in
          [*((x,40) for x in f.TIMES),(600,200),(800,200)]])) for s in (-1,0,1)])
    errors = {}
    for k,row in d['models'].items():
        e = abs(obs-np.array(row['signals'])[:,None])
        errors[k] = [[[round(x,6) if np.isfinite(x) else None for x in q] for q in m]
                     for m in e.max(axis=-1)]
    return dict(code=f.digest(__file__),forecast=f.digest(record),end=t[-1],rise=rise,
        available=np.isfinite(obs).all(-1).tolist(),errors=errors,
        envelope=[bounds(obs,p) for p in (1,2)])


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('pdf','forecast','out'):
        cli.add_argument(key,type=Path)
    a = cli.parse_args()
    result = score(a.pdf,a.forecast)
    print(result)
    with a.out.open("xb") as stream:
        stream.write(gzip.compress(json.dumps(result,allow_nan=False,separators=(',',':')).encode(),mtime=0))
