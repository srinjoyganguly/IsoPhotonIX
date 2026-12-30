"""Fig. 1b marker calibration, exact time integration and reference bounds."""
import gzip
import json
from pathlib import Path
import re
import sys
import zlib

import numpy as np

from scripts import diffraction_si30 as w, score_grating_si30 as prior

g = w.g
K = [109,136,163,108]
START = np.r_[g.TIMES,600,800]
WIDTH = np.r_[np.full(10,40.),200,200]


def observations(pdf):
    t,y = prior.trace(pdf)
    decays = np.array([g.profiles(np.array([prior.mean(t,y,x+s,x+s+d)
        for x,d in zip(START,WIDTH)])) for s in (-1,0,1)])
    if not np.array_equal(np.isfinite(decays).all(-1),[[1,1],[1,1],[1,0]]):
        raise ValueError('Changed timing support')
    b = zlib.decompress(re.search(rb'[\r\n]3 0 obj[\n\r]*.{1,500}?\bstream[\r\n]+(.*?)endstream',
                                 pdf.read_bytes(),re.S)[1])
    move = rb'1 0 0 1 ([-.\d]+) ([-.\d]+) cm 0 0 m'
    xy = []
    for x,y,path in re.findall(rb'q '+move+rb'\n(.*?)\nh\n',b[548500:751210],re.S):
        if float(y)<0:
            continue
        pts = np.array(re.findall(rb'([-.\d]+) ([-.\d]+) c',path),float)
        xy.append(np.array([x,y],float)+.5*(pts.min(0)+pts.max(0)))
    tick = np.array(re.findall(move,b[751970:752410]),float)
    if len(xy)!=133 or tick.shape!=(9,2):
        raise ValueError('Missing markers or ticks')
    def axis(x,labels,c):
        p = np.poly1d(np.polyfit(x,labels,1))
        if max(abs(p(x)-labels))>1e-4*np.ptp(labels):
            raise ValueError('Tick alignment')
        return p(c)
    x,y = np.array(xy).T
    return (axis(tick[:4,0].cumsum(),[300,350,400,450],x),
            axis(tick[4:,1].cumsum(),np.arange(4,9)/20,y),decays)


def integrated(a,k):
    # A(u)=b+s*u in each cell. Integrate d(log u) exactly.
    if a[0]!=0:
        raise ValueError('Nonzero field at zero contrast')
    t = g.tau(np.asarray(k)[:,None,None])
    step = len(a)-1
    u = np.arange(step)/step
    s = np.diff(a)*step
    b = a[:-1]-s*u
    l = np.maximum(u,np.exp(-(START+WIDTH)[:,None]/t))
    d = np.maximum(0,np.minimum(u+1/step,np.exp(-START[:,None]/t))-l)
    log = np.log1p(d/l)
    x = b*log+s*d
    p = abs(b)**2*log+2*(s*b.conj()).real*d+abs(s)**2*d*(l+.5*d)
    return [np.sum(z*t,axis=2)/WIDTH for z in (p,x)]


def diff(v):
    return v[:,None,:10]-v[:,10:,None]


def readout(a,obs):
    d,b = map(diff,integrated(a,K))
    z = np.stack([d,d+20*(a[-1].conjugate()*b).real])
    if not np.all(np.isfinite(z)) or np.min(z[...,:1])<=0:
        raise ValueError('Nonpositive contrast')
    profiles = z[...,1:]/z[...,:1]
    err = np.nanmax(abs(profiles[:,:,None]-obs),axis=(2,3,4))
    # Every nonzero reference must also satisfy each scalar half-plane.
    bound = np.zeros(len(K))
    for sign in [-1,1]:
        h = obs+sign*.05
        excess = sign*(d[:,None,:,1:]-h*d[:,None,:,:1])
        radius = 2*abs(b[:,None,:,1:]-h*b[:,None,:,:1])
        bound = np.maximum(bound,np.nanmax(excess/radius,axis=(1,2,3))/abs(a[-1]))
    return profiles,np.vstack([err,bound])


def lower(a,obs):
    k = np.linspace(109,163,257)
    if a[0]!=0 or not a[-1] or not np.all(np.isfinite(a)):
        raise ValueError('Invalid field')
    # A/u in each cell lies between its two complex endpoint ratios.
    z = a[1:]*((len(a)-1)/np.arange(1,len(a)))
    low = min((z*a[-1].conjugate()).real/abs(a[-1]))
    if low<=0 or np.min((np.diff(a)*a[:-1].conj()).real)<0:
        raise ValueError('Unverified monotonicity')
    power = integrated(a,k)[0]
    ref = g.means(k,2).T
    if np.any(power<low**2*ref*(1-1e-10)) or np.any(power>max(abs(z))**2*ref*(1+1e-10)):
        raise ValueError('Envelope mismatch')
    lo = power[1:,None,:10]-power[:-1,10:,None]
    hi = power[:-1,None,:10]-power[1:,10:,None]
    if np.min(lo)<=0:
        raise ValueError('Invalid bound')
    miss = np.maximum(obs-hi[:,None,:,1:]/lo[:,None,:,:1],lo[:,None,:,1:]/hi[:,None,:,:1]-obs)
    return float(np.nanmax(miss,axis=(1,2,3)).min())-1e-10


def score(root,pdf,out):
    path = g.DOC/'diffraction-si30-seal.json'
    if (g.digest(path)!='41983f81da9fa4dec96e6c6dda882d0304cf8c8c726e04137c7cea8806c83b24'
        or g.digest(w.PLAN)!='fde60fbaec1159a68441de04ea3727a1547a91bae151e4d2e74dd125d8078a4d'
        or g.digest(prior.__file__)!='78a9ddea9c96f00bd31613d132c1a2b745f6770b3b72b943780afec05bc719f6'
        or g.digest(g.__file__)!='bb216e02f156112cc91459d83f996622a3e215a2dcf27b98b54e897bda45b856'):
        raise ValueError('Source changed')
    meta = json.loads(path.read_bytes())
    t,y,obs = observations(pdf)
    static,records,details,checks = [],[],[],[]
    for linear in (0,1):
        index = w.law(root,linear)
        if w.seal(index)!=meta['curves'][linear] or g.digest(w.__file__)!=meta['worker']:
            raise ValueError('Prediction drift')
        pred = abs(w.film(index(t))[1])**2
        e = pred-y
        static.append([int(sum(abs(e)<=.025)),max(abs(e)),max(abs(e-e[t.argmin()])),
                       bool(pred[t.argmax()]<pred[t.argmin()] and y[t.argmax()]<y[t.argmin()])])
        for d in w.RISES:
            stages = []
            for m,n in [(64,64),(192,128)]:
                rows = []
                for i in range(-1,n+1,8):
                    block = root/f'{linear}-{d}-{m}'/f'{i}.json'
                    key,q = json.loads(block.read_bytes())
                    if key!=[meta['worker'],g.digest(w.PLAN),meta['curves'][linear],linear,d,m]:
                        raise ValueError('Stale result')
                    rows.extend(q)
                if (len(rows)!=n+2 or not all(np.isfinite(x).all() for x in rows)
                    or [(j,len(x)) for j,x in enumerate(rows) if len(x)!=2]!=[(1,6),(n//2+1,5),(n+1,5)]):
                    raise ValueError('Missing audit')
                z = np.array([complex(*x[:2]) for x in rows])
                checks.append([max(max(x[2:5]) for x in rows if len(x)>2),
                               rows[1][5],abs(z[0]*1e5/w.slope(index,d)-1)])
                a = z[1:]
                p,err = readout(a,obs)
                stages.append([a,p])
                details.append([rows,p.tolist(),err.tolist()])
            b,q = stages[0]
            records.append([np.max(abs(a[::2]-b))/max(abs(a)),np.max(abs(q-p)),lower(a,obs),
                            *err.ravel()])
    check = np.max(checks,axis=0)
    rows = np.array(records)
    numeric = np.all(check<=[1e-8,1e-10,.001]) and np.all(rows[:,:2]<=.001)
    def save(p,d):
        with p.open('xb') as f:
            f.write(gzip.compress(json.dumps(d,allow_nan=False,separators=(',',':')).encode(),mtime=0))
    file = out.with_suffix('.detail.gz')
    save(file,details)
    save(out,dict(code=g.digest(__file__),seal=g.digest(path),detail=g.digest(file),static=static,
                  checks=check.tolist(),numerical=bool(numeric),available=int(np.isfinite(obs).all(-1).sum()),
                  rows=[[float(f'{x:.7g}') for x in r] for r in rows],
                  static_pass=[x[0]==len(t) and x[-1] for x in static]))


if __name__=='__main__':
    score(*map(Path,sys.argv[1:]))
