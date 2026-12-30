"""Bound possible transmission bias in three models of spectral averaging."""
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

from scripts import check_silicon_intersections as src

PLAN = src.DOC/'band-si30-protocol.json'
PIN = '052e0d16bc69ed6a60fd88aa2a8cbb11dc2c70c7e09a44b93283466aeb592afd'
PAD = 1e-12
EDGES = np.linspace(.30,.37,513)
CASES = [(n,14.3) for n in range(750,831,10)]+[(830,110)]


def power(y,r,phase=0):
    """Incoherent or arbitrary phase (−1 lower and +1 upper) with real interfaces."""
    b = r*y
    return y*(1-r)**2 / ((1-phase*b)**2 if phase else 1-b*b)


def inverse(t,r):
    # Returns optical depth, using a rationalised positive root.
    b = (1-r)**2
    if np.any(t<=0) or np.any(t>=(1-r)/np.sqrt(r)):
        raise ValueError('Outside monotone inverse branch')
    return -np.log(2*t/(b+np.hypot(b,2*r*t)))


def limits(w,k,nm,d,wanted,method):
    """Overbound the unknown surface reflectance by splitting it into bins.

    A nominal monochromatic reduction, B instrument sensitivity, C all phases.
    For k=a lambda+b the derivative of k/lambda has constant sign per segment.
    Transmission increases with y and decreases with R in all three bounds.
    """
    if not (method in ('A','B','C') and np.all((k>0)&(k<=.03))
            and w[0]<=nm<=w[-1] and wanted>.0001 and d>0):
        raise ValueError('Unsupported band')
    depth = 4000*np.pi*d/nm
    a,b = EDGES[:-1],EDGES[1:]
    lo,hi = nm*np.min(k/w),nm*np.max(k/w)
    scale = int(method!='A')
    all_phases = int(method=='C')
    tmax = 1+.03*scale
    left = power(np.exp(-depth*hi*(1+.05*scale)),b*(1+.01*scale),-all_phases)*(1-.03*scale)
    right = power(np.exp(-depth*lo*(1-.05*scale)),a*(1-.01*scale),all_phases)*tmax
    # |1-r_complex^2|^2/(1-|r_complex|^2)^2 = 1+(k/n)^2
    right *= 1+all_phases*(k.max()/3.5)**2
    if scale:
        lo = np.min(inverse(right,b))/depth
        hi = np.max(inverse(left,a))/depth
    lo,hi = float(lo-PAD),float(hi+PAD)
    tol = min(.0005,.15*wanted)

    def wings(h):
        # Mix in a fraction f of unknown outside light, transmission [0,1].
        low = power(np.exp(-depth*(wanted+h)),b)
        high = power(np.exp(-depth*(wanted-h)),a)
        return max(0.,float(np.minimum.reduce(np.maximum(1-high/left,(low-right)/(tmax-right))))-PAD)

    status = ('R' if wanted-tol<=lo<=hi<=wanted+tol else
              'C' if lo<=wanted<=hi else 'G' if lo<=wanted+tol and hi>=wanted-tol else 'X')
    # R can miss the exact centre. Keep a separate exact-centre flag.
    return lo,hi,status+('+' if lo<=wanted<=hi else '-'),wings(0.),wings(tol)


def check(w,k,nm,d,arms):
    """Independently solve the complex interface equations at sampled wavelengths."""
    n = 3.67
    r = ((n-1)/(n+1))**2
    wave = np.linspace(w[0],w[-1],17)
    kval = np.stack([np.interp(wave,w,x) for x in k])[:,:,None]
    optical = 4000*np.pi*d*kval/wave[:,None]
    index = n+1j*kval
    surface = (index-1)/(index+1)
    actual = abs(surface)**2
    if np.max(abs(actual/r-1))>.01:
        raise ValueError('Sample outside reflectance bounds')
    maximum = np.zeros(3)
    for arm,sign in [('A',0),('B',-1),('B',1),('C',-1),('C',1)]:
        y = np.exp(-optical*(1+sign*.05))
        if arm=='C':
            p = np.sqrt(y)*np.exp(1j*np.arange(128)*np.pi/128)
            matrix = np.empty(p.shape+(4,4),complex)
            for j,row in enumerate(((1,-1,-p,0),(-1,-index,index*p,0),
                                    (0,p,1,-1),(0,index*p,-index,-1))):
                for i,v in enumerate(row):
                    matrix[...,j,i] = v
            t = abs(np.linalg.solve(matrix,[-1.,-1.,0.,0.])[...,3])**2
            factor = (1+(kval/n)**2)
            airy = y*(1-actual)**2*factor/abs(1-(surface*p)**2)**2
            maximum[:2] = np.maximum(maximum[:2],[abs(t-airy).max(),
                abs(t.mean(-1,keepdims=True)-factor*power(y,actual)).max()])
        else:
            t = power(y,r if arm=='A' else actual)
        # Include individual lines and a positive broadband average.
        for obs in (t,t.mean(axis=1)):
            obs = obs*(1-.03*sign)
            lower,upper = .5*np.log(r),64.
            for _ in range(54):
                mid = (upper+lower)/2
                above = power(np.exp(-mid),r)>obs
                lower,upper = np.where(above,mid,lower),np.where(above,upper,mid)
            maximum[2] = max(maximum[2],np.max(abs(inverse(obs,r)-lower)))
            apparent = lower*nm/(4000*np.pi*d)
            lo,hi = arms[arm][:2]
            if not (lo<=apparent.min()<=apparent.max()<=hi):
                raise ArithmeticError('Outside enclosure')
    if not np.all(maximum<1e-11):
        raise ArithmeticError(maximum)
    return maximum


def evaluate(root):
    plan = json.loads(src.checked(PLAN,PIN))
    src.checked(PLAN.with_name('band-si30-inverse.json'),
                '60c049a56f8a55d3b38e00a16e36c7ef00577043907bd44ea77848bf86aa4995')
    src.checked(Path(src.__file__),plan['reader'])
    src.checked(src.DOC/'wafer-si30-protocol.json',plan['wafer'])
    tables,_,_ = src.inputs(root,json.loads(src.checked(src.PLAN,plan['tables'])))
    worst = np.zeros(3)
    rows = {}
    for key,half,(mode,col) in product('JS',(5,10),[('centre',0),('round',2),('limit',1)]):
        records = []
        for nm,d in CASES:
            w = np.arange(nm-half,nm+half+1,5)
            values = np.array([tables[key][x] for x in w],float)/(np.pi if key=='S' else 1)
            width = values[:,col] if col else 0
            k = np.stack((values[:,0]-width,values[:,0]+width))
            target = float(tables['W'][nm][0])
            arms = {a:limits(w,k,nm,d,target,a) for a in 'ABC'}
            worst = np.maximum(worst,check(w,k,nm,d,arms))
            records.append(dict(anchor=bool(key=='J' and w[0]<=805 and w[-1]>=765),
                mask=''.join(v[2] for v in arms.values()), negative=[a for a,v in arms.items() if v[0]<0],
                detail=[(a,b,x,y) for a,b,_,x,y in arms.values()] if nm in (810,830) else None))
        rows[f'{key}-{half}-{mode}'] = records
    return dict(protocol=PIN,script=sha256(Path(__file__).read_bytes()).hexdigest(),
                cases=CASES,errors=worst.tolist(),rows=rows)


if __name__=='__main__':
    data = evaluate(Path(sys.argv[1]))
    with Path(sys.argv[2]).open('xb') as output:
        output.write(gzip.compress(json.dumps(data,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    print(data['errors'])
    for key,items in data['rows'].items():
        print(key,*[i['mask'] for i in items])
