"""Test both emission factors against frozen forecasts. Local inputs only."""
import gzip
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

from scripts import score_transmission_si30 as t, score_franta_si30 as f

D = t.D
proj = t.fixed
SIGN = '4ff077b5a9984db599f6a8515fd19352ddb72bdae03a245fb2ac6b02a7d8e68a'


def target(p,nm,s):
    a,b,u,c,v,beta,g = p
    photon = D('6.62607015e-34')*299792458/(D('1.602176634e-19')*D('1e-9')*nm)
    result = []
    for x,y,w in ((a,b,u),(D(0),c,v)):
        occupation = 1/((w/(D('8.617e-5')*295)).exp()-1)
        for side in (-1,1):
            e = photon-g+side*w
            if not 0<e<1:
                raise ValueError('Outside tested energies')
            scale = 1+s*occupation if side<0 else occupation
            result.append(scale*(x*e.sqrt()+y*e**beta))
    return sum(result)*nm/(40000000*proj.PI),min(result)<0


def audit(p,nm,s):
    a,b,u,c,v,beta,g = np.asarray(p,float).T
    q = 1.602176634e-19
    light = 6.62607015e-34*299792458/(nm*1e-9)
    def phonon(w,A,B):
        x = np.exp(-w/(8.617e-5*295))
        def shape(delta):
            z = (light+q*(delta-g))/q
            return A*np.sqrt(z)+B*z**beta
        return ((1+(s-1)*x)*shape(-w)+x*shape(w))/(1-x)
    return 100*(phonon(u,a,b)+phonon(v,0,c))*nm*1e-9/(4*np.pi)


def assess(base):
    checked = proj.prior.checked
    checked(Path(t.__file__),'ccc12161cbe3bb9fc64043ede73407bf247258cc5e4765bacc69542dccaf6151')
    spec = json.loads(checked(proj.DOC/'indirect-si30-sign.json',SIGN))
    plan = json.loads(checked(proj.DOC/'indirect-si30-protocol.json',spec['plan']))
    models,_ = proj.forecast(base)
    x,y = f.load(base/'si30/franta')
    z = np.interp(np.array(proj.NM)/1000,x,y[-1]).imag
    if proj.digest(models)!=plan['forecasts'] or proj.digest(z.tolist())!=plan['franta']:
        raise ValueError('Changed predictions')
    del models['S300']
    models['F'] = {n:(D(str(float(v))),) for n,v in zip(proj.NM,z,strict=True)}
    src = checked(base/'si30/indirect/parameters.txt',spec['input'])
    levels = [tuple(map(D,line.split())) for line in src.decode('ascii').splitlines()]
    points = [[c+d*k for (c,d),k in zip(levels,bits,strict=True)]
              for bits in [(0,)*7,*product((-1,1),repeat=7)]]
    out = {}
    for s in (-1,1):
        tests = {key:[] for key in models}
        ratio = []
        negatives = []
        for nm in proj.NM:
            vals,flags = zip(*(target(p,nm,s) for p in points))
            np.testing.assert_allclose(audit(points,nm,s),np.array(vals,float),rtol=1e-13,atol=0)
            negatives.append(sum(flags))
            ratio.append(float(vals[0]/models['S'][nm][0]-1))
            for key,row in models.items():
                if nm in row:
                    ok = [all(t.gate(nm,row[nm][0],v)) for v in vals]
                    tests[key].append([int(ok[0]),sum(ok[1:])])
        out[s] = dict(check=[round(v,7) for v in ratio],negative=negatives,scores=tests)
    return dict(code=t.sha256(Path(__file__).read_bytes()).hexdigest(),sign=SIGN,
                rows=out,qualified=False)


if __name__=='__main__':
    with t.localcontext() as ctx:
        ctx.prec = 42
        result = assess(proj.prior.ROOT/'datasets')
    with Path(sys.argv[1]).open('xb') as fobj:
        fobj.write(gzip.compress(json.dumps(result,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    print(json.dumps(result))
