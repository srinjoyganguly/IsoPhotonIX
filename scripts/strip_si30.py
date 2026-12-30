"""Conditional silicon loss in an ideal 500 x 220 nm strip. All lengths in um."""
from hashlib import sha256
from pathlib import Path
import gzip
import json
import platform
import resource
from time import perf_counter

import numpy as np

from backend import material_comparison as mc
from backend.open_vector_modes import solve_vector_section
from scripts.reduce_lossy_target import balanced

RULE = Path('docs/verification/strip-si30-protocol.json')
PIN = 'e81a8242a25bf67843663708e9b58381e661874e864ab62b56c034ca993c6791'
GRIDS = [(2.4,60),(2.4,80),(2.4,100),(3.,80)]
SECTORS = ('odd-even','even-odd')


def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def inputs():
    if sha(RULE)!=PIN or any(sha(p)!=h for p,h in json.loads(RULE.read_bytes())['pins'].items()):
        raise ValueError('Changed control')
    def read(name):
        return mc._samples(json.loads(Path('examples/material-fit',name+'.json').read_bytes()))
    a,b=read('silicon-295K'),read('jellison-room-temperature')
    for row in mc._published_uncertainty(a,b,'left')['rows']:
        n=row['wavelength_nm']
        if n in (810,830):
            for src,table,k,edges in (('S',a,row['schinke_k_from_alpha'],row['schinke_k_interval_295K']),
                                      ('J',b,row['jellison_central_k'],row['jellison_k_interval'])):
                yield n,src,table[n/1000].real,[0.,edges[0],k,edges[1]]


def aperture(mode,r):
    from scipy.ndimage import map_coordinates
    n=mode['E'].shape[1]
    y,z=np.meshgrid(np.arange(-40,41),np.arange(-24,25),indexing='ij')
    points=np.array([y,z])*r/40+n/2
    def at(f,j):
        offset=np.eye(2)[j,:,None,None]/2
        return map_coordinates(f,points-offset,order=1,mode='constant',cval=np.nan)
    e,h=mode['E'],mode['H']
    return np.stack([at(e[1],0),at(e[2],1),at(h[1],1),at(h[2],0)])


def material(mode,eps,wave):
    e,h=mode['E'],mode['H']
    twice_flux=np.sum(e[1]*h[2].conj()-e[2]*h[1].conj()).real
    if not np.isfinite(twice_flux) or twice_flux<=0:
        raise ValueError("Nonpositive forward power")
    return float(2*np.pi/wave*np.sum(eps.imag*abs(e)**2)/twice_flux)


def quartet(n,sector,src,grid,index,ks):
    w=n/1000
    span,r=GRIDS[grid]
    count=round(span*r)
    rows=[]
    fields=[]
    for k in ks:
        t=perf_counter()
        m=solve_vector_section(dict(size_um=[.5,.22],index=[index,k]),span_um=[span]*2,
            grid=[count]*2,wavelength_um=w,background_index=[1.44,0],pml_um=.18,guess_index=index,
            mode_count=1,single_mode_refinement=True,mirror_sector=sector)[0]
        if k==0:
            base=m
        fields.append(aperture(m,r))
        f=m['transverse_Ez_fraction']
        hashes=[sha256(m[a].tobytes()).hexdigest() for a in ('E','H','eps')]
        rows.append(dict(k=k,neff=float(m['n_eff'].real),rate=float(2*m['beta'].imag),hashes=hashes,
            residual=m['residual'],tail=m['pml_fraction'],polarization=1-f if sector==SECTORS[0] else f,
            dissipation=material(m,m['eps'],w),perturbation=material(base,m['eps'],w)))
        print(n,sector,src,grid,k,round(perf_counter()-t,4),resource.getrusage(0).ru_maxrss,flush=True)
    return rows,np.asarray(fields)


def save(path,data):
    with path.open('xb') as f:
        f.write(gzip.compress(json.dumps(data,allow_nan=False,separators=(',',':')).encode(),mtime=0))


def cases(folder):
    import scipy
    for n,src,index,ks in inputs():
        for sector in SECTORS:
            for g in range(4):
                tag=f'{n}-{sector}-{src}-{g}'
                cfg=[n,sector,src,g,index,ks]
                ident=dict(spec=cfg,rule=PIN,source=sha(__file__),platform=platform.python_version(),
                           numpy=np.__version__,scipy=scipy.__version__)
                store=folder/(tag+'.json.gz')
                sample=folder/(tag+'.npy')
                if not store.exists():
                    rows,eh=quartet(*cfg)
                    with sample.open('xb') as f:
                        np.save(f,eh,allow_pickle=False)
                    save(store,dict(identity=ident,rows=rows,fields=sha(sample)))
                rec=json.loads(gzip.decompress(store.read_bytes()))
                if rec['identity']!=ident or rec['fields']!=sha(sample):
                    raise ValueError('Changed mode checkpoint')
                yield (n,sector,src,g),(index,rec['rows'],np.load(sample,allow_pickle=False),sha(store))


if __name__=='__main__':
    import sys
    root=Path(sys.argv[1])
    root.mkdir(exist_ok=True)
    if len(dict(cases(root)))!=32:
        raise ValueError("Incomplete quartets")
