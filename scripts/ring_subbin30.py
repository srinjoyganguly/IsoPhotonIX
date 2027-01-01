"""Can sampling explain the empty intersection at 89c4705?
Keep all 40fdb94 predictions. Replace only the observed centres for a sensitivity test.
Use all nine window pairs per mesh and the same 0.30 nm gate throughout.
"""
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from scripts import ring_oblique30 as o
from scripts.loaded_ring_x_spectra import FRACTIONS,spectra


def peaks(base,r,z,record):
    path,_,_,forecast=o.setup(base,r,z)
    _,device=o.read(path.parent,o.key(r,"plus-half"))
    if not z:
        o.check(o.digest(device)==record["audit"]["timing"]["plus-half"]["field_sha256"],"trace")
    peak=record["half" if z else "zero"]["peaks"][1]
    return resolved_centre(device,path,peak),forecast


def resolved_centre(device,path,peak):
    """Locate each time window's local drop maximum using signed projections."""
    o.check(peak["qualified"],"time gate")
    w0=peak["wavelength_um"]
    waves=w0+np.arange(-60,61)/400000
    def data(file,port,side):
        with np.load(file) as f:
            spectrum=spectra(f,waves)[:,:,port,side]
            t=f["time_um_c"]
            field=f["projections"][:,port,:,side].astype(float)
            basis=f.get("projection_wavelengths_um",[1.49,1.52,1.55,1.58,1.61])
        i=np.searchsorted(basis,w0)
        slope=(field[:,i]-field[:,i-1])/(basis[i]-basis[i-1])
        def log_derivative(w,n):
            s=slice(int(n*len(t)))
            e=field[s,i-1]+(w-basis[i-1])*slope[s]
            u=2j*np.pi*t[s]/w
            p=np.exp(u)
            return ((p@(slope[s]-e*u/w))/(p@e)).real
        return spectrum,log_derivative
    a,d=data(device,2,1)
    b,u=data(path,0,0)
    power=abs(a/b)**2
    np.testing.assert_allclose(power[:,60],peak["window_peak_power"],rtol=1e-12)
    out=[]
    for n,row in zip(FRACTIONS,power):
        i=row.argmax()
        diff=np.diff(row)
        o.check(0<i<120 and min(diff[:i])>0>max(diff[i:]),"multiple or clipped")
        def slope(w):
            return d(w,n)-u(w,n)
        o.check(slope(waves[i-1])>0>slope(waves[i+1]),"maximum")
        root=brentq(slope,waves[i-1],waves[i+1],xtol=1e-14)
        o.check(abs(root-waves[i])<=1.25e-6,"grid")
        out.append(1000*root)
    return np.array(out)


if __name__=="__main__":
    import sys
    guide=o.EV/"ring-oblique30.json.gz"
    o.check(o.digest(guide)=="31cf8203740d35a089fb2316f89b4beb8edf42c247b2e30f5a26cb1c63ff66b2","guide")
    records=json.loads(gzip.decompress((o.EV/"ring-grid-z-result.json.gz").read_bytes()))
    for mesh,row in json.loads(gzip.decompress(guide.read_bytes())).items():
        (a,p),(b,_)=[peaks(Path(sys.argv[1]),int(mesh),z,records["meshes"][mesh]) for z in (.5,0)]
        motion=-np.diff(row["index"],axis=-1)*p["peaks_um"][1]*1000/p["group_indices"]
        delta=motion[1:]-motion[0]
        s=(b[:,None]-a).ravel()
        w=(s[:,None,None,None]-motion[0])/delta
        rad=.30/abs(delta)
        for values in (w[-1],w):
            print(mesh,a,b,s.min(),s.max(),max(0.,(values-rad).max()),min(1.,(values+rad).min()))
            observed=s[-1:] if values.ndim==3 else s
            print((abs(motion[...,None]-observed)<=.30).sum((1,2,3)))
