"""Recheck the archived r24/r28 study or full-z pair, optionally with native MPB replay.

Run as scripts.recheck_bend30 [--translated] [--native] from the checkout with
the original private calibration archives. Native replay requires one pinned
CPU, single-threaded Meep 1.35, MEEP_BACKEND=cpu and CUDA hidden.
"""
import argparse
from contextlib import contextmanager, ExitStack
import gzip
import json
from pathlib import Path
import shutil

import numpy as np
from scripts import bend30_clock as c


def packet(name):
    return json.loads(gzip.decompress(c.PLAN.with_name("circuit-"+name+".json.gz").read_bytes()))


@contextmanager
def material(folder):
    """Expose a private lossless HDF archive during replay only."""
    path=folder/"structure.h5"
    expected=c.read(folder/"material.json")["file"]
    if path.exists():
        if c.sha(path)!=expected:
            raise ValueError(path)
        yield
        return
    with gzip.open(path.with_suffix(".h5.gz")) as src,path.open("xb") as dst:
        shutil.copyfileobj(src,dst,1<<20)
    if c.sha(path)!=expected:
        raise ValueError(path)
    saved=path.stat()
    try:
        yield
    finally:
        now=path.lstat()
        if saved.st_ino!=now.st_ino or now.st_nlink!=1 or c.sha(path)!=expected:
            raise ValueError("Preserving modified replay file")
        path.unlink()


def unpack(values):
    return np.asarray(values)@[1.,1j]


def angle(s):
    cross,bar=s[:,:2].T
    return np.arctan2(2*(cross*bar.conj()).imag,abs(bar)**2-abs(cross)**2)/2


def wrap(t):
    return (t+np.pi/2)%np.pi-np.pi/2


def check_spectrum(ref,dev,measured):
    def power(f,j):
        e,h=f[f"E{j}"].astype(np.clongdouble),f[f"H{j}"].astype(np.clongdouble)
        return np.array([np.vdot(h[i::3],e[i::3]).real for i in range(3)])
    with np.load(ref/"fields.npz") as a,np.load(dev/"fields.npz") as b:
        inc=-power(a,3)
        flux=np.stack([power(b,j) for j in range(4)],axis=1)*[-1,-1,1,1]
        close(flux/inc[:,None],measured,1e-12)


def close(x,y,tol=1e-13):
    np.testing.assert_allclose(x,y,rtol=0,atol=tol,equal_nan=False)


def delta(x,wave,source,target):
    shift=target-source
    return angle(x)*shift/source,4*np.pi*shift/wave,np.zeros(len(wave))


def audit(shifted,native):
    from scripts import review_bend30 as r,review_bend30_z as z
    key="bend30-z" if shifted else "bend30"
    result=packet(key)
    forecast=packet(key+"-prediction")
    keys=(0,1) if shifted else ("24","28")
    root=c.ROOT/"z" if shifted else c.ROOT
    if native:
        with ExitStack() as stack:
            for m in (keys if shifted else (16,20,24,28)):
                stack.enter_context(material(root/f"mask{m}"))
            if shifted:
                mp=c.solver()
                mp.verbosity(0)
                replay=z.report(mp)
            else:
                replay=r.report()
            if r.b.encoded(replay)!=c.PLAN.with_name("circuit-"+key+".json.gz").read_bytes():
                raise ValueError("Native review not reproduced")
    wave=1/np.array(c.model()["frequency_per_um"])
    def split(rows):
        return np.array([v["index"] for v in rows]).reshape(3,2)@[1,-1]
    if shifted:
        base=unpack(packet("bend30")["stages"]["24"]["s"])
        source=split(packet("bend30-prediction")["modes"]["24"]["bands"])
    else:
        base=unpack(packet("bend-opposite")["20"]["s"])
        source=split([p for v in packet("junction-prediction")["models"]["20"]["channels"] for p in v["parities"]])
    errors=[]
    for m in keys:
        row=result["stages"][m]
        check_spectrum(root/f"ref{m}",root/f"device{m}",row["aperture"])
        y=unpack(row["s"])
        target=split(forecast["cases"][m]["fits"] if shifted else forecast["modes"][m]["bands"])
        models=forecast["cases"][m]["models"] if shifted else forecast["models"][m]
        discrepancies=[]
        for i,d in enumerate(delta(base,wave,source,target)):
            # Rotate the two outputs directly without parity decomposition.
            x=base[:,:2]
            out=x*np.cos(d[:,None])+1j*x[:,::-1]*np.sin(d[:,None])
            close(abs(out)**2,models[i]["power"])
            close(wrap(angle(out)-models[i]["theta"]),0.)
            p=abs(out)**2-abs(y[:,:2])**2
            t=wrap(angle(out)-angle(y))
            summary=[(abs(p)<=.035).sum(),abs(p).max(),(abs(t)<=.12).sum(),abs(t).max()]
            close(summary,result["models"][i][("centred","translated")[m]] if shifted else result["models"][m][i])
            discrepancies.append((p,t))
        errors.append(discrepancies)
    if shifted:
        for i,model in enumerate(result["models"]):
            a,b=errors[0][i],errors[1][i]
            close(b[0]-a[0],model["paired"]["error"])
            close(wrap(b[1]-a[1]),model["paired"]["angle"])
    print(key,"verified transport, parity angle and signed aperture powers")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--translated",action="store_true")
    cli.add_argument("--native",action="store_true")
    args=cli.parse_args()
    audit(args.translated,args.native)
