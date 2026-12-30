"""Paired automatic and every-step native Meep monitors at identical planes."""
import gzip
import json
import os
import sys
from unittest.mock import patch

import numpy as np

from scripts import measure_weakmesh30 as z
from scripts.measure_weakmesh30 import m

PLAN=m.DOC/"vector-eme-weakdft30-plan.json"
PORT="THIRD-500-500"


def bind(r):
    p=m.read(PLAN)
    original=(m.BASE if r==32 else z.ROOT)/PORT
    ref=m.sha(original/"receipt.json")
    if p["driver"]!=m.sha(z.__file__) or p["reference"][[32,40].index(r)]!=ref:
        raise ValueError("Changed straight")
    return original,m.ROOT/f"dft-{r}",dict(parent=z.identity(),worker=m.sha(__file__),
                                         plan=m.sha(PLAN),r=r,ref=ref)


def drive(r,resume):
    import meep as mp
    import measure_third_meep_step as s
    ref,d,key=bind(r)
    if (len(os.sched_getaffinity(0))!=1 or os.environ.get("CUDA_VISIBLE_DEVICES")!=""
        or m.sha(mp._meep.__file__)!=key["parent"]["parent"]["native"] or mp.is_single_precision()
        or mp.count_processors()!=1 or mp.__version__!="1.35.0"):
        raise ValueError("Require pinned Meep")
    mp.verbosity(0)
    d.mkdir(exist_ok=resume)
    old=s.verified(ref)
    if (d/PORT/"receipt.json").exists():
        raise FileExistsError(d)
    fields,flux,history=[],[],[]
    class Run(mp.Simulation):
        def add_dft_fields(self,*a,**kw):
            x=super().add_dft_fields(*a,**kw)
            if kw["size"].y==5 and abs(kw["center"].x)==1.25:
                fields.append((x,super().add_dft_fields(*a,**kw,decimation_factor=1)))
            return x

        def add_flux(self,*a,**kw):
            x=super().add_flux(*a,**kw)
            if a[-1].size.y==5:
                flux.append((x,super().add_flux(*a,**kw,decimation_factor=1)))
            return x

        def run(self,**kw):
            if "until_after_sources" in kw:
                if resume:
                    m.restore(mp,self,d,key)
                start=self.timestep()
                def tick(sim):
                    if sim.timestep()>start and sim.timestep()%1024==0:
                        m.checkpoint(sim,d,key)
                super().run(tick,**kw)
            else:
                super().run(**kw)
            strides=[[getattr(o,k).get_decimation_factor() for o in pair]
                     for k,items in (("chunks",fields),("E",flux),("H",flux)) for pair in items]
            e=[[self.get_dft_array(v,c,0).squeeze() for c in (mp.Ey,mp.Ez,mp.Hy,mp.Hz)] for _,v in fields]
            history.append((strides,e,[mp.get_fluxes(v)[0] for _,v in flux]))
            print(self.timestep(),strides,history[-1][-1],flush=True)

    with patch.object(mp,"Simulation",Run):
        s.acquire(d,m.OLD/"source-factorial" if r==32 else z.SRC,(500,500),mesh=r,refined=True)
    raw=s.verified(d/PORT)
    if any(old[k]!=raw[k] for k in ("actual_steps","configuration","physical_meep_time_um_c")):
        raise ValueError("Changed acquisition")
    with (d/"each.npz").open("xb") as f:
        np.savez(f,**dict(zip(("strides","fields","net"),zip(*history))))
    m.save(d/"record.json",dict(key=key,each=m.sha(d/"each.npz"),receipt=m.sha(d/PORT/"receipt.json")))


def power(e,w):
    a,b,c,d=np.moveaxis(e,2,0)
    return np.sum(w*(a*d.conj()-b*c.conj()),axis=(-1,-2)).real


def read(r):
    from measure_third_meep_step import verified
    ref,d,key=bind(r)
    if m.read(d/"record.json")!=dict(key=key,each=m.sha(d/"each.npz"),receipt=m.sha(d/PORT/"receipt.json")):
        raise ValueError("Changed run")
    def native(p):
        verified(p)
        with np.load(p/"aperture-5.npz") as f:
            np.testing.assert_array_equal(f["x_um"][[0,-1]],[-1.25,1.25])
            return f["fields"][:,[0,-1]],f["native_net_flux"],f["weights"]
    def ratio(t):
        return t[:,1]/t[:,0]
    _,original,_=native(ref)
    e,f,w=native(d/PORT)
    with np.load(d/"each.npz") as u:
        a,b,t=u["fields"],u["net"],u["strides"]
    if t.shape!=(2,6,2) or a.shape!=e.shape:
        raise ValueError("Incomplete pair")
    err=max(abs(ratio(original)-ratio(f)))
    x,y=ratio(f),ratio(b)
    z1,z2=ratio(power(e,w)),ratio(power(a,w))
    ok=err<=1e-8 and max(abs(np.r_[z1-x,z2-y]))<=.0002 and t[:,:,0].min()>1 and np.all(t[:,:,1]==1)
    delta=[np.linalg.norm(i-j)/np.linalg.norm(j) for i,j in zip(e,a)]
    return dict(record=m.sha(d/"record.json"),auto=x.tolist(),each=y.tolist(),power=[z1.tolist(),z2.tolist()],
        stride=np.unique(t,axis=1).tolist(),relative=delta,replay=err,ok=bool(ok))


def review():
    a,b=map(read,(32,40))
    new=b["each"][-1]
    ok=abs(b["auto"][-1]-new)>=.005 and abs(new-1)<=.005 and abs(a["each"][-1]-new)<=.005
    data=dict(plan=m.sha(PLAN),script=m.sha(__file__),r32=a,r40=b,support=bool(a["ok"] and b["ok"] and ok))
    blob=json.dumps(data,allow_nan=False,separators=(",",":")).encode()
    p=m.DOC/"vector-eme-weakdft30.json.gz"
    if p.exists():
        if gzip.decompress(p.read_bytes())!=blob:
            raise ValueError("Replay changed")
    else:
        with p.open("xb") as f:
            f.write(gzip.compress(blob,mtime=0))
    print(blob.decode())


if __name__=="__main__":
    if sys.argv[1]=="review":
        review()
    else:
        drive(int(sys.argv[1]),sys.argv[2:]==["--resume"])
