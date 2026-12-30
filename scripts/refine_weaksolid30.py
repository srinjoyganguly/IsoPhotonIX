"""Conditional native prism refinement without changing the two frozen workers."""
import gzip
import json
import sys
from unittest.mock import patch

import numpy as np

from scripts import review_weaksolid30 as v
from scripts.review_weaksolid30 import m,s

PLAN=m.DOC/"vector-eme-weakfine30-plan.json"
PARENT=m.DOC/"vector-eme-weaksolid30.json.gz"


def setup():
    rule=m.read(PLAN)
    parent=json.loads(gzip.decompress(PARENT.read_bytes()))
    if (rule["summary"]!=m.sha(v.__file__) or rule["control"]!=m.sha(v.RULE)
        or parent["review"]!=rule["summary"] or parent["control"]!=rule["control"]
        or parent["selected"]!="prism" or parent["passed"] is not False):
        raise ValueError("Ineligible refinement")
    v.use("prism")
    s.admit()
    old=dict(s.key(),fine=m.sha(__file__),registered=m.sha(PLAN),baseline=m.sha(PARENT))
    s.ROOT=m.ROOT/"fine"
    s.MASK=s.ROOT/"masks.json"
    s.R=(48,)
    s.key=lambda:old
    s.drive=drive
    return parent


def acquire(target,probe,a,c,k,resume):
    import meep as mp
    import measure_third_meep_step as native
    from measure_vector_step_meep import FREQ
    signals,flux,waves,net=[],[],[],[]
    field=[mp.Ey,mp.Ez,mp.Hy,mp.Hz]
    restart=target.with_name(target.name+"-state")
    if (target/"receipt.json").exists():
        raise FileExistsError(target)
    restart.mkdir(exist_ok=resume)

    class Run(mp.Simulation):
        def init_sim(self,*args,**kw):
            if not signals:
                for x in (-1.25,1.25):
                    p=dict(center=mp.Vector3(x),size=mp.Vector3(0,5,5))
                    signals.append(self.add_dft_fields(field,[FREQ],decimation_factor=1,**p))
                    region=mp.FluxRegion(direction=mp.X,**p)
                    flux.append(self.add_flux(FREQ,0,1,region,decimation_factor=1))
                flux.extend(s.b.faces(self))
            return super().init_sim(*args,**kw)

        def run(self,**kw):
            if "until_after_sources" in kw:
                if resume:
                    m.restore(mp,self,restart,k)
                start=self.timestep()
                def tick(sim):
                    if sim.timestep()>start and sim.timestep()%1024==0:
                        m.checkpoint(sim,restart,k)
                super().run(tick,**kw)
            else:
                super().run(**kw)
            monitors=[o for z in flux for o in (z.E,z.H)]+[x.chunks for x in signals]
            if self.timestep()!=(6415,9295)[len(net)] or any(o.get_decimation_factor()!=1 for o in monitors):
                raise ValueError("Clocks")
            waves.append([[self.get_dft_array(obj,c,0).squeeze() for c in field] for obj in signals])
            net.append([mp.get_fluxes(obj)[0] for obj in flux])
            print(target,self.timestep(),net[-1])

    with patch.object(mp,"Simulation",Run),patch.object(native,"representation",s.geometry):
        native.acquire(target.parent,probe,(a,c),mesh=48,refined=True)
    with (target/"box.dat").open("xb") as f:
        np.savez(f,waves=waves,flux=net)


def drive(r,a,c,mode="new"):
    import measure_third_meep_step as native
    root=s.stage(r)
    target=root/s.tag(a,c)
    stamp=target/"solid.json"
    if r!=48 or mode not in ("new","resume","verify"):
        raise ValueError("Run")
    k=dict(key=s.key(),r=r,ports=[a,c],admission=m.sha(root/"admit.json"))
    if a!=c:
        k["straight"]=[s.purity(r,w) for w in s.W]
    if mode!="verify":
        acquire(target,root/"probes",a,c,k,mode=="resume")
    record=dict(key=k,receipt=m.sha(target/"receipt.json"),fields=m.sha(target/"box.dat"))
    if mode!="verify":
        m.save(stamp,record)
    if m.read(stamp)!=record or native.verified(target)["actual_steps"]!=9295:
        raise ValueError("Changed acquisition")
    with np.load(target/"epsilon.npz") as f,np.load(root/(target.name+".npz")) as v:
        for name in ("x","y","z","epsilon"):
            np.testing.assert_allclose(f[name],v[name],atol=1e-6,rtol=0)
    if a==c:
        s.purity(r,a)
    with np.load(target/"box.dat") as f,np.load(target/"aperture-5.npz") as g:
        p=s.d.power(f["waves"],g["weights"])
        x=f["flux"]
    x=x/x[:,:1]
    x[:,0]=-1
    e=max(abs(x[:,1]-p[:,1]/p[:,0]))
    diff=np.max(abs(x[:,2::2]-x[:,3::2]))
    closure=x.sum(axis=1)
    ok=e<=.0002 and diff<=1e-8 and max(abs(closure))<=.0002
    return dict(id=m.sha(stamp),sum=closure.tolist(),mirror=diff,field=e,passed=bool(ok))


if __name__=="__main__":
    if sys.argv[1:]==["review"]:
        prior=v.study()
        old=v.controls(40)
        if setup()!=prior:
            raise ValueError("Changed study")
        s.admit()
        data=dict(plan=m.sha(PLAN),worker=m.sha(__file__),baseline=m.sha(PARENT),mask=m.sha(s.MASK))
        v.archive(v.compare(data,[old,v.controls(48)]),m.DOC/"vector-eme-weakfine30.json.gz")
    else:
        setup()
        s.main(sys.argv[1:])
