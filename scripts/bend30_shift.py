"""Matched z padded reference fields, source and eigenmode gauges."""
from pathlib import Path
import sys

import numpy as np

from scripts import bend30_clock as c

PLAN=c.PLAN.with_name("circuit-bend30-z-protocol.json")
ROOT=c.ROOT/"z"
M=24


def offset(q):
    if q not in (0,1):
        raise ValueError(q)
    return q/(2*M)


def model(q):
    for file,h in c.read(PLAN)["sha256"].items():
        if c.sha(Path(file))!=h:
            raise ValueError(file)
    base=c.model()
    if base["cell"]!=[23.5,7.,4.] or base["aperture"]!=[2.,2.5] or base["pml_um"]!=.75:
        raise ValueError("Cell")
    base["cell"][-1]+=2/M
    gap=base["cell"][-1]/2-base["pml_um"]-offset(q)-base["aperture"][-1]/2
    if gap<=0:
        raise ValueError("Aperture crosses PML")
    return base


def key(mp,q):
    return dict(c.key(mp,M),q=q,dz=offset(q),padding=1/M,mirror=False,
                study=c.sha(PLAN),worker=c.sha(Path(__file__)))


class Translation:
    """Shift only objects expressed relative to the silicon, keeping the grid fixed."""

    def __init__(self,mp,q,mask=None):
        self.mp=mp
        self.delta=mp.Vector3(0,0,offset(q))
        self.mask=mask

    def __getattr__(self,k):
        return getattr(self.mp,k)

    def Prism(self,vertices,**kw):
        return self.mp.Prism(vertices=[v+self.delta for v in vertices],**kw)

    def EigenModeSource(self,*args,center,**kw):
        return self.mp.EigenModeSource(*args,center=center+self.delta,**kw)

    def FluxRegion(self,center,**kw):
        return self.mp.FluxRegion(center=center+self.delta,**kw)

    def Volume(self,center,**kw):
        return self.mp.Volume(center=center+self.delta,**kw)

    def Simulation(self,**kw):
        kw["symmetries"]=[]
        if self.mask:
            kw["geometry"]=[]
        sim=self.mp.Simulation(**kw)
        if self.mask:
            sim.load(str(self.mask),load_fields=False)
        return sim


def project(mp,s,monitor,i,q,sign):
    api=Translation(mp,q)
    class Detector:
        get_eigenmode_coefficients=s.get_eigenmode_coefficients

        def get_eigenmode(self,*args,**kw):
            mode=s.get_eigenmode(*args,**kw)
            class Shifted:
                def amplitude(self,p,comp):
                    return mode.amplitude(p+api.delta,comp)
            return Shifted()
    cfg=model(q)
    return c.native.project(api,Detector(),monitor,cfg["ports"][i],cfg,sign,M)[0]


def check(mp,s,q,reference):
    g=s.fields.gv
    if [g.nx(),g.ny(),g.nz()]!=[564,168,98] or g.iloc(1,0).in_direction(2)!=-98:
        raise ValueError("Unexpected full-z registration")
    # Analytic flat top and bottom dual-cell integrals at a lead centre.
    for j,d in ((0,0),(1,1),(4,2)):
        for v in range(-10+(d==2),11,2):
            x=-9.5+(d==0)/(2*M)
            y=1.25+(d==1)/(2*M)
            f=np.clip(3.5-abs(v-q)/2,0.,1.)
            expected=(1-f)/1.45**2+f/3.48**2 if d==2 else 1/((1-f)*1.45**2+f*3.48**2)
            value=s.fields.get_chi1inv(j,d,mp.vec(x,y,v/(2*M)))
            if abs(value-expected)>1e-9:
                raise ValueError((j,v,value,expected,reference))


def reference(mp,q,preflight=False):
    cfg=model(q)
    api=Translation(mp,q)
    s,mon=c.native.build_simulation(api,cfg,3,M,True)
    check(mp,s,q,True)
    mon[1]=s.add_flux(1/1.55,.04,3,api.FluxRegion(center=mp.Vector3(-9.5,1.25),
        size=mp.Vector3(0,*cfg["aperture"]),direction=mp.X),decimation_factor=1)
    if not preflight:
        folder=ROOT/f"ref{q}"
        folder.mkdir(parents=True,exist_ok=True)
        c.save(s,mon,folder,key(mp,q))
    s.reset_meep()


if __name__=="__main__":
    mp=c.solver()
    mp.verbosity(0)
    reference(mp,int(sys.argv[1]),sys.argv[2:]==["check"])
