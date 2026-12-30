"""Measure a longitudinal field trace without moving either full port."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from scripts import bend30_shift as z

c = z.c
PLAN = z.PLAN.with_name("circuit-bend30-distance-protocol.json")
HOME = c.ROOT/"distance"


def parent(q):
    plan = c.read(PLAN)
    path = z.PLAN.with_name("circuit-bend30-z.json.gz")
    for module,pin in plan["software"].items():
        if c.sha(Path("scripts")/(module+".py"))!=pin:
            raise ValueError("Changed numerical source")
    if c.sha(path)!=plan["parent"]:
        raise ValueError("Changed spectrum")
    row = json.loads(gzip.decompress(path.read_bytes()))["stages"][q]
    f = z.ROOT/f"ref{q}"
    m = c.read(f/"stage.json")
    if c.sha(f/"stage.json")!=row["reference"][0] or c.sha(f/"fields.npz")!=m["raw"]:
        raise ValueError("Different straight control")
    return row,m,f


def add(api,s,y,mon):
    for j in range(153):
        region = api.FluxRegion(center=api.Vector3(9.5-j/8,y),
            size=api.Vector3(0,1/96,1/96),direction=api.X)
        mon[10+j] = s.add_flux(1/1.55,.04,3,region,decimation_factor=1)


def key(q):
    row,m,_ = parent(q)
    return dict(m["key"],reference=row["reference"][0],protocol=c.sha(PLAN),
                sampler=c.sha(Path(__file__)))


def acquire(q):
    mp = c.solver()
    mp.verbosity(0)
    model = z.model(q)
    if z.key(mp,q)!=parent(q)[1]["key"]:
        raise ValueError("Changed solver")
    api = z.Translation(mp,q)
    s,mon = c.native.build_simulation(api,model,3,24,True)
    z.check(mp,s,q,True)
    p = api.FluxRegion(center=mp.Vector3(-9.5,1.25),size=mp.Vector3(0,*model["aperture"]),direction=mp.X)
    mon[1] = s.add_flux(1/1.55,.04,3,p,decimation_factor=1)
    add(api,s,1.25,mon)
    folder = HOME/str(q)
    folder.mkdir(parents=True,exist_ok=True)
    for v in mon.values():
        np.testing.assert_allclose(mp.get_flux_freqs(v),model["frequency_per_um"],atol=2e-15,rtol=0)
    c.save(s,mon,folder,key(q))
    for v in mon.values():
        a = s.get_flux_data(v)
        np.testing.assert_allclose((a.E*a.H.conj()).real.reshape(-1,3).sum(0),
                                   mp.get_fluxes(v),atol=1e-11,rtol=0)
    print("Native signed powers checked",len(mon),flush=True)
    s.reset_meep()


if __name__=="__main__":
    acquire(int(sys.argv[1]))
