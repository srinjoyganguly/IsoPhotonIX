"""Compare complete native dielectric planes on both sides of the independently measured 3D step."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import meep as mp
import numpy as np

from measure_vector_step_meep import CLAD, connected_strip, digest


PROTOCOL = Path("docs/verification/vector-eme-meep-cross-section-protocol.json")


def measure(directory, mesh, widths):
    folder = directory / (f"r{mesh}-"+ "-".join(str(round(w*1000)) for w in widths))
    folder.mkdir(parents=True, exist_ok=True)
    archive, marker = folder / "epsilon.npz", folder / "receipt.json"
    config = dict(resolution=mesh,widths=list(widths),source=digest(Path(__file__)),protocol=digest(PROTOCOL),
                  geometry=digest(Path("scripts/measure_vector_step_meep.py")),native=mp.__version__)
    if marker.exists():
        rec=json.loads(marker.read_bytes())
        if rec["config"]!=config or rec["sha256"]!=digest(archive): raise ValueError("Material capture changed.")
    else:
        if archive.exists():raise ValueError("An uncertified native array already exists.")
        sim=mp.Simulation(cell_size=mp.Vector3(6.,3.,3.),resolution=mesh,k_point=mp.Vector3(),
            default_material=mp.Medium(epsilon=CLAD),geometry=[connected_strip(*widths)],eps_averaging=True,
            boundary_layers=[mp.PML(.625,direction=mp.X)],symmetries=[mp.Mirror(mp.Y),mp.Mirror(mp.Z)])
        start=perf_counter()
        try:
            sim.init_sim()
            x=[-1.875,-1.25,-1.,1.,1.25]
            planes=[mp.Volume(center=mp.Vector3(value),size=mp.Vector3(0,3.,3.)) for value in x]
            maps=[sim.get_array(component=mp.Dielectric,vol=plane) for plane in planes]
            _,y,z,area=sim.get_array_metadata(vol=planes[0])
            np.savez_compressed(archive,epsilon=maps,x=x,y=y,z=z,weights=area)
            rec=dict(config=config,sha256=digest(archive),cpu_wall_s=perf_counter()-start)
            marker.write_text(json.dumps(rec,indent=2)+"\n")
        finally:sim.reset_meep()
    with np.load(archive,allow_pickle=False) as f: return f["epsilon"],f["x"],f["weights"],rec


def check(raw):
    rows=[]
    for mesh in (24,32):
        refs={w:measure(raw,mesh,(w,w)) for w in (.46,.5)}
        for a,b in ((.5,.46),(.46,.5)):
            data,x,weights,dev=measure(raw,mesh,(a,b));comparison=[]
            for i,value in enumerate(x):
                ref=refs[a if value<0 else b]
                d=abs(data[i]-ref[0][i])
                comparison.append(dict(x_um=float(value),max_delta=float(d.max()),mean_delta=float(np.average(d,weights=weights)),
                                       above_tolerance_count=int(np.count_nonzero(d>1e-6)),samples=int(d.size)))
            rows.append(dict(mesh=mesh,widths_um=[a,b],sha256=dev["sha256"],reference_sha256=[refs[w][3]["sha256"] for w in (a,b)],
                        cpu_wall_s=dev["cpu_wall_s"],reference_wall_s=[refs[w][3]["cpu_wall_s"] for w in (a,b)],comparisons=comparison))
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});mp.verbosity(0)
    a.output.write_text(json.dumps(check(a.raw),separators=(",",":"),allow_nan=False)+"\n")
