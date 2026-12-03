"""Control integration accuracy for a single continuous native silicon step and matched straights."""
import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import meep as mp
import numpy as np

import measure_vector_step_meep as native
from recalibrate_vector_step_prisms import rectangular_prism


PROTOCOL = Path("docs/verification/vector-eme-solid-integration-protocol.json")


def representation(candidate, widths):
    left,right=widths
    if candidate=="tight-prism":
        shape = rectangular_prism(left,right) if left==right else native.connected_strip(left,right)
        return dict(geometry=[shape],subpixel_tol=1e-8,subpixel_maxeval=100000)
    if candidate!="binary-function":raise ValueError("Unknown continuous solid.")
    silicon,oxide=mp.Medium(epsilon=native.CORE),mp.Medium(epsilon=native.CLAD)
    def solid(point):
        width=left if point.x<0 else right
        return silicon if abs(point.z)<=.11 and abs(point.y)<=width/2 else oxide
    solid.do_averaging=True
    guard=mp.Block(size=mp.Vector3(mp.inf,.75,.50),material=solid)
    return dict(geometry=[guard],subpixel_tol=1e-5,subpixel_maxeval=10000)


def version(candidate):
    return dict(candidate=candidate,protocol=native.digest(PROTOCOL),source=native.digest(Path(__file__)),
                native_measurement=native.digest(Path(native.__file__)),native_version=mp.__version__)


def static_maps(raw,candidate,mesh,widths):
    from time import perf_counter
    name=native.stage_name(mesh,3.,"epsilon",widths)
    folder=raw/candidate/"static"/name;folder.mkdir(parents=True,exist_ok=True)
    archive,marker=folder/"planes.npz",folder/"receipt.json";cfg=version(candidate)|dict(mesh=mesh,widths=list(widths))
    if marker.exists():
        receipt=json.loads(marker.read_bytes())
        if receipt["inputs"]!=cfg or receipt["sha256"]!=native.digest(archive):raise ValueError("Static capture identity differs.")
    else:
        if archive.exists():raise ValueError("Uncertified material geometry capture exists.")
        started=perf_counter();sim=mp.Simulation(cell_size=mp.Vector3(6.,3.,3.),resolution=mesh,k_point=mp.Vector3(),
            default_material=mp.Medium(epsilon=native.CLAD),eps_averaging=True,boundary_layers=[mp.PML(.625,direction=mp.X)],
            symmetries=[mp.Mirror(mp.Y),mp.Mirror(mp.Z)],**representation(candidate,widths))
        try:
            sim.init_sim();xs=[-1.875,-1.25,-1.,1.,1.25,*list(np.arange(-mesh//4,mesh//4+1)/mesh)]
            planes=[mp.Volume(center=mp.Vector3(x),size=mp.Vector3(0,3.,3.)) for x in xs]
            eps=[sim.get_array(component=mp.Dielectric,vol=plane) for plane in planes]
            _,y,z,weights=sim.get_array_metadata(vol=planes[0])
            np.savez_compressed(archive,epsilon=eps,x=xs,y=y,z=z,weights=weights)
        finally:sim.reset_meep()
        receipt=dict(inputs=cfg,sha256=native.digest(archive),cpu_wall_s=perf_counter()-started)
        marker.write_text(json.dumps(receipt,indent=2)+"\n")
        print(name,candidate,round(receipt["cpu_wall_s"],1),flush=True)
    with np.load(archive,allow_pickle=False) as f:
        return f["epsilon"],f["x"],f["y"],receipt


def compare(raw,candidate,mesh):
    items={(l,r):static_maps(raw,candidate,mesh,(l,r)) for l,r in ((.5,.5),(.46,.46),(.5,.46),(.46,.5))}
    reference_changes=[]
    for w in (.5,.46):
        folder=raw/"material-plane"/f"r{mesh}-{round(1000*w)}-{round(1000*w)}"
        with np.load(folder/"epsilon.npz",allow_pickle=False) as f:
            reference_changes.append(float(np.max(abs(items[w,w][0][:5]-f["epsilon"]))))
    results=[]
    for a,b in ((.5,.46),(.46,.5)):
        maps,x,y,rd=items[a,b];planes=[]
        for i,value in enumerate(x):
            ref=items[(a,a) if value<0 else (b,b)]
            delta=abs(maps[i]-ref[0][i])
            if i>=5:delta=delta[abs(y)<=.14]
            planes.append(dict(x_um=float(value),region="full" if i<5 else "persistent center",
                               max_abs=float(delta.max()),above_tol=int((delta>1e-6).sum())))
        results.append(dict(widths=[a,b],planes=planes,device_sha256=rd["sha256"],
                            reference_sha256=[items[w,w][3]["sha256"] for w in (a,b)],
                            reference_change_from_block=reference_changes))
    rows=dict(candidate=candidate,mesh=mesh,version=version(candidate),directions=results,accepted=all(
        p["above_tol"]==0 for d in results for p in d["planes"]))
    (raw/candidate/f"static-r{mesh}.json").write_text(json.dumps(rows,separators=(",",":"),allow_nan=False)+"\n")
    print(candidate,mesh,"accepted:",rows["accepted"],flush=True)


def acquire(raw,candidate,mesh,span,pol):
    root=raw/candidate
    checks=[json.loads((root/f"static-r{r}.json").read_bytes()) for r in (24,32)]
    if not all(i["accepted"] and i["version"]==version(candidate) for i in checks):
        raise ValueError("Both material identity screens must pass before optical acquisition.")
    target=root/"optical";target.mkdir(exist_ok=True)
    marker=target/"solid-identity.json"
    if marker.exists() and json.loads(marker.read_bytes())!=version(candidate):raise ValueError("Optical geometry identity changed.")
    if not marker.exists():marker.write_text(json.dumps(version(candidate),indent=2)+"\n")
    for widths in ((.5,.5),(.46,.46),(.5,.46),(.46,.5)):
        class RegisteredSolidSimulation(mp.Simulation):
            def __init__(self,*args,**kwargs):
                super().__init__(*args,**(kwargs|representation(candidate,widths)))
        with patch.object(native.mp,"Simulation",RegisteredSolidSimulation):
            native.acquire(target,mesh,span,pol,widths)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("raw",type=Path)
    parser.add_argument("candidate",choices=["tight-prism","binary-function"]);parser.add_argument("action",choices=["static","acquire"])
    parser.add_argument("--mesh",type=int,choices=(24,32),required=True);parser.add_argument("--span",type=float,choices=(3.,4.5),default=3.)
    parser.add_argument("--polarization",nargs="+",choices=["TE","TM"],default=["TE","TM"]);a=parser.parse_args()
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});mp.verbosity(0)
    if a.action=="static":compare(a.raw,a.candidate,a.mesh)
    else:
        for pol in a.polarization:acquire(a.raw,a.candidate,a.mesh,a.span,pol)
