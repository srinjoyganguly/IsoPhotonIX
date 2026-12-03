"""Re-use the registered FDTD experiment with an explicit pair of native silicon blocks."""
import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import meep as mp
import numpy as np

import measure_vector_step_meep as native


PROTOCOL = Path("docs/verification/vector-eme-block-step-protocol.json")


def silicon_blocks(left, right):
    silicon=mp.Medium(epsilon=native.CORE)
    base=mp.Block(size=mp.Vector3(mp.inf,min(left,right),.22),material=silicon)
    if left==right:return [base]
    x=-2. if left>right else 2.
    return [base,mp.Block(center=mp.Vector3(x),size=mp.Vector3(4.,max(left,right),.22),material=silicon)]


def static(raw):
    folder=raw/"block-static";folder.mkdir(parents=True,exist_ok=True);rows=[]
    for mesh in (24,32):
        states={}
        for a,b in ((.5,.5),(.46,.46),(.5,.46),(.46,.5)):
            key=native.stage_name(mesh,3.,"epsilon",(a,b));target=folder/(key+".npz");marker=folder/(key+".json")
            cfg=dict(widths_um=[a,b],mesh=mesh,protocol=native.digest(PROTOCOL),implementation=native.digest(Path(__file__)),
                     native_source=native.digest(Path(native.__file__)),native_version=mp.__version__)
            if marker.exists():
                record=json.loads(marker.read_bytes())
                if record["cfg"]!=cfg or record["sha256"]!=native.digest(target):raise ValueError("Static geometry data identity differs.")
            else:
                if target.exists():raise ValueError("Uncertified static geometry output exists.")
                sim=mp.Simulation(cell_size=mp.Vector3(6.,3.,3.),resolution=mesh,k_point=mp.Vector3(),
                    default_material=mp.Medium(epsilon=native.CLAD),geometry=silicon_blocks(a,b),eps_averaging=True,
                    boundary_layers=[mp.PML(.625,direction=mp.X)],symmetries=[mp.Mirror(mp.Y),mp.Mirror(mp.Z)])
                try:
                    sim.init_sim()
                    xs=[-1.875,-1.25,-1.,1.,1.25,*list(np.arange(-mesh//4,mesh//4+1)/mesh)]
                    planes=[mp.Volume(center=mp.Vector3(x),size=mp.Vector3(0.,3.,3.)) for x in xs]
                    arrays=[sim.get_array(component=mp.Dielectric,vol=p) for p in planes]
                    _,y,z,weights=sim.get_array_metadata(vol=planes[0]);np.savez_compressed(target,epsilon=arrays,x=xs,y=y,z=z,weights=weights)
                    record=dict(cfg=cfg,sha256=native.digest(target));marker.write_text(json.dumps(record,indent=2)+"\n")
                finally:sim.reset_meep()
            with np.load(target,allow_pickle=False) as fields:states[a,b]=(fields["epsilon"],fields["x"],fields["y"],record)
        for a,b in ((.5,.46),(.46,.5)):
            eps,x,y,record=states[a,b];comparison=[]
            for i,value in enumerate(x):
                ref=states[(a,a) if value<0 else (b,b)][0][i]
                delta=abs(eps[i]-ref)
                if i>=5: delta=delta[abs(y)<=.14]
                comparison.append(dict(x_um=float(value),region="full" if i<5 else "persistent center",
                                       max_abs=float(delta.max()),above_tol=int(np.count_nonzero(delta>1e-6))))
            # Compare independent straight-file producers, too.
            separate=[]
            for w in (a,b):
                p=raw/"material-plane"/f"r{mesh}-{round(w*1000)}-{round(w*1000)}"/"epsilon.npz"
                with np.load(p,allow_pickle=False) as other:separate.append(float(np.max(abs(states[w,w][0][:5]-other["epsilon"]))))
            rows.append(dict(mesh=mesh,widths=[a,b],comparisons=comparison,separate_reference_maxima=separate,archive_sha256=record["sha256"]))
    return rows


def acquire(raw,mesh,span,pol,widths):
    records=json.loads((raw/"block-static.json").read_bytes());rows=[r for r in records if r["mesh"]==mesh and r["widths"]==list(widths)]
    if len(rows)!=1 or max(c["max_abs"] for c in rows[0]["comparisons"])>1e-6 or max(rows[0]["separate_reference_maxima"])>1e-6:
        raise ValueError("Full terminal or continuous-center material map has failed registration.")
    folder=raw/"block-optical";folder.mkdir(exist_ok=True)
    version=dict(implementation=native.digest(Path(__file__)),protocol=native.digest(PROTOCOL),native_source=native.digest(Path(native.__file__)))
    marker=folder/"control-identity.json"
    if marker.exists() and json.loads(marker.read_bytes())!=version:raise ValueError("Block-union implementation changed.")
    if not marker.exists():marker.write_text(json.dumps(version,indent=2)+"\n")
    w=widths[0];key=native.stage_name(mesh,span,pol,(w,w));dest=folder/key;dest.mkdir(exist_ok=True)
    for filename in ("fields.npz","receipt.json"):
        src=raw/key/filename;path=dest/filename
        if not path.exists():os.link(src,path)
        elif not os.path.samefile(path,src):raise ValueError("Expected an identical immutable native reference.")
    # The historical acquisition is immutable. Keep its source, timing, monitors and MPB projection
    # intact. Substitute only the native geometry list at Simulation construction.
    class RegisteredBlockSimulation(mp.Simulation):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**(kwargs | dict(geometry=silicon_blocks(*widths))))
    with patch.object(native.mp,"Simulation",RegisteredBlockSimulation):
        native.acquire(folder,mesh,span,pol,widths)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);sub=p.add_subparsers(dest="action",required=True)
    sub.add_parser("static");q=sub.add_parser("acquire");q.add_argument("--mesh",type=int,choices=(24,32),required=True)
    q.add_argument("--span",type=float,choices=(3.,4.5),required=True);q.add_argument("--polarization",nargs="+",choices=("TE","TM"),default=["TE","TM"])
    a=p.parse_args();os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});mp.verbosity(0)
    if a.action=="static":(a.raw/"block-static.json").write_text(json.dumps(static(a.raw),separators=(",",":"),allow_nan=False)+"\n")
    else:
        for pol in a.polarization:
            for widths in ((.5,.46),(.46,.5)):acquire(a.raw,a.mesh,a.span,pol,widths)
