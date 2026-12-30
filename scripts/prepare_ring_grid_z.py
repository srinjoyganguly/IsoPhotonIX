"""Rebuild the two paired z=0 operators from the frozen r28 solver and paired source receipts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from scripts.replay_registered_ring import bind_tree, put
from scripts.ring_grid_z import EV, PLAN, ROLES, ROOT, checked_parent, digest, key, read


FORECAST = EV/"ring-grid-z-forecast.json"
PREDICTION = "b1b56f4e36081d0f1c04a2afbe4d5b9d3033c3daee0e17f6b4898a36f8dcf2f5"
GEOMETRY = "scripts/ring_r28_geometry.py"
STAGE = "scripts/calibrate_loaded_ring3d.py"
DEVICE = "scripts/ring_vertical_device.py"


def check_forecast():
    if digest(FORECAST)!=PREDICTION:
        raise ValueError("Changed signed forecast")
    pred = json.loads(FORECAST.read_bytes())
    if digest(PLAN)!=pred["plan"] or any(digest(ROOT/"scripts"/(s+".py"))!=h for s,h in pred["code"].items()):
        raise ValueError("Forecast inputs differ")
    if not all(row["crop_pass"] for row in pred["meshes"].values()):
        raise ValueError("Unresolved transverse crop")


def sources(data,mesh):
    check_forecast()
    if mesh not in (24,28):
        raise ValueError("Only registered meshes")
    parent = checked_parent(data,mesh)
    root = checked_parent(data,28)/"frozen"
    old = root/"vertical-manifest.json"
    files = {s:(root/s).read_bytes() for s in json.loads(old.read_bytes())["files"]}
    def change(name,a,b,count=1):
        text = files[name].decode()
        if text.count(a)!=count:
            raise ValueError("Unexpected worker source: "+a)
        files[name] = text.replace(a,b).encode()
    for name in (DEVICE,GEOMETRY):
        change(name,"docs/verification/ring-r28-independent-protocol.json",str(PLAN.relative_to(ROOT)))
    change(STAGE,"vertical_center_shift_cells=.5","vertical_center_shift_cells=0.")
    change(DEVICE,"c=cfg(role,.5)","c=cfg(role,0.)")
    change(DEVICE,'cert["cases"][role]["0.5"]','cert["cases"][role]["0.0"]',4)
    change(GEOMETRY,'["0.5"]','["0.0"]')
    change(GEOMETRY,'{"0.5":row}','{"0.0":row}')
    # Keep the position, shape, duration and observation planes specific to this parent.
    if mesh==24:
        for a,b,n in [('geometry("lumerical",24,','geometry("lumerical",20,',1),
                      ('geometry("lumerical",28,','geometry("lumerical",24,',1),
                      ('mesh=28','mesh=24',1),('r28-','r24-',1),('332,306,96','284,262,84',1),
                      ('108*h','93*h',4),('7344','6296',1),('156753','134360',1)]:
            change(GEOMETRY,a,b,n)
        for a,b,n in [('key(28,','key(24,',3),('/2)/28','/2)/24',1),('7344','6296',1),('156753','134360',1)]:
            change(DEVICE,a,b,n)
    cases = {role:read(parent,key(mesh,role))[0]["config"]["geometry"] for role in ROLES}
    for item in cases.values():
        item["vertical_center_shift_cells"]=0.
    change(GEOMETRY,'        h=1/g["resolution"]','''        expected=json.loads((ROOT/"parent-grid.json").read_bytes())[role]
        if json.loads(json.dumps(g))!=expected:
            raise ValueError("An unregistered geometry change accompanied the z translation")
        h=1/g["resolution"]''')
    files["parent-grid.json"]=json.dumps(cases,sort_keys=True).encode()
    change(GEOMETRY,'        if role=="plus-half":','''        from scripts.metric_native_checkpoint import write_arrays
        write_arrays(data/(role+"-port.npz"),dict(eps=1/inv[[0,4,8],origin]),True)
        if role=="plus-half":''')
    change(DEVICE,'    fields,info=stage(gpu,g,c["duration_um_c"],"reference" in role,frozen)',
           '''    resume=None
    if role=="plus-half":
        resume=(data/"restart",dict(certificate=digest(data/"certificate.json"),versions=versions,
                                    lower=digest(p),source=cert["frozen_sources_sha256"]))
    fields,info=stage(gpu,g,c["duration_um_c"],"reference" in role,frozen,resume)''')
    change(STAGE,'def stage(runtime, g, duration, reference, frozen_source=None):',
           'def stage(runtime, g, duration, reference, frozen_source=None, restart=None):')
    change(STAGE,"    for first in range(0,size,chunk):",'''    start_at=0
    if restart:
        from scripts.ring_grid_state import RingState
        resume=RingState(restart[0],target,restart[1],stride,chunk,size,timer)
        state=resume.begin(state)
        traces,probes,snapshots,snapshot_times=resume.prefix
        start_at=resume.start
    for first in range(start_at,size,chunk):''')
    change(STAGE,"        traces.append(signal_np);probes.append(probe_np)",'''        if restart:
            resume.confirm(state,signal,probe)
        traces.append(signal_np);probes.append(probe_np)''')
    change(STAGE,"        if first%max(chunk,",'''        if restart:
            state=resume.close_window(state,(traces,probes,snapshots,snapshot_times),compiled[chunk],links)
        if first%max(chunk,''')
    change(STAGE,"    info['performance']=timer.report",'''    if restart:
        info["restart"]=resume.report()
    info['performance']=timer.report''')
    change("scripts/reciprocal_ring_wall.py","'scripts/ring_r28_geometry.py')",
           "'scripts/ring_r28_geometry.py','scripts/ring_grid_state.py','scripts/metric_native_checkpoint.py')")
    for path in (PLAN, FORECAST, ROOT/"scripts/ring_grid_state.py", ROOT/"scripts/metric_native_checkpoint.py"):
        files[str(path.relative_to(ROOT))]=path.read_bytes()
    for name,body in files.items():
        if name.endswith(".py"):
            compile(body,name,"exec")
    spec = dict(files={k:hashlib.sha256(v).hexdigest() for k,v in files.items()},
                parent_manifest_sha256=digest(old),protocol_sha256=digest(PLAN),
                mesh=mesh,preparation_sha256=digest(Path(__file__)))
    files["vertical-manifest.json"]=(json.dumps(spec,sort_keys=True)+"\n").encode()
    return files


def verify_ports(data,mesh):
    import numpy as np
    from scripts.audit_ring_filed_mode import area_operator
    home = data/"ring-grid-z"/str(mesh)
    parent = data/f"ring-matched-r{mesh}"
    cert = json.loads((home/"certificate.json").read_bytes())
    bind_tree(home,cert)
    if cert["mesh"]!=mesh or cert["protocol_sha256"]!=digest(PLAN):
        raise ValueError("Different CPU certificate")
    report = {}
    for role in ROLES:
        meta = cert["cases"][role]["0.0"]
        ref = read(parent,key(mesh,role))[0]["native"]
        if (meta["material_sha256"]==ref["material_sha256"] or meta["time_steps"]!=ref["time_steps"]
                or abs(meta["native_dt_um_over_c"]-ref["time_step_um_c"])>1e-9):
            raise ValueError("Unchanged material or different physical clock")
        with np.load(home/(role+"-port.npz"),allow_pickle=False) as saved:
            eps=saved["eps"]
        if hashlib.sha256(eps.tobytes()).hexdigest()!=meta["port_eps_sha256"]:
            raise ValueError("Independent cross section has a different digest")
        _,ny,nz=eps.shape
        y=(np.arange(ny+1)-ny/2)/mesh+7.2
        z=(np.arange(nz+1)-nz/2)/mesh+.09
        cuts={}
        for radius in (1.45,1.65):
            a,b=[np.argmin(abs(y-3.6-v)) for v in (-radius,radius)]
            c,d=[np.argmin(abs(z-.09-v)) for v in (-radius,radius)]
            op=area_operator((y[a:b],z[c:d],y[a:b+1]-.5/mesh,z[c:d+1]-.5/mesh),3.48,1.44)
            error=float(np.max(abs(np.array(op)-eps[[1,2,0],a:b,c:d])))
            if not error<=2e-5:
                raise ValueError("Translated cross-section disagrees")
            cuts[str(radius)]=error
        report[role]=cuts
    return report


def prepare(data,mesh):
    home=data/"ring-grid-z"/str(mesh)
    frozen=home/"frozen"
    for name,body in sources(data,mesh).items():
        dest=frozen/name
        if dest.resolve()!=dest.absolute() or not dest.resolve().is_relative_to(frozen.resolve()):
            raise ValueError("Unexpected numerical source path")
        put(dest,body)
    env=dict(os.environ,PYTHONPATH=str(frozen),CUDA_VISIBLE_DEVICES="",JAX_PLATFORMS="cpu")
    subprocess.run([sys.executable,"-B","-m","scripts.ring_r28_geometry",str(home)],cwd=frozen,env=env,check=True)
    print(verify_ports(data,mesh))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("mesh",type=int,choices=(24,28))
    p.add_argument("--gpu",action="store_true")
    a=p.parse_args()
    data=a.data.resolve()
    if not a.gpu:
        prepare(data,a.mesh)
    else:
        home=data/"ring-grid-z"/str(a.mesh)
        for name,body in sources(data,a.mesh).items():
            if (home/"frozen"/name).read_bytes()!=body:
                raise ValueError("Frozen solver changed")
        verify_ports(data,a.mesh)
        from scripts.run_vertical_ring_campaign import run
        run(home)
