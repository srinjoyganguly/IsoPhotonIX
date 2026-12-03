"""Native straight, bend and closed-ring controls with one smooth eastern phase section."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from scripts.calibrate_loaded_ring3d import disk_fractions, fingerprint
from scripts.calibrate_layout_ports3d import gpu_lock_path
from scripts.curved_ring_coupler import acquire_config, tempfile_file
from scripts.isolated_ring_bend_material import _strip
from scripts.loaded_ring_direction import SurfaceDFT, configuration as original_config, material as original_material
from scripts.loaded_ring_x_registration import digest
from scripts.reciprocal_ring_wall import reciprocal_links
from scripts.ring_upper_response import configuration as upper_config, material as upper_material
from scripts.ring_wall_tensor import in_plane_inverse

PROTOCOL = Path("docs/verification/ring-smooth-control-protocol.json")
GENTLE = Path("docs/verification/ring-gentle-control-protocol.json")
GENTLE_RUNS = ("straight-gentle","bend-gentle","dual-gentle","bare-gentle")
RUNS = ("straight-ref", "straight-phase", "bend-ref", "bend-phase", "dual-phase", "bare-phase")
ROOT = Path(__file__).resolve().parents[1]
EXTRA = ("scripts/ring_smooth_control.py", "scripts/ring_upper_response.py", "scripts/loaded_ring_direction.py",
         "scripts/loaded_ring_x_registration.py", str(PROTOCOL))
PROFILE = json.loads((ROOT / PROTOCOL).read_bytes())["profile"]


def configuration(case):
    if case not in RUNS+GENTLE_RUNS:
        raise ValueError("Unknown registered phase-section stage.")
    family = case.split("-")[0]
    if family in ("dual", "bare"):
        cfg = upper_config("dual-notch-left" if family == "dual" else "bare-notch-left")
        cfg.pop("upper_response_case")
        cfg["geometry"]["remote_lower_notch"] = False
    else:
        cfg = original_config("straight-plus" if family == "straight" else "east-plus")
    cfg["study"] = "smooth-lower-index-control"
    cfg["geometry"]["smooth_case"] = case
    protocol = GENTLE if case.endswith("gentle") else PROTOCOL
    if protocol==GENTLE:
        settings=json.loads((ROOT/GENTLE).read_bytes())
        if settings["parent_sha256"]!=digest(ROOT/PROTOCOL):
            raise ValueError("The weaker section must use the original registered geometry and acceptance limits.")
        cfg["geometry"]["phase_delta_n"]=settings["delta_index"]
    cfg["smooth_protocol_sha256"] = digest(ROOT / protocol)
    cfg["enclosure"] = faces(cfg["geometry"]) if family in ("straight", "bend") else []
    return cfg


def profile_coordinate(x, y, radius, straight):
    if straight:
        return np.broadcast_to(y, (x.size, y.size))
    return radius * (np.arctan2(y, x) - np.pi * PROFILE["arc_center_rad_over_pi"])


def material(g, role):
    baseline = upper_material(g, role) if g["case"] == "ring" else original_material(g, role)
    if g["smooth_case"].endswith("ref"):
        return baseline
    dx = 1/g["resolution"]
    radius, width, height = (g[k] for k in ("radius_um", "width_um", "height_um"))
    sub, top = g["substrate_index"]**2, g["top_index"]**2
    straight = g["case"].startswith("straight")
    half_length = PROFILE["length_um"]/2
    for c, rows in ((0, (0, 1)), (1, (3, 4)), (2, (8,))):
        axes = [start + (np.arange(n) + .5*(i == c))*dx
                for i, (start, n) in enumerate(zip(g["origin_um"], g["shape"]))]
        xs, ys, zs = axes
        x, y = xs[:, None], ys[None, :]
        s = profile_coordinate(x, y, radius, straight)
        if straight:
            fill = np.broadcast_to(_strip(xs, radius, width, dx)[:, None], s.shape)
            nx, ny = np.ones_like(s), np.zeros_like(s)
        else:
            fill = disk_fractions(xs, ys, dx, radius+width/2) - disk_fractions(xs, ys, dx, radius-width/2)
            fill = np.where(fill < 1e-10, 0., np.where(fill > 1-1e-10, 1., fill))
            rr = np.hypot(x, y)
            nx = np.divide(x, rr, out=np.zeros_like(s), where=rr>0)
            ny = np.divide(y, rr, out=np.zeros_like(s), where=rr>0)
        inside = (abs(s) < half_length) & (fill>0) & (x>0)
        local = g["silicon_index"] + g.get("phase_delta_n",PROFILE["delta_index"])*(1+np.cos(np.pi*s[inside]/half_length))/2
        fraction, nx, ny = fill[inside], nx[inside], ny[inside]
        slab = np.clip((np.minimum(zs+dx/2, height/2) - np.maximum(zs-dx/2, -height/2))/dx, 0., 1.)
        below = np.clip((-height/2-(zs-dx/2))/dx, 0., 1.)
        for k in np.flatnonzero(slab > 0):
            depth, oxide = slab[k], below[k]
            if c == 2:
                column = 1/(oxide/sub + depth/local**2 + (1-oxide-depth)/top)
                background = 1/(oxide/sub + (1-oxide)/top)
                values = (1/(fraction*column+(1-fraction)*background),)
            else:
                xx, xy, yy = in_plane_inverse(fraction, nx, ny, depth, oxide, local**2, sub, top)
                values = (xx, xy) if c == 0 else (xy, yy)
            for row, value in zip(rows, values, strict=True):
                baseline[row, :, :, k][inside] = value
    return baseline


def faces(g):
    straight = g["case"].startswith("straight")
    box = ((1.8, 4.4), (-2., 2.), (-.775, .775)) if straight else ((-2.,4.35), (-4.40,4.40), (-.775,.775))
    axes = [o+(np.arange(n)+.5*(i==2))/g["resolution"] for i,(o,n) in enumerate(zip(g["origin_um"],g["shape"]))]
    ends = [[int(np.argmin(abs(a-v))) for v in bounds] for a,bounds in zip(axes,box)]
    if any(abs(a[idx]-v)>1e-9 for a,indices,bounds in zip(axes,ends,box) for idx,v in zip(indices,bounds)):
        raise ValueError("Flux integration surface is not aligned to its physical coordinate.")
    result = []
    for axis in range(3):
        for high in (0,1):
            start = [p[0] for p in ends]
            size = [r-l+1 for l,r in ends]
            start[axis] = ends[axis][high]
            size[axis] = 1
            result.append(dict(axis=axis, sign=2*high-1, start=start, size=size))
    return result


class EnclosedFields(SurfaceDFT):
    """Native co-located Fourier fields on the original tangent and a closed six-face box."""
    def __init__(self, cfg):
        g = cfg["geometry"]
        super().__init__(cfg["observer_ports"], origin=g["origin_um"], dx=1/g["resolution"])
        self.faces = cfg["enclosure"]

    def sample(self, new, old, interpolate, jnp):
        tangent = super().sample(new, old, interpolate, jnp)
        pieces = [tangent.transpose(1,0,2,3).reshape(4,-1)]
        for face in self.faces:
            region = tuple(slice(k-1,k+n+1) for k,n in zip(face["start"],face["size"]))
            sl = (slice(None), *region)
            e,h = interpolate(new.E[sl], (old.H[sl]+new.H[sl])/2)
            axis = face["axis"]
            a,b = (axis+1)%3,(axis+2)%3
            pieces.append(jnp.stack((e[a],e[b],h[a],h[b])).reshape(4,-1))
        return jnp.concatenate(pieces,axis=1)

    def arrays(self):
        out = super().arrays()
        raw = out.pop("surface_EH_y")
        nx, _, nz = self.ports[0]["size"]
        nt = len(self.ports)*nx*nz
        out["surface_EH_y"] = raw[..., :nt].reshape(*raw.shape[:3],len(self.ports),nx,nz).transpose(0,1,3,2,4,5)
        for j, face in enumerate(self.faces):
            n = int(np.prod(face["size"]))
            shape = [value for axis,value in enumerate(face["size"]) if axis!=face["axis"]]
            out[f"box_{j}"] = raw[...,nt:nt+n].reshape(*raw.shape[:3],*shape)
            nt += n
        if nt != raw.shape[-1]:
            raise ValueError("Box integration partition differs from native field sizes.")
        return out


def certify(cases=RUNS):
    certified = {}
    for case in cases:
        cfg=configuration(case)
        g=cfg["geometry"]
        same=dict(g,smooth_case=case.split("-")[0]+"-ref")
        a,b=material(same,cfg["role"]),material(g,cfg["role"])
        x,y,z=np.where(np.any(a!=b,axis=0))
        phase=case.endswith(("phase","gentle"))
        if bool(x.size)!=phase:
            raise ValueError("Expected a strictly localized, nonempty phase intervention.")
        apertures = list(cfg["ports"]) + [dict(start=cfg["source_grid_start"],size=cfg["ports"][0]["size"])]
        # The straight tangent at y=0 intentionally lies in the phase section.
        if not case.startswith("straight"):
            apertures += cfg["observer_ports"]
        if g["case"]=="ring":
            mid=g["shape"][1]//2
            if not np.array_equal(a[:,:,mid-1:,:],b[:,:,mid-1:,:]):
                raise ValueError("Lower perturbation changed the upper ring.")
        for array,other in [(a,b),(reciprocal_links(a,1/3.48**2,1.)[0],reciprocal_links(b,1/3.48**2,1.)[0])]:
            for p in apertures:
                sl=(slice(None),*(slice(i-1,i+n+1) for i,n in zip(p["start"],p["size"])))
                if not np.array_equal(array[sl],other[sl]):
                    raise ValueError("Source, tangent or terminal reference planes changed.")
        certified[case] = dict(material_sha256=fingerprint(b),base_sha256=fingerprint(a),
                               changed_voxels=x.size,matched_halos=len(apertures),
                               bounds=[[int(v.min()),int(v.max())] for v in (x,y,z)] if x.size else [])
    return certified


def acquire(case, data, certificate):
    from scripts.profile_ring_wall_memory import memory
    cfg=configuration(case)
    if certificate["protocol_sha256"]!=cfg["smooth_protocol_sha256"]:
        raise ValueError("Wrong preregistration.")
    before=memory()
    if before[1]<6204:
        raise MemoryError("Insufficient free GPU memory for r20 control.")
    start=time.monotonic()
    observer=EnclosedFields(cfg) if cfg["enclosure"] else SurfaceDFT(
        cfg["observer_ports"],origin=cfg["geometry"]["origin_um"],dx=.05)
    def wave(native, _):
        return {n:fingerprint(np.asarray(getattr(native,"_"+n))) for n in ("E","H","time_offset_E","time_offset_H")}
    m=acquire_config(cfg,case,data,material,extra_sources=EXTRA+((str(GENTLE),) if case.endswith("gentle") else ()),field_observer=observer,waveform_probe=wave)
    if m["material_sha256"]!=certificate["cases"][case]["material_sha256"] or not m["performance"]["cuda_event_elapsed_seconds"]:
        raise ValueError("Native material or physical GPU clock verification failed.")
    resources=data/(case+"-resource.json")
    if not resources.exists():
        with tempfile_file(resources,"w") as f:
            json.dump(dict(stage_sha256=digest(data/(case+".json")), worker_wall_s=time.monotonic()-start,
                           free_MiB_before=before[1],free_MiB_after=memory()[1]), f)
    print(case, m["performance"]["steps"],m["performance"]["cuda_event_elapsed_seconds"],flush=True)


def launch(cases, data, certificate):
    from scripts.run_ring_direction_campaign import observed_run
    with gpu_lock_path().open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        for case in cases:
            if (data/(case+"-resource.json")).exists():
                m=json.loads((data/(case+".json")).read_bytes())
                res=json.loads((data/(case+"-resource.json")).read_bytes())
                if (m["config"]!=configuration(case) or digest(data/(case+".npz"))!=m["arrays_sha256"]
                    or res["stage_sha256"]!=digest(data/(case+".json")) or m["sources"]!={p:digest(ROOT/p) for p in m["sources"]}):
                    raise ValueError("Saved checkpoint verification failed.")
                continue
            if any((data/(case+ext)).exists() for ext in (".npz",".json")):
                raise RuntimeError("Incomplete native acquisition. Preserve it and use a new output directory.")
            logfile=data/(case+"-"+str(time.time_ns())+".log")
            command=[sys.executable,"-m","scripts.ring_smooth_control","acquire",str(data),"--case",case]
            env=dict(os.environ, JAX_PLATFORMS="cuda",PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",XLA_PYTHON_CLIENT_PREALLOCATE="false")
            with logfile.open("x") as stream:
                observed_run(command,ROOT,env,stream,logfile.with_suffix(".telemetry.json"),data/(case+".json"))
            print(case,"complete",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=("certify","acquire","controls","closed","certify-gentle","controls-gentle","closed-gentle"))
    parser.add_argument("directory",type=Path)
    parser.add_argument("--case",choices=RUNS+GENTLE_RUNS)
    args=parser.parse_args()
    data=args.directory.resolve()
    data.mkdir(parents=True,exist_ok=True)
    path=data/"geometry.json"
    gentle=args.task.endswith("-gentle")
    protocol=GENTLE if gentle else PROTOCOL
    if args.task.startswith("certify"):
        cert=dict(protocol_sha256=digest(ROOT/protocol),cases=certify(GENTLE_RUNS if gentle else RUNS))
        if path.exists() and json.loads(path.read_bytes())!=cert:
            raise ValueError("Refusing to replace a different certificate.")
        if not path.exists():
            with tempfile_file(path,"w") as f:json.dump(cert,f,indent=2)
    elif args.task=="acquire":
        acquire(args.case,data,json.loads(path.read_bytes()))
    else:
        if args.task.startswith("closed"):
            review=json.loads((data/"control-result.json").read_bytes())
            if not review["qualified"] or review["protocol_sha256"]!=digest(ROOT/protocol):
                raise ValueError("Closed holdouts require an approved matching control result.")
        cases=(GENTLE_RUNS[:2] if args.task=="controls-gentle" else GENTLE_RUNS[2:]) if gentle else (
            RUNS[:4] if args.task=="controls" else RUNS[4:])
        launch(cases,data,path)
