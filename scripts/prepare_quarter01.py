"""Freeze the two quarter-cell controls with the original GPU restart pilot."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from scripts import prepare_ring_grid_z as base
from scripts import forecast_quarter01 as prediction
from scripts.forecast_quarter01 import PLAN, TARGET
from scripts.ring_grid_z import RADII, ROLES, ROOT, checked_parent, digest, key, read


FINGERPRINT = "609f1363027f64f846754c23a5624ef18d17d9a0edb8ac50c218fa1a6511eba3"


def sources(data, r):
    if digest(TARGET) != FINGERPRINT:
        raise ValueError("Unregistered displacement forecast")
    q = json.loads(TARGET.read_bytes())
    if (q["code"] != digest(prediction.__file__) or q["plan"] != digest(PLAN)
            or q["parent"] != digest(base.FORECAST) or q["meshes"][str(r)]["max_crop_spread"] > .0008):
        raise ValueError("Forecast dependencies changed")
    files = base.sources(data, r)
    prior = data/"ring-grid-z"/str(r)/"frozen"
    if any((prior/k).read_bytes() != v for k,v in files.items()):
        raise ValueError("Original z=0 worker changed")
    manifest = json.loads(files.pop("vertical-manifest.json"))

    def replace(name, old, new, count=1):
        text = files[name].decode()
        if text.count(old) != count:
            raise ValueError("Unexpected numerical source "+name)
        files[name] = text.replace(old, new).encode()

    for script in (base.DEVICE, base.GEOMETRY):
        replace(script, str(base.PLAN.relative_to(ROOT)), str(PLAN.relative_to(ROOT)))
    replace(base.STAGE, "vertical_center_shift_cells=0.", "vertical_center_shift_cells=.25")
    replace(base.DEVICE, "c=cfg(role,0.)", "c=cfg(role,.25)")
    replace(base.DEVICE, 'cert["cases"][role]["0.0"]', 'cert["cases"][role]["0.25"]', 4)
    replace(base.GEOMETRY, '"0.0"', '"0.25"', 2)
    expected = json.loads(files["parent-grid.json"])
    for g in expected.values():
        if g["vertical_center_shift_cells"] != 0.:
            raise ValueError("Unexpected parent registration")
        g["vertical_center_shift_cells"] = .25
    files["parent-grid.json"] = json.dumps(expected,sort_keys=True).encode()
    for path in (PLAN,TARGET):
        files[str(path.relative_to(ROOT))] = path.read_bytes()
    for name, body in files.items():
        if name.endswith(".py"):
            compile(body, name, "exec")
    manifest.update(protocol_sha256=digest(PLAN), quarter_preparation_sha256=digest(__file__),
                    files={k:hashlib.sha256(v).hexdigest() for k,v in files.items()})
    files["vertical-manifest.json"] = (json.dumps(manifest,sort_keys=True)+"\n").encode()
    return files


def verify_ports(data, r):
    import numpy as np
    from scripts.audit_ring_filed_mode import area_operator
    home = data/"ring-quarter01"/str(r)
    cert = json.loads((home/"certificate.json").read_bytes())
    base.bind_tree(home, cert)
    if cert["mesh"] != r or cert["protocol_sha256"] != digest(PLAN):
        raise ValueError("Wrong registration certificate")
    parent = checked_parent(data, r)
    report = {}
    for role in ROLES:
        old = read(parent,key(r,role))[0]["native"]
        zero = read(data/"ring-grid-z"/str(r),key(r,role))[0]["native"]
        c = cert["cases"][role]["0.25"]
        if (c["time_steps"] != old["time_steps"] or abs(c["native_dt_um_over_c"]-old["time_step_um_c"])>1e-9
                or c["material_sha256"] in (old["material_sha256"],zero["material_sha256"])):
            raise ValueError("Unchanged material or wrong clock")
        with np.load(home/(role+"-port.npz"),allow_pickle=False) as src:
            eps = src["eps"]
        if c["port_eps_sha256"] != hashlib.sha256(eps.tobytes()).hexdigest():
            raise ValueError("Changed permittivity")
        _, ny, nz = eps.shape
        y = (np.arange(ny+1)-ny/2)/r+7.2
        z = (np.arange(nz+1)-nz/2)/r+.09
        errors = {}
        for radius in RADII:
            a,b = [np.argmin(abs(y-3.6-v)) for v in (-radius,radius)]
            k,l = [np.argmin(abs(z-.09-v)) for v in (-radius,radius)]
            coords = y[a:b], z[k:l]-.25/r, y[a:b+1]-.5/r, z[k:l+1]-.75/r
            error = float(np.max(abs(np.asarray(area_operator(coords,3.48,1.44))-eps[[1,2,0],a:b,k:l])))
            if not error <= 2e-5:
                raise ValueError("Independent cross-section mismatch")
            errors[str(radius)] = error
        report[role] = errors
    return report


def prepare(data, r, gpu=False):
    home = data/"ring-quarter01"/str(r)
    frozen = home/"frozen"
    for name, body in sources(data,r).items():
        dest = frozen/name
        if dest.resolve() != dest.absolute() or not dest.resolve().is_relative_to(frozen):
            raise ValueError("Redirected numerical input")
        if gpu:
            if dest.read_bytes() != body:
                raise ValueError("Frozen worker changed")
        else:
            base.put(dest,body)
    if not gpu:
        env = dict(os.environ,PYTHONPATH=str(frozen),CUDA_VISIBLE_DEVICES="",JAX_PLATFORMS="cpu")
        subprocess.run([sys.executable,"-B","-m","scripts.ring_r28_geometry",str(home)],
                       cwd=frozen,env=env,check=True)
    print(verify_ports(data,r),flush=True)
    if gpu:
        from scripts.run_vertical_ring_campaign import run
        if (os.environ.get("XLA_CLIENT_MEM_FRACTION") != "0.375"
                or os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE") != "false"
                or not Path(os.environ["PHOTONICS_GPU_LOCK"]).is_absolute()):
            raise ValueError("Expected the registered CUDA allocator and absolute lock path")
        run(home)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("mesh",type=int,choices=(24,28))
    p.add_argument("--gpu",action="store_true")
    args = p.parse_args()
    prepare(args.data.resolve(), args.mesh, args.gpu)
