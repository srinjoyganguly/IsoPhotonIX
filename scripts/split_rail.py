"""Challenge the moving mesh by retaining a fixed interior lattice."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from scripts.measure_conforming_rail import PLAN, OP, cases, digest
from scripts.propagate_rail import axis, operator

SPLIT = PLAN.with_name("circuit-rail-split-protocol.json")


def geometry(n, w, box, q):
    y, inside = axis(w, box[0], round(4*n*w), 1.25)
    z, _ = axis(.25*(1+12/n), box[1], n+12, 0)
    a, b = q/48-.125, q/48+.125
    for face in (a,b):
        z = np.sort(np.r_[z[np.abs(z-face)>1e-12], face])
    mask = inside[:,None] & (z[:-1]>=a) & (z[1:]<=b)
    if abs((np.outer(np.diff(y), np.diff(z))*mask).sum()-.25*w) > 1e-12:
        raise ValueError("Incorrect core area")
    return y, z, np.where(mask, 3.48**2, 1.45**2)


def measure(root, key, args, acquire=False):
    spec = json.loads(SPLIT.read_bytes())
    if digest(PLAN)!=spec["control"] or digest(OP)!=spec["operator"]:
        raise ValueError("Changed phase control")
    path = root/(key+".json")
    raw, checksum = path.with_suffix(".npz"), path.with_suffix(".sha256")
    versions = dict(scipy="1.17.1", numpy="2.4.6")
    cfg = dict(args=list(args), worker=digest(Path(__file__)), protocol=digest(SPLIT),
               versions=versions, target="CPU")
    if acquire and not path.exists():
        cpu = sorted(os.sched_getaffinity(0))
        env = dict(CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu", MKL_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        if (len(cpu)!=1 or any(os.getenv(k)!=v for k,v in env.items())
                or any(version(k)!=v for k,v in versions.items())):
            raise RuntimeError("Use the pinned single-thread CPU environment")
        start = perf_counter()
        from scipy.sparse import diags
        from scipy.sparse.linalg import eigsh
        y,z,eps = geometry(*args[:4])
        curl,mass,lengths = operator(y,z,eps,args[-1])
        d = diags(np.sqrt(lengths)) @ curl @ diags(1/np.sqrt(mass))
        v0 = np.random.default_rng(351).standard_normal(len(mass))
        lam,u = eigsh((d.T @ d).tocsc(), k=1, sigma=(2*np.pi*(1/1.55))**2,
                       which="LM", tol=1e-12, v0=v0, ncv=12)
        with raw.open("xb") as f:
            np.savez_compressed(f,y=y,z=z,E=u[:,0]/np.sqrt(mass))
        data = dict(cfg, frequency=float(np.sqrt(lam[0])/(2*np.pi)), dofs=len(mass),
                    cells=int(eps.size), affinity=cpu, seconds=perf_counter()-start,
                    peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, raw=digest(raw))
        with path.open("x") as f:
            json.dump(data, f, allow_nan=False, sort_keys=True)
        with checksum.open("x") as f:
            f.write(digest(path))
    data = json.loads(path.read_bytes())
    if (any(data[k]!=v for k,v in cfg.items()) or digest(path)!=checksum.read_text()
            or len(data["affinity"])!=1 or digest(raw)!=data["raw"]):
        raise ValueError("Altered split checkpoint "+key)
    return dict(data,sha256=digest(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stage", type=int, choices=range(3,147))
    a = p.parse_args()
    args = cases()[1]["b"][a.stage]
    print("Start", a.stage, args, flush=True)
    row = measure(a.root,"s"+str(a.stage),args,True)
    print(a.stage, row["frequency"], row["seconds"], row["peak_KiB"], flush=True)
