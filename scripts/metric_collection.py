"""Independent upper-plane support and late-window controls on the registered 16 nm grid."""
import json
import math
from pathlib import Path

import numpy as np

from scripts import metric_etch_refinement as etch
from scripts.metric_native_checkpoint import durable_json, sha

STUDY = "upper-wide"
PROTOCOL = etch.PROTOCOL.with_name("finite-fiber-collection-protocol.json")
PARENT = etch.PROTOCOL.with_name("finite-fiber-etch-z.json")
DT, courant, taper_grid = etch.DT, etch.courant, etch.taper_grid
END_FS = {"reference":600, "device":2520}
CONFIG_FS = 2521   # allow ceil of the last step


def vertical(z,study):
    if study!=STUDY:
        raise ValueError("Wrong collection control")
    return etch.vertical(z,etch.REFINED)


def extend(x,interior,original):
    new = int(np.argmin(abs(x+12.6)))
    if not interior<=new<original or abs(x[new]+12.6)>.06:
        raise ValueError("Cannot extend the physical detector inside the domain")
    return new


def source_file(root,role):
    if sha(PARENT)!=json.loads(PROTOCOL.read_bytes())["parent_sha256"]:
        raise ValueError("Different vertical experiment")
    pin = json.loads(PARENT.read_bytes())["timing"][etch.REFINED][role]
    name = f"tidy3d-mirror-y-20nm-{role}-run-gpu"
    file = root/"etch-z"/etch.REFINED/"native"/(name+".json")
    if sha(file)!=pin["receipt_sha256"] or sha(file.with_suffix(".npz"))!=pin["raw_sha256"]:
        raise ValueError("Measured control changed")
    return file


def same_support(before, after):
    x = before["upper_x_edges_um"]
    delta = len(after["upper_x_edges_um"])-len(x)
    if delta<=0 or abs(after["upper_x_edges_um"][0]+12.6)>.06:
        raise ValueError("No new physical support")
    np.testing.assert_array_equal(after["upper_x_edges_um"][delta:],x)
    for key in ("edges_x_um","edges_y_um","edges_z_um","upper_y_edges_um",
                "port_y_edges_um","port_z_edges_um","wavelength_um"):
        np.testing.assert_array_equal(before[key],after[key])
    return delta


def check_native(root,meta,coords,host=False):
    path = source_file(root,meta["role"])
    prior = json.loads(path.read_bytes())
    keys = ("dt_seconds","pml","half_y_shape","physical_domain_um","source_z_lower_edge_um",
            "upper_z_colocated_um","output_x_lower_edge_um","source_eh_sha256","epsilon_sha256",
            "courant_factor","grid_implementation_sha256","observation_implementation_sha256",
            "jax_version","fdtdx_version","source_ends_fs","source_delay_sha256")
    if host:
        plan = root/"etch-z"/"preflight.json"
        if sha(plan)!=json.loads(PARENT.read_bytes())["preflight_sha256"]:
            raise ValueError("Wrong host preflight")
        prior["source_delay_sha256"]=json.loads(plan.read_bytes())["study"][etch.REFINED]["source_delay_host_sha256"]
    if (meta["physical_study"]!=STUDY or meta["protocol_sha256"]!=sha(PROTOCOL)
            or meta["dt_seconds"]!=DT or any(meta[k]!=prior[k] for k in keys)):
        raise ValueError("Unexpected timing, grid, source, delay or material")
    with np.load(path.with_suffix(".npz")) as a:
        delta = same_support(a,coords)
    return path,delta


def relative(x,y):
    if x.shape!=y.shape or not np.isfinite(y).all() or not np.any(x):
        raise ValueError("Invalid measured support")
    return float(np.linalg.norm(np.asarray(y,complex)-x)/np.linalg.norm(np.asarray(x,complex)))


class FixedHorizon(etch.FixedHorizon):
    """Keep a separate stopping decision at the original physical horizon."""
    def validate_resume(self,checkpoint):
        role = self.inner.metadata["role"]
        end = math.ceil(etch.END_FS[role]*1e-15/DT)
        if checkpoint.manifest["end"]==end:
            self.evaluate(checkpoint)
        elif checkpoint.manifest["end"]>end:
            saved=json.loads((checkpoint.root.parent.parent/(role+"-intersection.json")).read_bytes())
            expected,=(r for r in checkpoint.summaries() if r["end"]==end)
            keys={"upper","output"} if role=="device" else {"upper"}
            original=source_file(checkpoint.root.parent.parents[2],role)
            if (saved["window_sha256"]!=expected["sha256"] or saved["end"]!=end
                    or saved["original_sha256"]!=sha(original) or set(saved["relative_l2"])!=keys
                    or not all(0<=e<=1e-5 for e in saved["relative_l2"].values())):
                raise ValueError("Invalid original-duration intersection")

    def evaluate(self,checkpoint):
        m = self.inner.metadata
        role = m["role"]
        end = math.ceil(etch.END_FS[role]*1e-15/DT)
        if checkpoint.manifest["end"]==end:
            native = checkpoint.root.parent
            path,delta = check_native(native.parents[2],m,self.inner.coords)
            row = checkpoint.summaries()[-1]
            with np.load(path.with_suffix(".npz")) as a, np.load(checkpoint.root/row["file"]) as b:
                errors = {"upper":relative(a["upper"][-1],b["upper"][:,:,delta:])}
                if role=="device":
                    errors["output"]=relative(a["output"][-1],b["output"])
            test = dict(original_sha256=sha(path),window_sha256=row["sha256"],added_cells=delta,
                        end=end,relative_l2=errors,duration=self.inner.evaluate(checkpoint))
            out = native.parent/(role+"-intersection.json")
            if out.exists():
                if json.loads(out.read_bytes())!=test:
                    raise ValueError("Inconsistent checkpoint result")
            else:
                durable_json(out,test)
            if max(errors.values())>1e-5:
                raise ValueError("Measured intersection failed before duration extension")
        return super().evaluate(checkpoint)
