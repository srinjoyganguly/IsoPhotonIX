"""Compare a signed spatial trace of two Meep waveguides at one physical time."""
from hashlib import sha256
import json
import math

import numpy as np

from .compare3d import physics_spec
from .solver_environment import FINE_DURATION_FS, meep_volume_supported, meep_volume_steps, native_target_matches
from .source_snapshot import read_implementation
from .volume import COMPONENTS, stored_volume

POINTS = np.linspace(0., 2.5, 101)
TRANSVERSE = np.linspace(-1., 1., 101)
STATIONS = (1., 1.5, 2.)


def centreline(arrays, xs=POINTS):
    return interpolate(arrays, "x", xs, 0.)


def interpolate(arrays, axis_name, points, fixed):
    """Slice the raw z,y,x samples along x or y. The other horizontal coordinate is fixed."""
    if axis_name not in ("x","y"):
        raise ValueError("Choose the x or y axis.")
    result=arrays["field"]
    other="y" if axis_name=="x" else "x"
    if axis_name=="y":
        result=result.swapaxes(1,2)
    for axis,coordinate in (("z",0.),(other,fixed),(axis_name,points)):
        grid=arrays[axis+"_um"]
        if np.any(coordinate<grid[0]) or np.any(coordinate>grid[-1]):
            raise ValueError("The sampling line extends outside the stored grid.")
        k=np.clip(np.searchsorted(grid,coordinate),1,len(grid)-1)
        frac=(coordinate-grid[k-1])/(grid[k]-grid[k-1])
        # Cast only the contributing planes. Leave the saved volume immutable.
        result=(1-frac)*np.asarray(result[k-1],float)+frac*np.asarray(result[k],float)
    return result


def measures(coarse,fine):
    if coarse.shape!=fine.shape or coarse.ndim!=1 or not len(coarse) or not np.isfinite([coarse,fine]).all():
        raise ValueError("Incomplete field comparison.")
    difference=fine-coarse
    worst=int(np.argmax(abs(difference)))
    energy=float(fine@fine)
    return dict(maximum_index=worst,maximum_abs=float(abs(difference[worst])),
                relative_l2=math.sqrt(float(difference@difference)/energy) if energy else None,
                relative_mean_square=abs(float(coarse@coarse)/energy-1) if energy else None)


def measured(job,path):
    c=job["config"]
    if job["status"]!="completed" or not meep_volume_supported(c):
        raise ValueError("Choose two completed Meep 3D waveguides with the default Ey sheet.")
    m=json.loads((path/"metadata.json").read_bytes())
    if c!=json.loads((path/"config.json").read_bytes()) or c!=m["config"]:
        raise ValueError("Saved study and run settings disagree.")
    spec=physics_spec(c)
    r=spec.pop("resolution")
    dims=spec["domain"]
    if (type(r) is not int or r<=0 or min(dims[k] for k in "yz")<=2*c["pml_um"]
            or dims["x"]/2-c["pml_um"]<=POINTS[-1]):
        raise ValueError("The full 0–2.5 µm trace must lie inside the guide domain, outside the absorbing layers.")
    source=m["source"]
    if (m["solver"]!="meep" or m["requested_solver"]!="meep" or m["dimensions"]!="3D"
            or m["field_components"]!=list(COMPONENTS) or m["field_component"]!="Ey"
            or source["component"]!="Ey" or source["x_um"]>=0 or source["wavelength_um"]!=c["wavelength_um"]):
        raise ValueError("A matching upstream Ey source and recorded Ex, Ey, Ez fields are required.")
    steps=meep_volume_steps(r,c["duration_fs"])
    dt=.5e9/(299792458*r)
    if (m["time_steps"]!=steps or m["courant_factor"]!=.5 or m["grid_spacing_um"]!=1/r
            or not math.isclose(m["time_step_fs"],dt,rel_tol=1e-12)
            or not math.isclose(m["actual_duration_fs"],dt*steps,rel_tol=1e-12)):
        raise ValueError("The measured Maxwell clock does not match this mesh.")
    target=c["device"]
    if m["device"]!=target or m["requested_device"]!=target or target not in ("cpu","gpu"):
        raise ValueError("The requested and recorded targets must agree.")
    if "result" in job and job["result"]!=m:
        raise ValueError("The completed job and its saved solver receipt disagree.")
    if not native_target_matches(c,m):
        raise ValueError("Verify the native CPU or CUDA receipt, source and capacity checks.")
    if target=="cpu" and m["actual_device"]!="CPU":
        raise ValueError("Missing native CPU evidence.")
    code=m["implementation_snapshot"]["sha256"]
    read_implementation(path/"implementation.zip",code)
    checks=("versions","source","field_sampling","material_sampling","boundaries","field_units",
            "array_order","precision","actual_device")
    if any(not m[k] for k in checks):
        raise ValueError("Missing solver provenance.")
    spec.update({k:m[k] for k in checks},implementation=code)
    grid=[round(r*dims[a]) for a in "xyz"]
    if m["grid_shape"]!=grid or m["field_shape"]!=grid[::-1]:
        raise ValueError("Recorded shape differs from the physical volume.")
    return spec,dict(id=job["id"],resolution=r,steps=steps,actual_fs=m["actual_duration_fs"],
                     requested_fs=c["duration_fs"],grid=grid)


def read_trace(job,path,row):
    arrays=stored_volume(path,config=job["config"])
    r=row["resolution"]
    for a,n in zip("xyz",row["grid"],strict=True):
        grid=arrays[a+"_um"]
        expected=(np.arange(n)+.5-n/2)/r
        if len(grid)!=n or not np.allclose(grid,expected,rtol=0,atol=1.e-12):
            raise ValueError("Mesh comparison requires the recorded cell-centre coordinates.")
    with (path/"arrays.npz").open("rb") as f:
        h=sha256()
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    available=job["config"]["geometry"]["domain"]["y"]/2-job["config"]["pml_um"]
    ys=arrays["y_um"]
    cuts = []
    if available>1 and ys[0]<=-1 and ys[-1]>=1:
        cuts=[interpolate(arrays,"y",TRANSVERSE,x) for x in STATIONS]
    return dict(row,arrays_sha256=h.hexdigest(),ey=centreline(arrays).tolist()),cuts


def mesh_comparison(first,second,directory):
    if first["id"]==second["id"]:
        raise ValueError("Choose two different runs.")
    a,b=sorted((first,second),key=lambda j:j["config"]["resolution"])
    spec,coarse=measured(a,directory/a["id"])
    other,fine=measured(b,directory/b["id"])
    if coarse["resolution"]==fine["resolution"]:
        raise ValueError("Use two different mesh resolutions.")
    # Only the new 52 preset needs a different run(until=...) argument.
    # Both clocks must realise the same 18 µm/c, with evidence for every step.
    if (fine["resolution"]==52 and coarse["resolution"] in (32,36,40)
            and spec["duration_fs"]==60 and other["duration_fs"]==FINE_DURATION_FS
            and all(row["steps"]==36*row["resolution"] and
                    math.isclose(row["actual_fs"],FINE_DURATION_FS,rel_tol=1e-12) for row in (coarse,fine))):
        spec = {**spec,"duration_fs":FINE_DURATION_FS}
    if spec!=other:
        raise ValueError("Match guide geometry, materials, source, solver version, numerical code and target.")
    if abs(coarse["actual_fs"]-fine["actual_fs"])>1e-6:
        raise ValueError("The snapshots occur at different physical times.")
    coarse,left=read_trace(a,directory/a["id"],coarse)
    fine,right=read_trace(b,directory/b["id"],fine)
    transverse=None
    if left and right:
        transverse=dict(y_um=TRANSVERSE.tolist(),profiles=[
            dict(x_um=x,coarse=u.tolist(),fine=v.tolist(),metrics=measures(u,v))
            for x,u,v in zip(STATIONS,left,right,strict=True)])
    result=measures(np.array(coarse["ey"]),np.array(fine["ey"]))
    return dict(kind="guide-mesh-trace",schema_version=1,x_um=POINTS.tolist(),y_um=0.,z_um=0.,
                coarse=coarse,fine=fine,metrics=result,physical_inputs=spec,transverse=transverse,
                method="Trilinear signed Ey along x and, if supported, across y at z = 0 µm. Differences are fine minus coarse, relative to fine.",
                scope="Instantaneous field profiles. This does not establish power, phase or full-volume convergence.")
