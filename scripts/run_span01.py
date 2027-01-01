"""Check geometry on CPU and bind all new field batches to the verified materials."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts import metric_physical_study as registry, span01 as fixed, span01_wide as wide
from scripts.acquire_metric_study import acquire
from scripts.batch_metric_lead import advance_role
from scripts.finite_metric_admission import PROTOCOL
from scripts.measure_finite_metric import make
from scripts.metric_native_checkpoint import durable_json, sha
from scripts.run_metric_transverse import overlay


PLAN="0a54d1a4f3263220967fb29a446cedcda8e215378b760ed30cb1868351a6ccaa"
CONTROL="2aaa5c06f34686765e7f1eae64591c56473fe275ed010d903ab9ae53566c1957"
PARENT="c67858645cb53997f65e4244757d93fc52139aaf7181a91ef4e80b75b3e6a99a"
HERE=Path(__file__).resolve().parent
CASES=(fixed.STUDY,wide.STUDY)
# The original placement and first failed pre-step attempt remain under span01.
DIRECTORY="span01-native"


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def read(p):
    return json.loads(p.read_bytes())


def inputs(root,study):
    overlay(root)
    package=HERE/"span01/scripts"
    require(Path(registry.__file__).resolve()==package/"metric_physical_study.py"
            and registry.TRANSVERSE==fixed.STUDY and registry.metric_sheet is wide,
            "Use PYTHONSAFEPATH and the dedicated scripts/span01 path")
    require(sha(fixed.PROTOCOL)==PLAN and sha(root/"transverse/preflight.json")==PARENT
            and sha(root/"transverse/upper-transverse/spectrum.json")==CONTROL,
            "Changed plan or baseline")
    require(all(callable(getattr(registry.module(case),"check_native",None)) for case in CASES),
            "Missing native propagation check")
    for fn in (advance_role,acquire,make):
        require(Path(fn.__globals__["__file__"]).resolve().parent==HERE,"wrong worker path")
    modules=("span01","span01_wide","run_span01","measure_finite_metric","profile_finite_metric",
             "metric_transverse","metric_collection","metric_etch_refinement","run_metric_transverse",
             "finite_metric_admission","finite_metric_evolution","metric_taper_refinement",
             "metric_native_checkpoint","metric_duration","finite_grating_metric_grid","metric_observation_plane",
             "batch_metric_lead","acquire_metric_study","reduce_finite_metric_device","calibrate_finite_grating")
    return dict(plan=PLAN,prior=CONTROL,parent=PARENT,package=sha(package/"__init__.py"),
                modules={m:sha(HERE/(m+".py")) for m in modules},
                **registry.provenance(study,PROTOCOL,sha))


def check_native(root,m,coords,host):
    role=m["role"]
    study=m["physical_study"]
    home=root/"transverse/upper-transverse"
    path=home/f"native/tidy3d-mirror-y-20nm-{role}-run-gpu.json"
    original=read(home/"spectrum.json")["native"][role]
    require(read(path)==original and sha(path.with_suffix(".npz"))==original["raw_sha256"],
            "archived native inputs")
    if host:
        original=read(root/"transverse/preflight.json")[role]["metadata"]
    for k in ("pml","common_epsilon_sha256","dt_seconds","courant_factor","source_ends_fs",
              "source_z_lower_edge_um","upper_z_colocated_um","output_x_lower_edge_um","fdtdx_version",
              "jax_version","observation_implementation_sha256","grid_implementation_sha256"):
        require(m[k]==original[k],"changed "+k)
    scope=json.loads(json.dumps(original["verified_native_slices"]))
    scope["upper"][1][1]+=36
    if study==wide.STUDY:
        scope["beam"][1][1]+=47
        source=m["original_eh"],m["original_delay"]
        require(0<m["sheet_gain"]<1 and m["sheet_error"]<=1.e-6,"common field differs")
    else:
        source=m["source_eh_sha256"],m["source_delay_sha256"]
    require(study in CASES and m["half_y_shape"]==[1811,140,125] and m["dt_seconds"]==fixed.DT
            and m["protocol_sha256"]==PLAN and m["setup_backend"]==("cpu" if host else "gpu")
            and json.loads(json.dumps(m["verified_native_slices"]))==scope
            and source==(original["source_eh_sha256"],original["source_delay_sha256"]),
            "shape, clocks, launch or slices")
    with np.load(path.with_suffix(".npz"),allow_pickle=False) as old:
        for k in ("edges_x_um","edges_z_um","upper_x_edges_um","port_y_edges_um",
                  "port_z_edges_um","wavelength_um"):
            np.testing.assert_array_equal(old[k],coords[k])
        for k in ("edges_y_um","upper_y_edges_um"):
            np.testing.assert_array_equal(old[k],coords[k][36:-36])
        np.testing.assert_array_equal(fixed.lateral(old["edges_y_um"][12:-12]),coords["edges_y_um"])
    return sha(path)


def host_plan(root,study):
    result={}
    for role in ("reference","device"):
        target,cfg,key,native,arrays,m,coords=make("tidy3d",20,role,"cpu","plan",study=study)
        require(target.platform=="cpu","CPU only")
        result[role]=dict(control=check_native(root,m,coords,True),metadata=m)
        print(study,role,m["half_y_shape"],m["verified_native_slices"],flush=True)
        del cfg,key,native,arrays
    return result


def verify(root,study,expected):
    p=root/DIRECTORY/(study+".json")
    require(sha(p)==expected,"changed host certificate")
    info=read(p)
    require(info["sources"]==inputs(root,study) and set(info["stages"])=={"reference","device"},
            "changed physical sources")
    for role,stage in info["stages"].items():
        path=root/f"transverse/upper-transverse/native/tidy3d-mirror-y-20nm-{role}-run-gpu.json"
        require(stage["control"]==sha(path) and sha(path.with_suffix(".npz"))==read(path)["raw_sha256"]
                and stage["metadata"]["role"]==role,"changed parent run")
    return info


def driver(root,study,windows,certificate):
    pins=inputs(root,study)
    home=root/DIRECTORY
    home.mkdir(exist_ok=True)
    p=home/(study+".json")
    if windows is None:
        require(certificate is None,"Do not supply a digest for a new placement")
        wanted=dict(sources=pins,stages=host_plan(root,study))
        if not p.exists():
            durable_json(p,wanted)
        require(verify(root,study,sha(p))==json.loads(json.dumps(wanted,allow_nan=False)),"placement drift")
        print(sha(p),flush=True)
    else:
        verify(root,study,certificate)
        if advance_role(home/study,study,windows):
            acquire(home,study)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("study",choices=CASES)
    p.add_argument("--windows",type=int)
    p.add_argument("--host-sha")
    a=p.parse_args()
    driver(a.root.resolve(),a.study,a.windows,a.host_sha)
