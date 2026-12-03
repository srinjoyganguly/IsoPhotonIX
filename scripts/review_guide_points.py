"""Grade physical six-component probes including signs, staggered clocks and independent Fourier fields."""
import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from scripts.loaded_ring_x_registration import ROOT,digest
from scripts.review_guide_replay import replay_metrics


def archive(path):
    with ZipFile(path) as z:
        cfg=json.loads(z.read("config.json"));m=json.loads(z.read("metadata.json"))
        with np.load(io.BytesIO(z.read("arrays.npz")),allow_pickle=False) as a:
            fields={k:a[k] for k in a if k.startswith("probe_")}
    return cfg,m,fields


def run(data):
    plus,pm,p=archive(data/"gui-plus.zip");minus,mm,m=archive(data/"gui-minus.zip")
    if pm["actual_device"]!="CPU" or mm["actual_device"]!="CPU" or pm["time_steps"]!=mm["time_steps"]:
        raise ValueError("Real native clocks and target must match.")
    pm_source=plus["experiment"]["sources"][0];mm_source=minus["experiment"]["sources"][0]
    if pm_source["amplitude"]!=1 or mm_source["amplitude"]!=-1:raise ValueError("Expected signed drives.")
    mm_source["amplitude"]=1.
    if plus!=minus:raise ValueError("The received jobs differ beyond the sign of the drive.")
    if not np.array_equal(p["probe_xyz_um"],np.asarray([[-.5,.09,.05],[.52,-.13,.11]])):
        raise ValueError("Probe coordinates differ from registration.")
    for k in p:
        if not np.all(np.isfinite(p[k])) or not np.all(np.isfinite(m[k])):raise ValueError("Nonfinite native fields.")
    outcomes={}
    dt=pm["time_step_fs"]
    for key,raw,meta in (("positive",p,pm),("negative",m,mm)):
        e,h=raw["probe_e_time_fs"],raw["probe_h_time_fs"]
        common=raw["probe_synchronized_fields"];native=raw["probe_signed_native_fields"]
        if (len(e)!=meta["time_steps"]+1 or not np.allclose(np.diff(e),dt,atol=1e-12,rtol=0) or
            not np.allclose(e-h,.5*dt,atol=1e-12,rtol=0) or not np.array_equal(raw["probe_synchronized_time_fs"],e[:-1])
            or not np.array_equal(common[:,:,:3],native[:-1,:,:3])
            or not np.array_equal(common[:,:,3:],.5*(native[:-1,:,3:]+native[1:,:,3:]))):
            raise ValueError("Signed temporal collocation failed.")
        checks=[]
        for i,coords in enumerate(raw["probe_xyz_um"]):
            dft,integrated=raw["probe_native_dft"][i],raw["probe_offline_dft"][i]
            if np.linalg.norm(dft)<=0:raise ValueError("No physical excitation at registered probe.")
            resolved=abs(dft)>.01*abs(dft).max()
            rel=float(np.linalg.norm(dft-integrated)/np.linalg.norm(dft))
            phase=float(np.max(abs(np.angle(integrated[resolved]*dft[resolved].conj()))))
            checks.append(dict(position_um=coords.tolist(),vector_relative_error=rel,phase_max_above_floor_rad=phase,
                resolved_components=[v for v,mask in zip(meta["point_probe_components"],resolved) if mask],
                native_dft_real=dft.real.tolist(),native_dft_imag=dft.imag.tolist(),qualified=bool(rel<=.01 and phase<=.05)))
        outcomes[key]=dict(points=checks,native_samples=len(e),time_step_fs=dt,duration_fs=e[-1],
            synchronized_samples=len(common),synchronized_final_fs=e[-2])
    sign={}
    for k in ("probe_signed_native_fields","probe_synchronized_fields","probe_offline_dft","probe_native_dft"):
        sign[k]=float(np.linalg.norm(p[k]+m[k])/np.linalg.norm(p[k]))
    browser={}
    for name,path in (("positive","studio-result.json"),("negative","studio-negative.json")):
        j=json.loads((data/path).read_bytes())
        if j["point_field_rows"]!=12 or j["point_coordinates"]!=p["probe_xyz_um"].tolist() or j["external_requests"] or j["page_errors"]:
            raise ValueError("Browser field table, coordinates, or local-only check failed.")
        browser[name]=dict(point_field_rows=j["point_field_rows"],point_rows_sha256=j["point_rows_sha256"],native_table_rows=len(j["actual_rendered_rows"]))
    nb_paths=list((data/"studio-replay"/"output").glob("*/reproduction-check.json"))
    if len(nb_paths)!=1:raise ValueError("Expected exactly one standalone notebook result.")
    executed=json.loads((data/"studio-executed.ipynb").read_bytes());cells=[c for c in executed["cells"] if c["cell_type"]=="code"]
    if any(c["execution_count"] is None or any(v["output_type"]=="error" for v in c["outputs"]) for c in cells):raise ValueError("Notebook did not run every code cell.")
    replay={"Python":replay_metrics(data/"studio-python"/"reproduction-check.json"),"Jupyter":replay_metrics(nb_paths[0])}
    return dict(protocol_sha256=digest(ROOT/"docs"/"verification"/"guide-field-probes-protocol.json"),source_sha256=digest(Path(__file__)),
        native=outcomes,signed_relative_error=sign,browser=browser,replay=replay,executed_notebook_code_cells=len(cells),
        package_sha256={k:digest(data/k) for k in ("gui-plus.zip","gui-minus.zip","studio-bundle.zip")},
        qualified=bool(all(c["qualified"] for item in outcomes.values() for c in item["points"]) and max(sign.values())<=1e-6 and all(v["qualified"] for v in replay.values())))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("data",type=Path);parser.add_argument("output",type=Path)
    a=parser.parse_args();a.output.write_text(json.dumps(run(a.data),indent=2,allow_nan=False)+"\n")
