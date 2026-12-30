"""Freeze two independent vertical-registration forecasts before the new loaded responses."""
import argparse
import json
import math
from pathlib import Path

from scripts.audit_ring_filed_mode import verified, FSP_SHA
from scripts.compare_ring_reference_dispersion import RECEIPTS
from scripts.loaded_ring_x_registration import ROOT, digest, key, read

EV = ROOT / "docs/verification"
PLAN = EV / "ring-grid-z-protocol.json"
ROLES = ("bottom-reference", "top-reference", "plus-half")
RADII = (1.45,1.65)


def checked_parent(data, mesh):
    folder = data/f"ring-matched-r{mesh}"
    sigs = json.loads(PLAN.read_bytes())["parents"][str(mesh)]
    root = folder/"frozen"
    manifest = root/"vertical-manifest.json"
    certificate = folder/"certificate.json"
    paths = [manifest, certificate, *(folder/(key(mesh,r)+".json") for r in (ROLES[2],*ROLES[:2]))]
    if list(map(digest,paths))!=sigs:
        raise ValueError("Wrong parent solver or acquisition")
    for name,expected in json.loads(manifest.read_bytes())["files"].items():
        item = root/name
        if not item.resolve().is_relative_to(root.resolve()) or digest(item)!=expected:
            raise ValueError("Parent source differs: "+name)
    for role in ROLES:
        m,_ = read(folder,key(mesh,role))
        g = m["config"]["geometry"]
        if (m["certificate_sha256"]!=sigs[1] or m["frozen_sources_sha256"]!=sigs[0]
                or g["vertical_center_shift_cells"]!=.5 or g["resolution"]!=mesh
                or (role==ROLES[2] and g["ring_x_shift_cells"]!=.5)):
            raise ValueError("Wrong native parent")
    return folder


def slopes(peaks, radius):
    a,b,c = peaks
    if not (0<a<b<c and radius>0):
        raise ValueError("Expected three successive spectral peaks")
    return [1/(2*math.pi*radius*(1/x-1/y)) for x,y in ((a,b),(b,c))]


def index_pair(a,b,sign):
    def corrected(row):
        st = row["straight"]
        if sign is None:
            return st["full"]
        bend = row["curved"][sign]
        if not bend["tracked"]:
            raise ValueError("Bend branch changed")
        return st["full"]+(bend["mode"]["neff"]-st["continuous"])
    return corrected(a)-corrected(b)


def predict(mesh, parent, project):
    from scripts.check_three_mesh_bend_phase import native_error
    from scripts.ring_vertical_registration import case
    file = EV/RECEIPTS[mesh]
    peaks = [m["wavelength_um"] for m in json.loads(file.read_bytes())["all_three_peaks"]]
    geometry = read(parent,key(mesh,ROLES[2]))[0]["config"]["geometry"]
    ng = slopes(peaks,geometry["radius_um"])
    wave = json.loads((EV/"ring-filed-mode.json").read_bytes())["wave_um"]
    crops = {}
    for radius in RADII:
        zero, half = (case(parent,project,mesh,wave,z,radius) for z in (0.,.5))
        # Zero-registration cross-section is independently compared to its new
        # native volume after reconstruction. case's old array was translated.
        half_error = native_error(parent,mesh,radius)
        if half_error>2e-5:
            raise ValueError("Filed cross section changed")
        dn = {s or "straight":index_pair(zero,half,s) for s in (None,"1","-1")}
        crops[str(radius)] = dict(delta_n=dn,half_epsilon_error=half_error,
            control_difference_to_zero=zero["max_zero_epsilon_error"],
            tracking=[{s:r["curved"][s]["mode"]["E_overlap"] for s in ("1","-1")} for r in (zero,half)])
    spread = max(abs(crops["1.45"]["delta_n"][k]-crops["1.65"]["delta_n"][k]) for k in ("straight","1","-1"))
    bounds = {}
    for label,branch in (("straight",("straight",)),("with_bend",("1","-1"))):
        shifts = [1000*peaks[1]*c["delta_n"][sign]/ngroup for c in crops.values()
                  for sign in branch for ngroup in ng]
        bounds[label] = [min(shifts),max(shifts)]
    return dict(parent_receipt_sha256=digest(file),lambda_um=wave,peaks_um=peaks,
        group_indices=ng,control=crops,max_crop_index_spread=spread,
        crop_pass=bool(spread<=.0008),motion_zero_minus_half_nm=bounds)


def freeze(data):
    project = verified(data/"loaded-ring-x-registration-preflight"/"ansys-loaded-ring.fsp",FSP_SHA)
    sources = ["ring_grid_z","check_three_mesh_bend_phase","ring_vertical_registration",
               "ring_bent_operator","ring_yee_phase","audit_ring_filed_mode"]
    return dict(plan=digest(PLAN),project=FSP_SHA,
        code={s:digest(ROOT/"scripts"/(s+".py")) for s in sources},
        meshes={str(m):predict(m,checked_parent(data,m),project) for m in (28,24)})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("output",type=Path)
    a = p.parse_args()
    result = freeze(a.data)
    text = json.dumps(result,indent=2,allow_nan=False)
    with a.output.open("x") as f:
        f.write(text+"\n")
    for mesh,row in result["meshes"].items():
        print(mesh,row["motion_zero_minus_half_nm"],row["crop_pass"])
