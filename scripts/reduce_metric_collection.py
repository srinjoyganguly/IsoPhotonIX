"""Reintegrate measured fields over physical intervals with a fixed source phase."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.calibrate_finite_grating import return_window_status
from scripts.check_metric_etch import read
from scripts.measure_finite_metric import sha, array_sha
from scripts.measure_metric_delayed_return import complex_history
from scripts.metric_etch_receiver import project
from scripts.metric_etch_refinement import REFINED
from scripts.qualify_finite_metric import native_pair, sdk_basis, spectral, as_complex, widths
from scripts.reduce_metric_etch import compare

PROTOCOL = Path(__file__).resolve().parents[1]/"docs/verification/finite-fiber-collection-protocol.json"
PARENT = PROTOCOL.with_name("finite-fiber-etch-z.json")


def registered(root, case=REFINED):
    if sha(PARENT)!=read(PROTOCOL)["parent_sha256"]:
        raise ValueError("Unexpected vertical control")
    history = read(PARENT)
    folder = root/"etch-z"/case
    pins = history["timing"][case]
    if sha(folder/"spectrum.json")!=pins["total"]["spectrum_sha256"]:
        raise ValueError("Unregistered spectrum")
    row = read(folder/"spectrum.json")
    for role in ("reference","device"):
        file = folder/"native"/f"tidy3d-mirror-y-20nm-{role}-run-gpu.json"
        stage = row["native"][role]
        if (sha(file)!=pins[role]["receipt_sha256"] or stage!=read(file)
                or stage["raw_sha256"]!=pins[role]["raw_sha256"]
                or stage["source_eh_sha256"]!=history["source_eh_sha256"]
                or stage["source_delay_sha256"]!=history["matched_delay_sha256"]
                or stage["dt_seconds"]!=36e-18 or not stage["duration"]["qualified"]):
            raise ValueError("Invalid source, clock or native receipt")
    pair = native_pair(folder/"native","tidy3d",20,"gpu","run","mirror-y")
    basis,neff = sdk_basis(pair["device"][1])
    if array_sha(basis)!=row["receiver_sha256"] or neff.tolist()!=row["receiver_neff"]:
        raise ValueError("Local SDK receiver changed")
    return row,pair,basis


def gauge(row):
    p = row["common_physical_planes"]
    return np.array(p["gauge_real"])+1j*np.array(p["gauge_imag"])


def edge_lengths(data, inset):
    def area(name, node):
        return widths(data[name+"_edges_um"],node,inset.get(name,0.))
    return area("upper_x",True)[:,None]*area("upper_y",True)[None,:]


def sensitivity(row, pair, basis, inset):
    if len(inset)>1 or any(k not in read(PROTOCOL)["insets_um"] or v<0 for k,v in inset.items()):
        raise ValueError("Change only one physical dimension")
    ref,dev = (pair[k][1] for k in ("reference","device"))
    # Use the settled reference for each of the last three device observations.
    local = {"reference":(None,dict(ref,upper=ref["upper"][-1:])),
             "device":(None,dict(dev,upper=dev["upper"][-3:],output=dev["output"][-3:]))}
    obs = spectral(local,basis,inset)
    g = gauge(row)
    guide = obs["s21"]/g
    back = obs["s11"]/g**2
    beam = edge_lengths(ref,inset)
    fields = ref["upper"][-3:,...,0].astype(complex)
    def norm(v):
        return np.sqrt(np.sum(abs(v)**2*beam,axis=(2,3,4)))
    drift = np.max(norm(np.diff(fields,axis=0))/norm(fields[1:]),axis=0)
    direct = dict(top=(ref["upper_x_edges_um"],ref["upper_y_edges_um"]),incident=fields[-1],
                  y=dev["port_y_edges_um"],z=dev["port_z_edges_um"],mode=basis,gauge=g)
    alt = project(direct,direct,dev["output"][-3:,:,:,0].astype(complex),inset)
    np.testing.assert_allclose(guide,alt,atol=1e-11,rtol=0)
    power_drift = np.max(abs(np.diff(abs(guide)**2,axis=0)),axis=0)
    phase_drift = np.max(abs(np.angle(guide[1:]*guide[:-1].conj())),axis=0)
    ok = np.asarray(row["temporal_aperture_power_qualified"]) & (drift<=.002) & (power_drift<=.003)
    anchor = np.asarray(row["phase_anchor_qualified"])
    phase = ok & anchor & (phase_drift<=.05) & (abs(guide[-1])>=.02)
    return dict(inset_um=inset, mode_power=obs["mode_power"][-1].tolist(),
                incident_power=obs["incident"][-1].tolist(), power=(abs(guide[-1])**2).tolist(),
                direct_check_error=float(np.max(abs(guide-alt))),
                guide_power_drift=power_drift.tolist(),guide_phase_drift_rad=phase_drift.tolist(),
                phase_anchor_qualified=anchor.tolist(),guide_time_phase_qualified=phase.tolist(),
                temporal_aperture_power_qualified=ok.tolist(),
                spectrum=dict(s21=as_complex(guide[-1]),s11=as_complex(back[-1]),
                              weak_return_time=return_window_status(back,drift)))


def vendor(power, reference, eligible):
    p = np.asarray(power)
    low,high = np.asarray(reference)*10**(np.array([[-.08],[.08]])/10)
    e = 100*(p-reference)
    worst = 100*np.maximum(abs(p-low),abs(p-high))
    return dict(error_pp=e.tolist(),nominal=(eligible & (abs(e)<=2)).tolist(),
                throughout=(eligible & (worst<=2)).tolist(),
                error_range_pp=(100*np.stack([p-high,p-low],axis=1)).tolist())


def replay(root):
    row,pair,basis = registered(root)
    spec = read(PROTOCOL)
    control = sensitivity(row,pair,basis,{})
    for k in ("s11","s21"):
        np.testing.assert_allclose(complex_history(control["spectrum"][k]),
                                   complex_history(row["spectrum"][k]),rtol=0,atol=1e-11)
    cases = []
    for axis,insets in spec["insets_um"].items():
        for delta in insets:
            v = sensitivity(row,pair,basis,{axis:delta})
            v["change"] = compare(row,v)
            v["vendor"] = vendor(v["power"],row["vendor_guide_power"],v["temporal_aperture_power_qualified"])
            cases.append(v)
            print(axis,delta,v["change"]["power_delta_pp"],flush=True)
    return dict(protocol_sha256=sha(PROTOCOL),spectrum_sha256=sha(root/"etch-z"/REFINED/"spectrum.json"),
                old_checks=row["aperture_cases"],wavelength_um=row["wavelength_um"],control=control,cases=cases)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    result=replay(args.root)
    with args.output.open("x") as f:
        json.dump(result,f,separators=(",",":"),allow_nan=False)
