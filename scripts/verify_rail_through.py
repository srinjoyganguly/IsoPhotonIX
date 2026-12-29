"""Test a matched analytical connector in the local compact solver, without a layout."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from backend import compact_network
from scripts.measure_conforming_rail import PLAN, digest
from scripts.split_rail import SPLIT

THROUGH = PLAN.with_name("circuit-rail-through-protocol.json")


def connector(waves, indices, label):
    ports = [dict(name=p, outward=d, profile_id="TE", reference_plane_um=0,
                  neff_real=indices, neff_imag=[0]*3) for p,d in (("L","-x"),("R","+x"))]
    model = dict(schema="isophotonix-compact-model", schema_version=1, name="Ideal through",
                 basis_id="TE", normalization="unit-modal-power", ports=ports,
                 wavelength_um=waves, valid_bin=[True]*3, phase_convention="exp(-iwt),forward-exp(+ibetaL)",
                 source=dict(kind="analytical", label=label, config_sha256=digest(THROUGH)),
                 s_real=[[[0,1],[1,0]]]*3, s_imag=[[[0,0],[0,0]]]*3)
    return dict(schema="isophotonix-circuit", schema_version=1, models={"ideal":model},
                instances=[dict(id=a,model="ideal") for a in ("A","B")],
                connections=[dict(a=["A","R"],b=["B","L"],length_um=19)],
                external_ports=[dict(name="in",endpoint=["A","L"]),dict(name="out",endpoint=["B","R"])])


def sweep(network):
    waves = np.array(network["models"]["ideal"]["wavelength_um"])
    n = np.array(network["models"]["ideal"]["ports"][0]["neff_real"])
    beta = 2*np.pi*n/waves
    if np.max(beta)*.19 >= np.pi:
        raise ValueError("Phase winding ambiguous")
    error, through = 0., []
    for length in np.linspace(0,19,101):
        network["connections"][0]["length_um"] = float(length)
        result = compact_network.solve_circuit(network)
        if (not all(result["valid_bin"]) or result["phase_valid"]!=[[[False,True],[True,False]]]*3
                or not all(r["passive"] and r["reciprocal"] for r in result["rows"])):
            raise ValueError("Through-line mask or qualification failed")
        s = np.array(result["s_real"])+1j*np.array(result["s_imag"])
        phase = beta*length
        analytic = (np.cos(phase)+1j*np.sin(phase))[:,None,None]*[[0,1],[1,0]]
        error = max(error,float(np.max(abs(s-analytic))))
        through.append(s[:,[0,1],[1,0]])
    steps = np.angle(np.array(through[1:])*np.conj(through[:-1]))
    actual = np.sum(steps,axis=0)
    closure = float(np.max(abs(actual-19*beta[:,None])))
    if not (error<=1e-12 and closure<=1e-10):
        raise ValueError("Phase algebra failed")
    return error,closure,actual


def verify():
    plan = json.loads(THROUGH.read_bytes())
    if digest(Path(compact_network.__file__)) != plan["worker_sha256"]:
        raise ValueError("Changed connector solver")
    reports, sources = [], []
    for name,protocol in (("conforming",PLAN),("split",SPLIT)):
        path = PLAN.with_name("circuit-rail-"+name+".json.gz")
        r = json.loads(gzip.decompress(path.read_bytes()))
        if (r["passed"] is not True or r["protocol"]!=digest(protocol) or r["failed_fields"]
                or r["tests"]["FEM"]!=[144,144] or len(r["bands"])!=6
                or name=="split" and r["tests"]["split_minus_moving"]!=[144,144]):
            raise ValueError("Both propagation matrices must pass")
        reports.append((name,r["bands"]))
        sources.append(digest(path))
    errors, closure, good, wrong = [], [], [], []
    for name,bands in reports:
        for width in (.5,.523):
            rows = sorted((r for r in bands if r["width"]==width),key=lambda r:r["wave"])
            waves = [r["wave"] for r in rows]
            if waves!=[1.5375,1.55,1.5525]:
                raise ValueError("Unexpected wavelengths")
            for i in range(24):
                layers, box, q = (40,56,72)[i//8], ("7x4","8x5")[i//4%2], (i%4)/4
                label = (f"Ideal line, {width} um, {name} N{layers}, box {box} um, z={q}/48 um, "
                         "index interpolated from three Bloch frequencies")
                network = connector(waves,[r["indices"][i] for r in rows],label)
                err,cl,actual = sweep(network)
                errors.append(err)
                closure.append(cl)
                for w,p in zip(waves,actual):
                    for r in bands:
                        if r["wave"]==w:
                            diff = p-2*np.pi*19*r["fem"][-1]/w
                            (good if r["width"]==width else wrong).extend(diff.tolist())
    if not (len(good)==len(wrong)==576 and max(map(abs,good))<=.12<min(map(abs,wrong))):
        raise ValueError("Unexpected reference or wrong-width decision")
    return network,dict(inputs=sources, protocol=digest(THROUGH), worker=digest(Path(__file__)),
                        curves=len(errors), max_s_error=max(errors), max_closure_rad=max(closure),
                        fem_pass=len(good), fem_range_rad=[min(good),max(good)],
                        wrong_width_fail=len(wrong), min_abs_wrong_width_rad=min(map(abs,wrong)))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("network", type=Path)
    p.add_argument("receipt", type=Path)
    a = p.parse_args()
    network, report = verify()
    for path,data in ((a.network,network),(a.receipt,report)):
        with path.open("x") as f:
            json.dump(data,f,allow_nan=False,indent=2)
            f.write("\n")
    print(report)
