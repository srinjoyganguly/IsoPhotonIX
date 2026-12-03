"""Measure fixed-k Maxwell eigenfrequencies in the circuit lead's transverse Yee cell."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def phase_fit(t, e, start, stop):
    mask = (t >= start) & (t <= stop)
    times = t[mask]
    values = e[mask]
    phase = np.unwrap(np.angle(values))
    slope, offset = np.polyfit(times, phase, 1)
    return dict(frequency=float(-slope / (2 * np.pi)),
                rms_rad=float(np.sqrt(np.mean((phase - slope * times - offset) ** 2))),
                envelope_ratio=float(np.min(abs(values)) / np.max(abs(values))),
                max_sample_step_rad=float(np.max(np.abs(np.diff(phase)))),
                samples=int(len(times)))


def native(output, mesh, periods, k, role, model_path, protocol_path, homogeneous_holdout=False, cpu=None):
    import meep as mp

    if cpu is not None:
        os.sched_setaffinity(0, {cpu})
    affinity = sorted(os.sched_getaffinity(0))
    model = json.loads(model_path.read_bytes())
    if (model["cell"][1:], model["height"], model["width"], model["core_index"],
        model["cladding_index"], model["pml_um"]) != ([7, 4], .25, .5, 3.48, 1.45, .75):
        raise ValueError("The original circuit cross-section or absorber changed.")
    mp.verbosity(0)
    started = time.monotonic()
    y = next(p["y"] for p in model["ports"] if p["name"] == "left_upper")
    y += (0.5 / mesh) if role == "shifted" else 0.
    vertical = role in ("vertical-baseline", "vertical-shifted")
    z = .5 / mesh if role == "vertical-shifted" else 0.
    sx = periods / mesh
    uniform = role == "homogeneous"
    if uniform:
        y = 0.
    transverse = (2/mesh, 2/mesh) if uniform else model["cell"][1:]
    size = mp.Vector3(sx, *transverse)
    pml = [] if uniform else [mp.PML(model["pml_um"], direction=a) for a in (mp.Y, mp.Z)]
    extent = model["straight_extent"]
    width, height = model["width"], model["height"]
    material = mp.Medium(index=model["core_index"])
    vertices = [mp.Vector3(x, y + rel * width/2, z - height/2)
                for x, rel in ((-extent,-1), (extent,-1), (extent,1), (-extent,1))]
    shape = [] if uniform else [mp.Prism(vertices, height=height, material=material)]
    if homogeneous_holdout and not uniform:
        raise ValueError("The independent pulse applies to homogeneous controls only.")
    pulse_frequency = k / model["core_index"] if homogeneous_holdout else 1/1.55
    pulse = mp.GaussianSource(pulse_frequency, fwidth=.085, cutoff=4)
    source_size = mp.Vector3(0, *transverse) if uniform else mp.Vector3()
    sim = mp.Simulation(dimensions=3, resolution=mesh, Courant=.5, cell_size=size,
                        k_point=mp.Vector3(k), ensure_periodicity=False, geometry=shape,
                        boundary_layers=pml, symmetries=[] if uniform or vertical else [mp.Mirror(mp.Z)],
                        default_material=material if uniform else mp.Medium(index=model["cladding_index"]),
                        sources=[mp.Source(pulse, component=mp.Ey, center=mp.Vector3(0,y,z), size=source_size)])
    offsets = np.array([0., .125, -.125, .75, -.75]) if not uniform else np.array([0., .25/mesh])
    points = [mp.Vector3(0, y + v, z) for v in offsets]
    ts, values = [], []
    def collect(s):
        if s.meep_time() >= 110:
            ts.append(s.meep_time())
            values.append([s.get_field_point(mp.Ey, p) for p in points])

    name = f"{role}-r{mesh}-x{periods}-k{k:.3f}"
    target = output / (name+".json")
    raw = output / (name+".npz")
    if target.exists() or raw.exists():
        raise FileExistsError(name)
    try:
        sim.run(mp.at_every(.25, collect), until=196.)
        t, ey = np.asarray(ts), np.asarray(values)
        fits = [[phase_fit(t, ey[:, i], *w) for w in ((115,150),(160,195))] for i in (0,1)]
        fs = np.array([[f["frequency"] for f in probes] for probes in fits])
        near = (t >= 160) & (t <= 195)
        if uniform:
            field_metrics = {}
            field_slice = {}
        else:
            center = mp.Vector3(0,y,z)
            cross_section = mp.Vector3(0,1.5,1.)
            field_slice = {key: np.asarray(sim.get_array(center=center, size=cross_section,
                                                          component=component, cmplx=True))
                           for key,component in (("Ex",mp.Ex),("Ey",mp.Ey),("Ez",mp.Ez))}
            local_power = {key: float(np.sum(abs(v)**2)) for key,v in field_slice.items()}
            even = np.linalg.norm(ey[near,1]-ey[near,2])/max(np.linalg.norm(ey[near,1]),np.linalg.norm(ey[near,2]))
            exterior = max(np.linalg.norm(ey[near,i])/np.linalg.norm(ey[near,0]) for i in (3,4))
            field_metrics = dict(Ey_fraction=local_power["Ey"]/sum(local_power.values()),
                                 even_mismatch=float(even), exterior_ratio=float(exterior))
        np.savez_compressed(raw, time_um_c=t, signed_Ey=ey, y_offsets_um=offsets, **field_slice)
        g = json.loads(protocol_path.read_text())["gates"]
        fine = fits[0][1]["frequency"]
        gates = dict(window=bool(np.max(np.abs(fs[:,1]-fs[:,0])) <= g["late_frequency_window_difference_per_um"]),
                     probe=bool(np.max(np.abs(fs[0]-fs[1])) <= g["independent_probe_difference_per_um"]),
                     phase=all(f["rms_rad"]<=g["phase_fit_rms_rad"] and f["max_sample_step_rad"]<np.pi*.95 for probe in fits for f in probe),
                     envelope=all(f["envelope_ratio"]>=g["min_window_amplitude_over_max"] for probe in fits for f in probe),
                     finite=bool(np.isfinite(ey).all() and np.isfinite(fs).all() and np.all(fs>0)))
        if field_metrics:
            gates.update(polarization=field_metrics["Ey_fraction"]>=g["minimum_Ey_fraction_over_Ex_Ey_Ez_on_local_cross_section"],
                         symmetry=field_metrics["even_mismatch"]<=g["even_Ey_relative_asymmetry_at_y_plus_minus_0p125"],
                         confinement=field_metrics["exterior_ratio"]<=g["exterior_Ey_to_center_amplitude_at_y_plus_minus_0p75_max"])
        info=dict(schema="isophotonix-circuit-bloch-native-frequency-v1",solver="Meep "+mp.__version__,target="CPU"+",".join(map(str,affinity)),
                  mesh=mesh,k_cycles_per_um=k,periods=periods,role=role,physical_cell_um=[sx,*transverse],
                  rail_y_um=y,rail_z_um=z,z_mirror=not (uniform or vertical),dt=float(sim.fields.dt),steps=int(sim.timestep()),samples=len(t),fits=fits,
                  field=field_metrics,late_frequency_per_um=fine,raw_sha256=digest(raw),protocol_sha256=digest(protocol_path),
                  model_sha256=digest(model_path),wall_seconds=time.monotonic()-started,gates=gates)
        info["excitation_per_um"] = pulse_frequency
        if vertical:
            info["vertical_protocol_sha256"] = digest(Path("docs/verification/circuit-bloch-vertical-protocol.json"))
        if homogeneous_holdout:
            info["holdout_sha256"] = digest(Path("docs/verification/circuit-bloch-homogeneous-holdout.json"))
        if uniform:
            expected=np.arcsin(.5*np.sin(np.pi*k/mesh)/model["core_index"])/(np.pi*sim.fields.dt)
            info["yee_expected_per_um"]=float(expected)
            gates["yee"]=bool(abs(fine-expected)<=g["homogeneous_yee_error_per_um"])
        target.write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")
        print(name, fine, field_metrics, gates, round(info["wall_seconds"],2), flush=True)
    finally:
        sim.reset_meep()


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("mesh",type=int,choices=(16,20,28))
    parser.add_argument("periods",type=int,choices=(1,2))
    parser.add_argument("k",type=float,choices=(1.64,1.675,1.71))
    parser.add_argument("role",choices=("homogeneous","nominal","shifted","vertical-baseline","vertical-shifted"))
    parser.add_argument("--model",type=Path,default=Path("examples/hierarchical-coupler/lead-model.json"))
    parser.add_argument("--protocol",type=Path,default=Path("docs/verification/circuit-bloch-cell-protocol.json"))
    parser.add_argument("--homogeneous-holdout",action="store_true")
    parser.add_argument("--cpu",type=int,default=None,help="Optional logical CPU for independent acquisition")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    native(args.output,args.mesh,args.periods,args.k,args.role,args.model,args.protocol,args.homogeneous_holdout,args.cpu)
