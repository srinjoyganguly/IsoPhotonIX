"""Reduce verified rail checkpoints. No network data, phase tuning or extrapolation."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts.dispatch_rail_offset import RESOURCES
from scripts.measure_circuit_bloch import digest, phase_fit
from scripts.measure_rail_offset import Case, PROTOCOL, checked, registered

FEM = Path("docs/verification/hierarchy-port-dispersion.json")


def increment_frequency(e, dt):
    # For n equally spaced samples, phase increment j contributes j(n-j)
    # to the regression slope. Compute from signed complex products directly.
    j = np.arange(1, len(e))
    steps = np.angle(e[1:]*e[:-1].conj())
    return -np.average(steps, weights=j*(len(e)-j))/(2*np.pi*dt)


def observe(case, raw, gates):
    t, e = raw["time_um_c"], raw["signed_Ey"]
    if (not np.array_equal(t, np.arange(110, 196.25, .25))
            or e.shape != (len(t), 2 if case.uniform else 5)
            or not np.iscomplexobj(e) or not np.isfinite(e).all()
            or not np.all(np.max(np.abs(e[:, :2]), axis=0) > 0)):
        raise ValueError(f"Invalid signed probes or sample clock at {case.name}")
    windows = [(115, 150), (160, 195)]
    fits = [phase_fit(t, e[:, i], *w) for i in (0, 1) for w in windows]
    f = np.array([fit["frequency"] for fit in fits]).reshape(2, 2)
    near = e[(t >= 160) & (t <= 195)]
    late = f[0, 1]
    increment_error = abs(late-increment_frequency(near[:, 0], .25))
    valid = dict(
        window=np.max(abs(f[:, 0]-f[:, 1])) <= gates["late_frequency_window_difference_per_um"],
        probe=np.max(abs(f[0]-f[1])) <= gates["independent_probe_difference_per_um"],
        phase=all(r["rms_rad"] <= gates["phase_fit_rms_rad"] and r["max_sample_step_rad"] < .95*np.pi
                  for r in fits),
        envelope=all(r["envelope_ratio"] >= gates["min_window_amplitude_over_max"] for r in fits),
        finite=np.isfinite(f).all() and (f > 0).all(),
        increments=increment_error < 1e-11)
    metrics = dict(fits_per_um=f.tolist(), increment_error_per_um=increment_error,
                   max_rms_rad=max(r["rms_rad"] for r in fits),
                   max_step_rad=max(r["max_sample_step_rad"] for r in fits),
                   min_envelope_ratio=min(r["envelope_ratio"] for r in fits))
    if case.uniform:
        expected = np.arcsin(.5*np.sin(np.pi*case.k/case.mesh)/3.48)/(.5*np.pi/case.mesh)
        metrics["yee_error_per_um"] = abs(late-expected)
        valid["yee"] = metrics["yee_error_per_um"] <= gates["homogeneous_yee_error_per_um"]
    else:
        sections = [raw[key] for key in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")]
        if any(s.ndim != 2 or min(s.shape) < case.mesh or s.shape != sections[0].shape
               or not np.iscomplexobj(s) or not np.isfinite(s).all() for s in sections):
            raise ValueError(f"Invalid vector section at {case.name}")
        power = [np.sum(abs(s)**2) for s in sections[:3]]
        norm = np.linalg.norm
        fraction = power[1]/sum(power)
        even = norm(near[:, 1]-near[:, 2])/max(norm(near[:, 1]), norm(near[:, 2]))
        exterior = max(norm(near[:, i]) for i in (3, 4))/norm(near[:, 0])
        metrics.update(Ey_fraction=fraction, even_mismatch=even, exterior_ratio=exterior)
        valid.update(polarization=fraction >= gates["minimum_Ey_fraction_over_Ex_Ey_Ez_on_local_cross_section"],
                     symmetry=even <= gates["even_Ey_relative_asymmetry_at_y_plus_minus_0p125"],
                     confinement=exterior <= gates["exterior_Ey_to_center_amplitude_at_y_plus_minus_0p75_max"])
    return dict(**metrics, gates={key: bool(v) for key, v in valid.items()})


def invert(f, ks, wavelength, bound):
    target = 1/wavelength
    if not (np.all(np.diff(f) > 0) and f[0] < target < f[-1]):
        return dict(bracket=False, interpolation=None, index=None)
    n = np.polynomial.Polynomial.fit(f, ks, 2)(target)*wavelength
    chord = np.interp(target, [f[0], f[-1]], [ks[0], ks[-1]])*wavelength
    check = sum(k*np.prod([(target-f[j])/(f[i]-f[j]) for j in range(3) if j != i])
                for i, k in enumerate(ks))*wavelength
    if abs(check-n) > 1e-11:
        raise ValueError("Independent Lagrange inverse disagrees")
    return dict(bracket=True, index=n, chord=chord,
                interpolation=bool(abs(chord-n) <= bound))


def parity(indices, fem, spec, scale, limit):
    """Predict both domains from r32 original only. Keep all controls separate."""
    protocol = PROTOCOL.with_name("circuit-rail-parity-protocol.json")
    errors, rms = {}, {}
    for mesh in (36, 40):
        for domain in spec["transverse_um"]:
            key = f"{mesh}/{domain}"
            samples = {name: [] for name in ("parity", "same_offset", "FEM")}
            for q in spec["offsets_cells"]:
                target = indices[mesh, domain, q]
                for name, offset in (("parity", (q+mesh/8) % 1), ("same_offset", q), ("FEM", None)):
                    prediction = fem
                    if offset is not None:
                        source = indices[32, "original", offset]
                        if not source["eligible"]:
                            samples[name].append(None)
                            continue
                        prediction += (32/mesh)**2*(source["index"]-fem)
                    samples[name].append(scale*(prediction-target["index"]) if target["eligible"] else None)
            errors[key] = samples
            rms[key] = {name: None if None in v else float(np.sqrt(np.mean(np.square(v))))
                        for name, v in samples.items()}
    supported = all(None not in row.values() and row["parity"] < min(row["same_offset"], row["FEM"])
                    for key, row in rms.items() if key.startswith("36/"))
    passed = {key: {name: [None if x is None else bool(abs(x) <= limit) for x in values]
                    for name, values in row.items()} for key, row in errors.items()}
    return dict(protocol_sha256=digest(protocol), offset_order_cells=spec["offsets_cells"],
                prediction_minus_measured_rad=errors, rms_rad=rms, passed=passed,
                r36_improvement=supported,
                all_parity_pass=all(all(r["parity"]) for r in passed.values()))


def compare(rows, spec, parent):
    g, fixed = parent["gates"], parent["fixed"]
    ks, wavelength = fixed["k_cycles_per_um"], fixed["wavelength_um"]
    scale = 2*np.pi*spec["length_um"]/wavelength
    limit = g["travel_phase_error_at_19um_rad"]
    meshes, domains = spec["meshes_per_um"], list(spec["transverse_um"])
    offsets = spec["offsets_cells"]
    if digest(FEM) != "77eb10927c044f6bf542852dcdb244baf016754c6611405ef73874aa4e99ddd7":
        raise ValueError("Changed independent FEM control")
    ref = json.loads(FEM.read_bytes())
    fem = ref["independent_fem"]["fem-14-4.0"][ref["wavelength_um"].index(wavelength)]
    controls, indices, tests = {}, {}, {}

    def samples(cases):
        r = [rows[c] for c in cases]
        return [s["fits_per_um"][0][1] for s in r], all(all(s["gates"].values()) for s in r)

    for m in meshes:
        pair, valid = samples([Case(m, "uniform", 0, p, ks[1]) for p in (1, 2)])
        delta = abs(pair[1]-pair[0])
        good = bool(valid and delta <= g["one_vs_two_cell_center_frequency_per_um"])
        controls[m] = dict(repeat_delta_per_um=delta, passed=good)
        for d in domains:
            for q in offsets:
                f, valid = samples([Case(m, d, q, 1, k) for k in ks])
                entry = invert(f, ks, wavelength, g["index_linear_vs_quadratic_max"])
                entry.update(mesh=m, domain=d, offset_cells=q, sources_pass=valid,
                             eligible=bool(good and valid and entry["interpolation"]))
                if entry["eligible"]:
                    error = scale*(entry["index"]-fem)
                    entry.update(diagnostic_minus_FEM_rad=error, diagnostic_pass=bool(abs(error) <= limit))
                indices[m, d, q] = entry

    def test(name, keys, span=False):
        terms = [indices[key] for key in keys]
        if not all(v["eligible"] for v in terms):
            tests[name] = dict(delta_rad=None, passed=None)
            return
        n = [v["index"] for v in terms]
        phase = scale*(max(n)-min(n) if span else n[1]-n[0])
        tests[name] = dict(delta_rad=phase, passed=bool(abs(phase) <= limit))

    for m in meshes:
        for d in domains:
            test(f"range/{m}/{d}", [(m, d, q) for q in offsets], span=True)
            test(f"reflection/{m}/{d}", [(m, d, q) for q in (.25, .75)])
        for q in offsets:
            test(f"cladding/{m}/{q}", [(m, d, q) for d in domains])
    for a, b in zip(meshes, meshes[1:]):
        for d in domains:
            for q in offsets:
                test(f"mesh/{a}-{b}/{d}/{q}", [(m, d, q) for m in (a, b)])
    sensitivity = {}
    for d in domains:
        ranges = [tests[f"range/{m}/{d}"]["delta_rad"] for m in meshes]
        sensitivity[d] = None if None in ranges else sum(bool(p >= limit) for p in ranges) >= 2
    return dict(controls=controls, indices=list(indices.values()), comparisons=tests,
                stability_pass=all(t["passed"] is True for t in tests.values()),
                registration_sensitive=sensitivity, limit_rad=limit,
                diagnostic_FEM_index=fem, diagnostic_FEM_sha256=digest(FEM),
                secondary_parity=parity(indices, fem, spec, scale, limit),
                continuum_qualified=False, network_retested=False)


def reduce(root):
    spec, parent, cases = registered()
    if {d.name for d in root.iterdir()} != {c.name for c in cases}:
        raise ValueError("Expected exactly the registered stages")
    rows = {}
    for case in cases:
        folder = root/case.name
        stage = checked(folder, case, spec)
        with np.load(folder/"traces.npz") as raw:
            if len(raw["time_um_c"]) != stage["samples"]:
                raise ValueError("Recorded sample count differs")
            rows[case] = dict(**stage, **observe(case, raw, parent["gates"]))
    return dict(schema="isophotonix-circuit-rail-offset-result-v1", protocol_sha256=digest(PROTOCOL),
                resources_sha256=digest(RESOURCES),
                native={case.name: r for case, r in rows.items()}, **compare(rows, spec, parent))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = reduce(args.root)
    data = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False)
    with args.output.open("xb") as out:
        out.write(gzip.compress((data+"\n").encode(), mtime=0))
    result.pop("native")
    print(json.dumps(result, indent=2))
