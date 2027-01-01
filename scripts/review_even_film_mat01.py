"""Cross-check raw monitors, time integrals and ordinary CLI film results."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from scripts import even_film_mat01 as e
from scripts import score_point_film_mat01 as score
p, f, m = e.p, e.f, e.t.m


def factor(frequency, r):
    return 1 - 4*np.sin(np.pi*frequency/(2*r))**2


def endpoint(r, steps, frequency, last, following):
    angle = np.pi*frequency/r
    return np.exp(1j*angle*steps)*(following-np.exp(1j*angle)*last)/(2*r*np.sqrt(2*np.pi))


def stats(error):
    if not np.isfinite(error).all():
        raise ValueError("Nonfinite disagreement")
    return [int(np.sum(error <= 1e-10)), int(error.size), float(error.max())]


def vacuum(folder, ends):
    data = np.load(folder/"domain.npy")
    np.testing.assert_array_equal(data[:, 0], np.repeat(np.arange(16, 321), 2))
    np.testing.assert_array_equal(data[:, 1], np.tile([-1.5, 1.5], 305))
    result = {}
    for parity in (0, 1):
        rows = data[data[:, 0].real % 2 == parity]
        direct, point, span = rows[:, 3:].T
        record = dict(point=stats(abs(point/direct-1)), span=stats(abs(span/direct-1)),
                      zero_points=int(np.sum(point == 0)))
        if not parity:
            r = rows[:, 0].real
            gain = factor(.97, r)
            adj = endpoint(r, 56*r, .97, ends[:, 2], ends[:, 3])
            np.testing.assert_array_equal(ends[:, :2], 0)
            for label, values in (("point", point), ("span", span)):
                error = abs(values/gain/direct-1)
                term = abs((values-adj)/gain/direct-1)
                record[label+"_sinusoid"] = stats(error)
                record[label+"_finite"] = stats(term)
                record[label+"_planes"] = [stats(term[i::2]) for i in range(2)]
        result[("even", "odd")[parity]] = record
    return result


def broadband(root, direct):
    _, spec = m.inputs(root/"refinement", 45)
    wave = spec["wave"]
    with np.load(root/"monitor/r320-0/traces.npz") as file:
        observed = file["point"][..., 0]
    gain = factor(1/wave, 320)
    scaled = observed/gain
    target = m.p.observable(spec["exact"])
    amps = [m.ratios(wave, fields[:, 1]) for fields in (direct, observed, scaled)]
    decisions = [abs(m.p.observable(a)-target) < .002 for a in amps]
    return dict(raw=abs(observed-direct).max()/abs(direct).max(),
                scaled=abs(scaled-direct).max()/abs(direct).max(),
                ratios=[abs(v-amps[0]).max() for v in amps[1:]],
                within=[test.sum() for test in decisions],
                mismatches=[np.sum(test != decisions[0]) for test in decisions[1:]])


def cli(folder, r):
    from isophotonix.materials import read_film_result
    path = folder/f"after-{r}"
    out = read_film_result(path)
    meta = out["metadata"]
    if (out != json.loads(path.with_suffix(".json").read_bytes()) or meta["device"] != "cpu"
            or meta["solver"] != "Meep" or meta["monitors_z_um"] != [-1.5, 1.5]
            or meta["resolution"] != r or meta["dft_span_um"] != (2/r if r % 2 else 0.)
            or meta["dft_plane_sampling"] != ("span-centre" if r % 2 else "point")):
        raise ValueError("Unexpected result")
    rec = dict(sha=f.sha(path/"arrays.npz"), valid=sum(out["valid_bin"]), drift=max(out["dft_drift"]))
    if "heat_flow" in out:
        heat = out["heat_flow"]
        rec.update({k: heat[k] for k in ("qualified", "reasons", "integrated_absorptance",
                    "flux_absorptance", "heat_balance_w_m2")})
        if r == 192:
            rec["reference_only"] = heat["integrated_absorptance"]*factor(1/heat["wavelength_um"], r)**2
        return rec
    if r == 320 and rec["sha"] != m.p.plan()["reference"]:
        raise ValueError("Unchanged even acquisition expected")
    src = folder/f"time{r}-0/live.npz" if r % 2 else folder/"r320-0/traces.npz"
    with np.load(path/"arrays.npz") as arrays, np.load(src) as trace:
        expected = trace["span"][..., trace["span"].shape[-1]//2] if r % 2 else trace["point"][..., 0]
        names = ("reference", "film")
        stage = np.array([[arrays[f"{s}_dft_{w}"] for w in ("mid", "final")] for s in names])
        power = np.array([arrays[f"{s}_flux"] for s in names])
        rec.update(field=abs(stage-expected).max()/abs(expected).max(),
                   flux=abs(power-trace["power"]).max())
        if r % 2:
            rec["live"] = abs(stage-trace["integral"]).max()/abs(trace["integral"]).max()
    return rec


def continuum(w, material):
    # Solve for reflected, two internal and transmitted waves by continuity of E, H.
    u = 1/w
    n = np.sqrt(material["epsilon_inf"] + sum(
        v["delta_epsilon"]*v["resonance_per_um"]**2 /
        (v["resonance_per_um"]**2-u*u-1j*u*v["gamma_per_um"]) for v in material["poles"]))
    z = np.exp(2j*np.pi*.224*n/w)
    matrix = np.array([[1,-1,-1,0], [-1,-n,n,0], [0,z,1/z,-1], [0,n*z,-n/z,-1]])
    return np.linalg.solve(matrix, [-1,-1,0,0])[[0, 3]]


def transfer(root, summary):
    exact_error = yee_error = count = tests = wrong = 0
    for temp in m.p.TEMPERATURES:
        cfg, series = m.inputs(root/"refinement", temp)
        wave, model = series["wave"], cfg["material"]
        exact = np.array([continuum(w, model) for w in wave]).T
        exact_error = max(exact_error, abs(exact-series["exact"]).max())
        records = [v for v in summary["cases"] if v["temp"] == temp]
        for r, predicted in zip(series["steps"], series["prediction"]):
            other = np.array([p.s.amplitudes(w, model, int(r), 0.) for w in wave]).T
            yee_error = max(yee_error, abs(other-predicted).max())
            count += 1
        for row in records:
            r, j = row["r"], row["j"]
            if r % 2:
                with np.load(root/f"monitor/time{r}-{j}/live.npz") as data:
                    field = data["integral"][:, 1]
            else:
                field = score.original(root, temp, r, j)[1]["late"]
            ref, dev = field
            k = 2*np.pi/wave
            shift = j/(4*r)
            obs = np.array([(dev[0]-ref[0])/ref[0]*np.exp(-2j*k*(1.5-.112+shift)),
                            dev[1]/ref[1]*np.exp(1j*k*.224)])
            forecast = np.array([p.s.amplitudes(w, model, r, j/4) for w in wave]).T
            target = m.p.observable(exact)
            residual = abs(m.p.observable(obs)-target)
            prior = row.get("repeat", row["raw"])
            np.testing.assert_allclose(residual.max(1), prior["maximum"], rtol=0, atol=1e-11)
            np.testing.assert_array_equal((residual < .002).sum(1), prior["within"])
            wrong += np.sum((residual < .002) != (abs(m.p.observable(forecast)-target) < .002))
            tests += residual.size
    return dict(grids=count, continuum=exact_error, yee=yee_error, decisions=tests, disagreements=wrong)


def review(root):
    folder = root/"monitor"
    src = folder/"even-control.npz"
    manifest = dict(e.pins(folder), sha=f.sha(src), plan=e.PIN, script=f.sha(e.__file__))
    if json.loads((folder/"even-control.json").read_bytes()) != manifest:
        raise ValueError("Different even acquisition")
    summary = p.PLAN.with_name("point-film-mat01.json.gz")
    previous = json.loads(gzip.decompress(summary.read_bytes()))
    current = json.loads(json.dumps(score.review(root), allow_nan=False, default=lambda x:x.tolist()))
    if previous != current:
        raise ValueError("Original odd controls changed")
    with np.load(src) as data:
        return dict(script=f.sha(__file__), acquisition=manifest, summary=f.sha(summary),
                    vacuum=vacuum(folder, data["ends"]), device=broadband(root, data["direct"]),
                    app={r:cli(folder,r) for r in (149,319,320,191,192)}, transfer=transfer(root, current))


if __name__ == "__main__":
    record = review(Path(sys.argv[1]))
    with Path(sys.argv[2]).open("x") as out:
        json.dump(record, out, default=lambda x:x.tolist(), allow_nan=False, separators=(",", ":"))
        out.write("\n")
