"""Time-gated round trips on the six loaded rings. Keep native complex planes."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq

from scripts.angular01 import axis, check, digest
from scripts.free_bend01 import Pulse, W0, arc
from scripts.loaded_ring_x_spectra import spectra
from scripts.ring_between01 import PINS

PLAN = "6718acbaa86f5c765555c76964979992811730b0b2d39088f8e65d87e909488a"
GRID = np.arange(29800, 32201) / 20000
GATES = [(h, d) for h in (21, 23, 25) for d in (-1, 0, 1)]
PROBES = {24: [[216,131,42],[142,205,42]], 28: [[253,153,48],[166,240,48]]}


def load(data, r, pos):
    folder = (data / "ring-grid-z" / str(r), data / "ring-quarter01" / str(r),
              axis.checked_parent(data, r))[pos]
    name = "ring-quarter01" if pos == 1 else "ring-grid-z-result"
    report = axis.EV / (name + ".json.gz")
    check(digest(report) == PINS[name], "parent")
    row = json.loads(gzip.decompress(report.read_bytes()))["meshes"][str(r)]
    peaks = row[("zero", "quarter", "half")[pos]]["peaks"]
    waves = np.array([x["wavelength_um"] for x in peaks])
    # The peak may move with truncation. Use each recorded position in its own window.
    history = np.array([p["window_peak_um"] for p in peaks]).T
    np.testing.assert_array_equal(history[-1], waves)
    signals, meta = [], []
    for role, port, side, duration in (("bottom-reference", 0, 0, 150), ("plus-half", 2, 1, 3200)):
        m, path = axis.read(folder, axis.key(r, role))
        meta.append(m)
        if pos != 2:
            check(m["arrays_sha256"] == row["audit"]["timing"][role]["field_sha256"], "acquisition")
        g = m["config"]["geometry"]
        check((g["resolution"], g["vertical_center_shift_cells"], m["config"]["duration_um_c"],
               g["ring_x_shift_cells"]) == (r, pos/4, duration, side/2), "placement")
        with np.load(path, allow_pickle=False) as f:
            t = f["time_um_c"]
            dt = m["native"]["time_step_um_c"]
            stride = int(.20/dt)
            check(m["native"]["time_steps"] == stride*len(t), "duration")
            np.testing.assert_allclose(t, np.arange(1,len(t)+1)*stride*dt, rtol=0, atol=1e-12)
            np.testing.assert_array_equal(f.get("projection_wavelengths_um", arc.BASIS), arc.BASIS)
            raw = spectra(f, history.ravel())[:, :, port, side].reshape(3,3,3)
            z = raw[np.arange(3), np.arange(3)]
            field = f["projections"][:, port, :, side].astype(float)
            # Independent summation and interpolation at all full-window targets.
            full = Pulse(t, field, 0, None)
            np.testing.assert_allclose(z[-1], [full.scalar(w, True)[0] for w in waves], atol=1e-11, rtol=1e-11)
            signals.append(z)
            if side:
                np.testing.assert_array_equal(f["probe_xyz_grid"][[0,2]], PROBES[r])
                hz = f["ring_Hz"][:, [0,2]].astype(float)
    a, b = meta
    check(all(a[k] == b[k] for k in ("source_and_offsets_sha256", "basis_sha256",
          "frozen_sources_sha256", "certificate_sha256", "native_port_planes_x_um"))
          and a["native"]["time_step_um_c"] == b["native"]["time_step_um_c"]
          and dict(a["config"]["geometry"], ring_x_shift_cells=.5) == g, "matched controls")
    inc, drop = signals
    ratio = drop / inc
    np.testing.assert_allclose(abs(ratio)**2, np.array([p["window_peak_power"] for p in peaks]).T,
                               atol=1e-10, rtol=0)
    np.testing.assert_allclose(abs(ratio[-1])**2, [p["drop_power"] for p in peaks], atol=1e-10, rtol=0)
    channels = [(126, field)] + [(c, np.repeat(v[:, None], 5, axis=1))
                                  for c, v in zip((87,109), hz.T, strict=True)]
    return t, channels, waves, inc[-1], ratio[-1], [p["qualified"] for p in peaks]


def evaluate(pulses, w):
    z, eligible = zip(*(p.scalar(w, True) for p in pulses), strict=True)
    return np.array(z), sum((1<<i)*int(ok) for i, ok in enumerate(eligible))


def crossings(pulses, q, pair):
    delta = np.angle(q[1:]*q[:-1].conj())
    good = bool(np.all((-np.pi/4 < delta) & (delta < 0)))
    roots = []
    for k in np.flatnonzero((q.imag[:-1] >= 0) != (q.imag[1:] >= 0)):
        if q[k].real < 0 and q[k+1].real < 0 and good:
            continue
        def residual(w):
            return (pulses[pair+1].scalar(w)[0]/pulses[pair].scalar(w)[0]).imag
        w = brentq(residual, GRID[k], GRID[k+1], xtol=1e-14)
        values, isolated = evaluate(pulses, w)
        z = values[pair+1]/values[pair]
        if z.real <= 0:
            continue
        valid = good and isolated == 7 and abs(np.angle(z)) <= 1e-8 and 0 < abs(z) < 1
        roots.append([w*1000, float(abs(z)), float(np.angle(z)), isolated, bool(valid)])
    i = int(np.argmin([abs(x[0]-1000*W0) for x in roots])) if roots else -1
    return [float(min(delta)), float(max(delta)), len(roots),
            roots[i-1:i+2] if 0 < i < len(roots)-1 else []]


def ri(z):
    return np.stack([z.real,z.imag], axis=-1).tolist()


def measure(t, channels, waves, inc, full, eligible):
    out = dict(waves_nm=(waves*1000).tolist(), eligible=eligible, full=ri(full), packets=[], roots=[])
    for center, field in channels:
        channel = []
        for gate in GATES:
            pulses = [Pulse(t, field, center+89*i, gate) for i in range(3)]
            scan = np.array([np.concatenate([p.spectrum(w) for w in np.array_split(GRID, 12)]) for p in pulses])
            check(np.isfinite(scan).all() and np.min(abs(scan))>1e-10, "unresolved scan")
            channel.append([crossings(pulses, scan[i+1]/scan[i], i) for i in range(2)])
            if center == 126:
                out["packets"].append([[ri(z/s), isolated] for s,w in zip(inc,waves,strict=True)
                                       for z,isolated in [evaluate(pulses,w)]])
        out["roots"].append(channel)
    return out


def errors(row, channel):
    for gates in row["roots"][channel]:
        for k, (wave, ok) in enumerate(zip(row["waves_nm"], row["eligible"], strict=True)):
            def one(scan):
                if not scan[-1]:
                    return np.nan, False
                root = scan[-1][k]
                return root[0]-wave, ok and root[-1]
            (x, a), (y, b) = map(one, gates)
            yield [(x,a), (y,b), (y-x,a and b)]


def reconstruction(row):
    for packets in row["packets"]:
        for (data, bits), measured, ok in zip(packets, row["full"], row["eligible"], strict=True):
            a, b, c = (complex(*z) for z in data)
            full = complex(*measured)
            q = b/a
            stable = 0 < abs(q) < 1
            good = ok and bits == 7 and stable
            guess = a/(1-q) if q != 1 else complex(np.nan)
            yield [(abs(c-b*q),good), (abs(guess)**2-abs(full)**2,good),
                   (np.angle(guess*full.conjugate()),good and min(abs(guess),abs(full)) >= .02)]


def counts(rows, limits):
    values = np.array(rows, float)
    passes = abs(values[:,:,0]) <= limits
    admitted = values[:,:,1].astype(bool)
    return np.stack([(passes & admitted).sum(0), admitted.sum(0), passes.sum(0)],axis=-1).tolist()


def summary(raw):
    out = {name: counts([e for x in raw.values() for e in errors(x,i)], .30)
           for i,name in enumerate(("drop","east","top"))}
    out["reconstruction"] = counts([e for x in raw.values() for e in reconstruction(x)], [.005,.02,.10])
    return out


def main(root, dest):
    check(digest(axis.EV/"turn01.md") == PLAN, "plan")
    raw = {}
    for r in (24,28):
        for j in range(3):
            key = f"{r}-{j}"
            raw[key] = measure(*load(root,r,j))
            print(key, summary({key:raw[key]}),flush=True)
    result = dict(plan=PLAN, code=digest(Path(__file__)), raw=raw, scores=summary(raw))
    encoded = json.dumps(result, allow_nan=False, separators=(",",":")).encode()
    with dest.open("xb") as f:
        f.write(gzip.compress(encoded, mtime=0))
    print(result["scores"])


if __name__ == "__main__":
    main(*map(Path,sys.argv[1:]))
