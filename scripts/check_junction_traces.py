"""Post hoc signed power audit of the lower-junction traces. No qualification decisions."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/verification"
PARENT = "b8c762c71c7e438b596916b39cbac2d42be12a3b7dd9ea076b6e8d0c1055e6c9"
WAVES = (1.55, 1.5500920771652973)
SITES = (-45, 0, 180, 225)
# These two additional cuts are just inside the open arms, tilted by two degrees.
CUTS = (*SITES, 2, 178)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def bound(path, pin):
    if digest(path) != pin:
        raise ValueError(f"Unregistered input {path.name}")
    return json.loads(gzip.decompress(path.read_bytes()))


def read(folder, record, role):
    stage, = (s for s in record["stages"] if s["role"] == role)
    m = record["mesh"]
    path = folder / f"r{m}-{role}.npz"
    if stage["mesh"] != m or digest(path) != stage["fields_sha256"]:
        raise ValueError(f"Unexpected native record {path.name}")
    with np.load(path) as f:
        theta = np.rad2deg(f["theta"])
        ix = [int(np.flatnonzero(abs(theta - a) < 1e-10).item()) for a in CUTS]
        fields = f["cuts"][:, ix]
        if not np.isfinite(fields).all():
            raise ValueError("Invalid signed samples")
        out = dict(t=f["time_um_c"], xyz=f["xyz_grid"][ix], fields=fields)
        if "straight" in role:
            out.update(ports=f["projections"][:, 0, 2:4, int(role == "reverse-straight")],
                       basis=np.concatenate([f[k][2, 1:] for k in ("basis_E_0", "basis_H_0")])
                       [:, f["ui"]][:, :, f["zi"]])
        return out


def product(x, y, mesh):
    """Integrated Eu Hz* − Ez Hu* with normal +theta. No phasor factor here."""
    return np.sum((x[..., 0, :, :] * y[..., 3, :, :].conj()
                   - x[..., 1, :, :] * y[..., 2, :, :].conj()).real, axis=(-2, -1)) / mesh**2


def decompose(junction, loaded, mesh):
    """Power is quadratic. Evaluate both mixed products independently."""
    delta = loaded - junction
    change = (product(loaded, loaded, mesh) - product(junction, junction, mesh)) / 2
    self_power = product(delta, delta, mesh) / 2
    cross = (product(junction, delta, mesh) + product(delta, junction, mesh)) / 2
    np.testing.assert_allclose(change, self_power + cross, atol=2e-15, rtol=2e-12)
    return np.stack((change, self_power, cross), axis=-1)


def project(fields, mode, mesh):
    """Reciprocal CCW and CW amplitudes from real traces before taking the DFT."""
    if np.max(abs(mode.imag)) > 1e-4 * np.max(abs(mode)):
        raise ValueError("Expected a real transverse mode")
    mode = mode.real
    power = product(mode, mode, mesh) / 2
    if not power > 0:
        raise ValueError("Nonpositive basis power")
    e = product(fields, mode, mesh)
    h = product(mode, fields, mesh)
    return np.stack((e + h, e - h), axis=-1) / (4 * np.sqrt(power))


def trace(signed, channels, support, outgoing):
    """Use every real sample inside each gate, with no taper or phase fitting."""
    total = support @ np.sum(channels**2, axis=1)
    abs_flux = support @ abs(signed)
    if np.any(total <= 0) or np.any(abs_flux <= 0):
        raise ValueError("Empty time diagnostic")
    inward = support @ (channels[:, 1 - outgoing]**2)
    contrary = np.maximum(0, (2 * outgoing - 1) * signed)
    return np.stack((inward / total, (support @ contrary) / abs_flux,
                     support @ (contrary > 0).astype(int)), axis=-1)


def share(amps, outgoing):
    powers = abs(amps)**2
    total = powers.sum(axis=-1)
    if not np.all(np.isfinite(total) & (total > 0)):
        raise ValueError("No finite projected power")
    return powers[:, 1 - outgoing] / total


def replay(t, ref, width, offset, wave):
    f = (wave - 1.55) / .03
    incident = (np.exp(2j * np.pi * ref["t"] / wave)
                @ ((1 - f) * ref["ports"][:, 0] + f * ref["ports"][:, 1]))
    if not abs(incident) > 0:
        raise ValueError("No incident spectrum")
    # Identical sample spacing on both clocks cancels in this quotient.
    ramp = np.clip((abs(offset) / width - .65) / .35, 0., 1.)
    return np.cos(.5 * np.pi * ramp)**2 * np.exp(2j * np.pi * t / wave) / incident


def compare(fields, coeff, windows, mesh):
    expected = np.array([w["net"] for w in windows])
    pairs = np.array([w["modal_ri"] for w in windows])
    net = product(fields, fields, mesh) / 2
    np.testing.assert_allclose(net, expected, rtol=1e-9, atol=1e-14)
    np.testing.assert_allclose(coeff, pairs[..., 0] + 1j * pairs[..., 1], rtol=1e-9, atol=1e-14)


def audit(case, raw, ref, loaded, mesh, windows):
    t = raw["t"]
    site = case["angle_deg"]
    outgoing = int(site in (180, 225))
    width, shift = np.asarray(windows).T[:, :, None]
    offset = t - (case["center_um_c"] + shift)
    support = abs(offset) <= width
    if np.any(offset[:, 0] > -width[:, 0]) or np.any(offset[:, -1] < width[:, 0]):
        raise ValueError("Truncated window")
    row = dict(mesh=mesh, launch=case["launch"], angle_deg=site, bands=[])
    for key in ("centre_clear", "flanks_clear", "isolated", "opposite_isolated"):
        row[key] = [p[key] for p in case["packets"]]

    def measure(record, angle, name):
        index = CUTS.index(angle)
        fields = record["fields"][:len(t), index].astype(float) - ref["fields"][:len(t), index]
        coeff = project(fields, ref["basis"], mesh)
        row[name] = trace(product(fields, fields, mesh), coeff, support, outgoing)
        return fields.reshape(len(t), -1), coeff

    field, coeff = measure(raw, site, "time")
    arm = None
    if site in (0, 180):
        arm = measure(raw, 2 if site == 0 else 178, "arm_time")[1]
    if loaded is not None:
        row["loaded_isolated"] = [p["loaded"]["isolated"] for p in case["packets"]]
        actual, expected = measure(loaded, site, "loaded_time")
    shape = (len(windows), *ref["basis"].shape)
    for wave, band in zip(WAVES, case["bands"], strict=True):
        if wave != band["wave_um"]:
            raise ValueError("Changed frequency")
        weights = replay(t, ref, width, offset, wave)
        prior = band["windows"]
        junction = (weights @ field).reshape(shape)
        amps = weights @ coeff
        compare(junction, amps, prior, mesh)
        entry = dict(joint_pass=[w["joint_pass"] for w in prior],
                     eligible=[w["eligible"] for w in prior],
                     incoming=share(amps, outgoing))
        if arm is not None:
            entry["arm_incoming"] = share(weights @ arm, outgoing)
        if loaded is not None:
            before = [w["loaded"] for w in prior]
            truth = (weights @ actual).reshape(shape)
            modes = weights @ expected
            compare(truth, modes, before, mesh)
            entry.update(loaded_numerical_pass=[w["numerical_pass"] for w in before],
                         loaded_incoming=share(modes, outgoing),
                         difference=np.column_stack((decompose(junction, truth, mesh), abs(modes - amps)**2)))
        row["bands"].append(entry)
    return row


def analyze(data):
    parent = bound(DOC / "ring-junction.json.gz", PARENT)
    full = bound(data / "ring-junction/full.json.gz", parent["full_precision_sha256"])
    old = bound(DOC / "bend-isolation.json.gz", parent["prior_sha256"])
    windows = full["original_then_short_halfwidth_offset_um_c"]
    rows = []
    for m, current, prior in zip((24, 28), full["records"], old["records"], strict=True):
        if current["mesh"] != m or prior["mesh"] != m:
            raise ValueError("Wrong mesh order")
        for reverse in (False, True):
            raw = read(data / "ring-junction", current, "reverse" if reverse else "forward")
            if reverse:
                ref = read(data / "ring-junction", current, "reverse-straight")
                loaded = None
            else:
                ref = read(data / "ring-leakage", prior, "straight")
                loaded = read(data / "ring-leakage", prior, "loaded")
            for stage in (ref,) if reverse else (ref, loaded):
                np.testing.assert_array_equal(stage["xyz"], raw["xyz"])
                np.testing.assert_array_equal(stage["t"][:len(raw["t"])], raw["t"])
            for site in SITES:
                launch = "-x" if reverse else "+x"
                case, = (p for p in current["passages"] if p["launch"] == launch and p["angle_deg"] == site)
                rows.append(audit(case, raw, ref, loaded, m, windows))
    count = len(rows) * len(windows) * len(WAVES)
    if count != 576:
        raise ValueError("Incomplete independent replay")
    return dict(schema="isophotonix.junction-traces.v1", implementation_sha256=digest(__file__),
                parent_commit="fe82b0a16ada6689e8bf52add7c1eacefe83de90", parent_sha256=PARENT,
                parent_full_sha256=parent["full_precision_sha256"], bend_sha256=parent["prior_sha256"],
                scope="Post hoc. No qualifying authority. Parent masks retained, joint_pass null means "
                      "ineligible. Values shown for failed and ineligible gates. Positive CCW, outgoing "
                      "CCW at -45 and east, CW at west and 225. Same straight subtraction throughout.",
                check="All central signed fluxes and both complex modal amplitudes match the full parent "
                      "with relative tolerance 1e-9 and absolute tolerance 1e-14.",
                windows_halfwidth_offset_um_c=windows, wavelengths_um=WAVES, checked_junction_fluxes=count,
                checked_loaded_fluxes=count // 2,
                time="Rectangular gate, one row per window. Opposite straight-mode squared trace share, "
                     "opposite signed-flux magnitude / summed absolute flux, count of opposite samples. "
                     "Each sign uses instantaneous aperture-integrated Eu Hz - Ez Hu.",
                arm_time="Same clock at +2 east and 178 west, near the seam. No E/H port at the distant CPML. "
                         "Opposite energy includes projection mismatch. No bend floor removed.",
                bands="One per wavelength. Incoming is opposite projected power share on the parent Tukey "
                      "gate. Differences use signed incident-normalized power with D = loaded - junction. "
                      "No unique modal, radiation or reflection attribution.",
                difference_columns=["P_loaded - P_junction", "P_D", "interference", "D_CCW_power", "D_CW_power"],
                precision="Diagnostic arrays rounded to 7 significant digits after checks", cases=rows)


def encode(report):
    def rounded(x):
        if not isinstance(x, np.ndarray):
            raise TypeError(type(x))
        return np.array([float(format(v, ".7g")) for v in x.flat]).reshape(x.shape).tolist()
    text = json.dumps(report, default=rounded, separators=(",", ":"), allow_nan=False)
    return gzip.compress(text.encode(), mtime=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "datasets")
    p.add_argument("--output", type=Path, default=DOC / "ring-junction-traces.json.gz")
    args = p.parse_args()
    result = encode(analyze(args.data))
    if args.output.exists():
        if args.output.read_bytes() != result:
            raise ValueError("Existing report differs")
    else:
        with args.output.open("xb") as f:
            f.write(result)
    print("Checked 576 open and 288 loaded signed fluxes and reciprocal pairs.", len(result), "bytes")
