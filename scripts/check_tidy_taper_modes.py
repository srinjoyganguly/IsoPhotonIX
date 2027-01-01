"""Measure the straight grating's smooth-taper phase against independently solved vertical guide modes."""
import argparse
import json
from pathlib import Path

import numpy as np

from backend.dataset_catalog import required_report_bytes
from scipy.optimize import root

from scripts import calibrate_finite_grating as grating
from scripts.grating_phase_matching import continuous_te
from scripts.qualify_fiber_apertures import ROOT, sha
from scripts.qualify_fiber_smooth_taper import FRACTIONS, WAVE, filled, lateral_index, make_vertical_stack, model, outward_factor, slab_index, temporal_k

VERIFY = ROOT / "docs/verification"


def matched_pole(mesh, epsilon, lower, upper, match_index, seed):
    """Match outgoing solutions in the silicon core, avoiding exponential growth across the 2 µm BOX."""
    step = 1 / mesh
    kt = temporal_k(step, WAVE)

    def mismatch(candidate):
        beta = kt * complex(*candidate)
        coefficients = 2 + step**2 * (beta**2 - kt**2 * epsilon)
        f_prev, f_next = outward_factor(beta, lower, step, kt), 1 + 0j
        for coefficient in coefficients[:match_index + 1]:
            f_prev, f_next = f_next, coefficient * f_next - f_prev
        g_next, g_prev = outward_factor(beta, upper, step, kt), 1 + 0j
        for coefficient in coefficients[:match_index:-1]:
            g_next, g_prev = g_prev, coefficient * g_prev - g_next
        scaled = (f_prev * g_next - f_next * g_prev) / (
            np.hypot(abs(f_prev), abs(f_next)) * np.hypot(abs(g_prev), abs(g_next)))
        return [scaled.real, scaled.imag]

    solution = root(mismatch, [seed, 1e-8], tol=1e-11)
    value = complex(*solution.x)
    if (not solution.success or np.linalg.norm(mismatch(solution.x)) > 1e-9
            or not 1.44 < value.real < np.sqrt(lower)):
        raise ValueError("Outgoing vertical core matching failed.")
    return value


def column(path):
    r = json.loads(required_report_bytes(path))
    m = r["settings"]
    mesh = m["resolution"]
    if r["actual_device"] != "cuda:0" or not r["passed"] or (m["geometry"], m["grating_domain"], m["grating_material_model"]) != ("tidy3d", "mirror-y", "direct-yee"):
        raise ValueError("Expected a measured direct-cell finite-width straight grating on the registered grid.")
    raw = path.parent / r.get("arrays_file", "arrays.npz")
    if sha(raw) != r["arrays_sha256"]:
        raise ValueError("The terminal mode archive has changed.")
    with np.load(raw) as f:
        band, = np.flatnonzero(f["dev_wavelength_um"] == WAVE)
        terminal = float(f["dev_mode_neff"][band].real)
    shape, _, axes = grating.grid(m)
    x, y, z = axes
    dx = 1 / mesh
    si, ox = m["n_si"] ** 2, m["n_oxide"] ** 2
    scalar_cover = np.where(z < -m["oxide_bottom"], si, np.where(z < m["oxide_top"], ox, 1))
    cover = (scalar_cover + np.r_[scalar_cover[0], scalar_cover[:-1]]) / 2
    z_ey = z - dx / 2
    vertical = cover + filled(z_ey, dx, 0, m["height"]) * (si - ox)
    native = grating.aligned(grating.material(m, False))
    grating.ansys.silicon_on_yee_grid(m, axes, native, grating.straight_silicon_coverage)
    checked = [grating.digest(a) for a in native]
    if checked != r["stages"]["device"]["electric_component_permittivity_sha256"]:
        raise ValueError("All three reconstructed device components must match the original acquisition.")
    ix = int(np.argmin(abs(x + m["taper"] / 2)))
    iy = shape[1] // 2
    error = float(np.max(abs(vertical - native[1, ix, iy])))
    if error > 2e-6:
        raise ValueError(f"Independent center-ridge vertical profile differs by {error}.")
    del native
    mask = (z_ey >= -m["oxide_bottom"] - .18) & (z_ey <= m["oxide_top"] + .42)
    section = np.ascontiguousarray(vertical[mask], dtype="<f8")
    match_index = int(np.argmin(abs(z_ey[mask] - m["height"]/2)))
    pole = matched_pole(mesh, section, si, 1., match_index, continuous_te(m, m["height"], WAVE))
    terminal_pred = lateral_index(pole.real, m["n_oxide"], m["guide_width"], mesh)
    return dict(mesh=mesh, native_archive=r["arrays_sha256"], component_hashes=checked,
                maximum_vertical_profile_error=error, slab_pole_real=pole.real, slab_pole_imag=pole.imag,
                native_terminal=terminal, reduced_terminal=terminal_pred, terminal_error=terminal_pred-terminal,
                m=m)


def integrate(section, count, fixed_width=False):
    m = section["m"]
    s = np.unique(np.round(np.r_[np.linspace(FRACTIONS[0], FRACTIONS[-1], count), FRACTIONS], 14))
    width = m["guide_width"] + (m["width"] - m["guide_width"]) * s
    if fixed_width:
        width[:] = m["guide_width"]
    n = np.array([lateral_index(section["slab_pole_real"], m["n_oxide"], w, section["mesh"]) for w in width])
    phase_steps = .5 * (n[1:] + n[:-1]) * (2*np.pi/WAVE) * m["taper"] * np.diff(s)
    return np.r_[np.cumsum(phase_steps[::-1])[::-1], 0][np.searchsorted(s, FRACTIONS)]


def compare(left, right, measured):
    if measured["archives"] != [left["native_archive"], right["native_archive"]]:
        raise ValueError("Measured centerline fields and model use different input grids.")
    coarse = integrate(right, 33) - integrate(left, 33)
    fine = integrate(right, 65) - integrate(left, 65)
    flat = integrate(right, 65, True) - integrate(left, 65, True)
    zero = integrate(left, 65) - integrate(left, 65)
    np.testing.assert_array_equal(zero, np.zeros_like(zero))
    quadrature_change = float(np.max(abs(fine - coarse)))
    terminal_ok = all(abs(s["terminal_error"]) <= .08 for s in (left, right))
    phase = measured["relative_to_wide_end_rad"]
    residual = [float(np.angle(np.exp(1j * (v-x)))) if x is not None and terminal_ok and quadrature_change <= .01 else None
                for v, x in zip(fine, phase, strict=True)]
    return dict(meshes=[left["mesh"],right["mesh"]], physical_x_um=measured["sampled_x_um"],
                predicted_rad=fine.tolist(), measured_centerline_rad=phase, residual_rad=residual,
                constant_width_rad=flat.tolist(), same_mesh_rad=zero.tolist(), terminal_qualified=terminal_ok,
                max_quadrature_change_rad=quadrature_change, within_point_one_rad=[None if v is None else abs(v) <= .10 for v in residual])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", nargs=3, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # Verify the normalized two-sided Wronskian implementation against the original
    # single-sided outgoing recurrence on the shorter, independently measured stack.
    ansys = model(22)
    epsilon, lower, upper = make_vertical_stack(ansys, 22, -12.)
    seed = continuous_te(ansys, ansys["height"], WAVE)
    previous = slab_index(22, epsilon.tobytes(), lower, upper, seed, WAVE)
    revised = matched_pole(22, epsilon, lower, upper, len(epsilon)//2, seed)
    pole_error = float(abs(previous - revised))
    if pole_error > 1e-9:
        raise ValueError("The outgoing transfer formulations disagree.")
    sections = [column(path) for path in args.receipts]
    if [s["mesh"] for s in sections] != [12,16,17]:
        raise ValueError("Expected the registered r12, r16 and r17 arrays.")
    early = json.loads((VERIFY / "finite-fiber-taper-fields.json").read_bytes())
    early = next(c for c in early["cases"] if c["geometry"] == "tidy3d" and c["meshes"] == [12,16])
    late = json.loads((VERIFY / "finite-fiber-tidy-finer.json").read_bytes())["taper_phase_control"]
    cases = [compare(sections[0],sections[1],early),compare(sections[1],sections[2],late)]
    record = dict(protocol_sha256=sha(VERIFY / "finite-fiber-tidy-taper-mode-protocol.json"), wavelength_um=WAVE,
                  outgoing_formulation_crosscheck_error=pole_error, vertical_sections=[{k:v for k,v in section.items() if k != "m"} for section in sections],
                  cases=cases, scope="Reduced local propagation through the smooth linear taper. These comparisons "
                  "do not alter the uncorrected native S parameters, or include scattering in the teeth.")
    with args.output.open("x") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")
