"""Test geometric sensitivity of Jellison's inferred silicon k using synthetic ellipsometry."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, root

ROOT = Path(__file__).resolve().parents[1]
THICKNESS_NM = .77
ANGLE_DEG = 67.24


def ellipsometric_ratio(index, vacuum_nm, thickness_nm, angle_deg, boundary_solve=False):
    """Apply continuity of the tangential fields, exp(-i omega t), incident from air."""
    tangent = math.sin(math.radians(angle_deg))
    oxide = math.sqrt(1 + 2 * vacuum_nm**2 / (vacuum_nm**2 - 92.27**2))
    indices = (1., oxide, index)
    kz = tuple(cmath.sqrt(n*n - tangent*tangent) for n in indices)
    phase = cmath.exp(2j * math.pi * kz[1] * thickness_nm / vacuum_nm)
    coefficients = []
    for admittance in (kz, tuple(n*n/q for n,q in zip(indices,kz,strict=True))):
        a,b,c = admittance
        if boundary_solve:
            conditions = [[1., -1., -1., 0.],
                          [-a, -b, b, 0.],
                          [0., phase, 1/phase, -1.],
                          [0., b*phase, -b/phase, -c]]
            r = np.linalg.solve(conditions, [-1., -a, 0., 0.])[0]
        else:
            top, bottom = (a-b)/(a+b), (b-c)/(b+c)
            r = (top + bottom*phase**2) / (1 + top*bottom*phase**2)
        coefficients.append(r)
    # Reflected p-polarization has the opposite tangential unit vector.
    return -coefficients[1] / coefficients[0]


def recover(observed, seed, wavelength, depth, angle):
    def mismatch(pair):
        delta = ellipsometric_ratio(complex(*pair), wavelength, depth, angle) - observed
        return (delta.real, delta.imag)
    result = root(mismatch, [seed.real, seed.imag], tol=1e-11)
    value = complex(*result.x)
    # Some MINPACK versions report a stagnated iterate after already attaining machine precision.
    error = abs(ellipsometric_ratio(value, wavelength, depth, angle) - observed)
    if not np.isfinite(error) or error > 1e-10 or abs(value-seed) > .1:
        raise ValueError("The local two-parameter inversion failed its independent residual or branch check.")
    return value, error


def assess():
    data = ROOT/"docs/verification"
    inputs = ["material-fit-independent-silicon", "silicon-experimental-uncertainty",
              "silicon-oxide-sensitivity-protocol"]
    paths = [data/(n+".json") for n in inputs]
    tables, measured, _ = [json.loads(p.read_bytes()) for p in paths]
    indices = {round(w*1000): complex(n,k) for w,n,k in
               zip(tables["wavelength_um"],tables["n"],tables["k"],strict=True)}
    rows = []
    for bounds in measured["comparison"]["rows"]:
        wave = bounds["wavelength_nm"]
        seed = indices[wave]
        observed = ellipsometric_ratio(seed,wave,THICKNESS_NM,ANGLE_DEG,True)
        other = ellipsometric_ratio(seed,wave,THICKNESS_NM,ANGLE_DEG)
        if abs(other-observed) > 1e-11:
            raise ValueError("Boundary solve and Fresnel recursion disagree.")
        nominal, norm = recover(observed,seed,wave,THICKNESS_NM,ANGLE_DEG)
        if abs(nominal-seed) > 1e-9:
            raise ValueError("Published central index failed nominal recovery.")
        values = []
        for d in np.linspace(-.02,.02,9):
            for a in np.linspace(-.02,.02,9):
                idx, residual = recover(observed,seed,wave,THICKNESS_NM+d,ANGLE_DEG+a)
                values.append((float(d),float(a),idx,residual))
        mn, mx = min(values,key=lambda v:v[2].imag),max(values,key=lambda v:v[2].imag)
        corners = [v for v in values if np.isclose(abs(v[0]),.02) and np.isclose(abs(v[1]),.02)]
        if max(abs(min(v[2].imag for v in corners)-mn[2].imag),
               abs(max(v[2].imag for v in corners)-mx[2].imag)) > 1e-10:
            raise ValueError("The corner estimate misses the observed scan extrema.")
        targets = {"295K_central":bounds["schinke_k_from_alpha"],
                   "293_to_303K_upper":bounds["conditional_k_envelope_293_to_303K"][1]}
        depth_shifts = {}
        for name,target in targets.items():
            def residual_depth(d):
                return recover(observed,seed,wave,d,ANGLE_DEG)[0].imag-target
            shift = None
            # Search outward from the measured oxide; the local inversion is constrained
            # to the physical branch, and no far-away trial is needed for a nearby root.
            for distance in (.02, .04, .08, .16, .32, .64):
                lower, upper = THICKNESS_NM-distance, THICKNESS_NM+distance
                if residual_depth(lower) * residual_depth(upper) <= 0:
                    shift = brentq(residual_depth, lower, upper, xtol=1e-12) - THICKNESS_NM
                    break
            depth_shifts[name] = {"target_k":target, "required_change_nm":shift}
        rows.append(dict(wavelength_nm=wave, normalized_at_this_wavelength=wave==800,
                         published_index=[seed.real,seed.imag], synthetic_rho=[observed.real,observed.imag],
                         independent_formulation_difference=abs(other-observed),nominal_inverse_error=norm,
                         maximum_inverse_residual=max(v[3] for v in values),
                         scan_recovered_k_bounds=[mn[2].imag,mx[2].imag],
                         signed_extreme_offsets_nm_deg=[list(mn[:2]),list(mx[:2])],
                         conditional_schinke_k_bounds=bounds["conditional_k_envelope_293_to_303K"],
                         candidates_overlap=(mn[2].imag <= bounds["conditional_k_envelope_293_to_303K"][1]
                                             and mx[2].imag >= bounds["conditional_k_envelope_293_to_303K"][0]),
                         thickness_only_counterfactual=depth_shifts))
    return dict(schema="isophotonix-silicon-oxide-sensitivity-v1",
                provenance={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                samples_per_wavelength=81, result_type="Synthetic nonlinear ellipsometric sensitivity",
                measured_rho_available=False, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    result=assess()
    with args.output.open("x") as handle:
        json.dump(result,handle,indent=2,allow_nan=False)
        handle.write("\n")
