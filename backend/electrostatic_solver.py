"""Axis-aligned dielectric electrostatics between full-width parallel electrodes.

The y-z cross-section is invariant along x. SI charge, capacitance and energy
are therefore reported per metre of extrusion. Rectangles and coordinates use
micrometres; all electric and displacement fields are in SI units.
"""
from __future__ import annotations

from numbers import Integral, Real
from time import perf_counter
import math
import sys

import numpy as np

# CODATA 2022 value, used for the scale of all dimensional outputs.
EPSILON_0_F_PER_M = 8.8541878188e-12
MAX_CELLS = 262144
SCALAR_NAMES = {"width_um", "height_um", "bottom_V", "top_V", "background_epsilon_r"}
RECTANGLE_NAMES = {"y_min_um", "y_max_um", "z_min_um", "z_max_um", "epsilon_r"}


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number.")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be representable by a finite real number.") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite real number.")
    return number


def _dimension(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 2:
        raise ValueError(f"{name} must be an integer of at least two cells.")
    return int(value)


def _face_index(coordinate, start, step, count):
    index = (coordinate - start) / step
    if not math.isfinite(index) or index < -1e-9 or index > count + 1e-9:
        raise ValueError("A material rectangle extends outside the electrostatic domain.")
    nearest = round(index)
    if abs(index - nearest) > 1e-9:
        raise ValueError("Dielectric edges must lie on mesh faces. Refine the mesh to resolve this geometry.")
    return nearest


def _check_width(material):
    # A true singleton run is bounded by an interface or exterior face on both sides.
    jump = np.ones((material.shape[0], material.shape[1] + 1), dtype=bool)
    jump[:, 1:-1] = material[:, 1:] != material[:, :-1]
    if np.any(jump[:, :-1] & jump[:, 1:]):
        raise ValueError("A dielectric feature or background gap has fewer than two cells.")


def prepare_electrostatic(config):
    """Validate the geometry without SciPy; return the material grid and its physical parameters."""
    if not isinstance(config, dict) or set(config) != SCALAR_NAMES | {"ny", "nz", "rectangles"}:
        raise ValueError("Provide width_um, height_um, ny, nz, bottom_V, top_V, background_epsilon_r and rectangles.")
    values = {name: _number(config[name], name) for name in SCALAR_NAMES}
    width, height = values["width_um"], values["height_um"]
    background = values["background_epsilon_r"]
    if min(width, height, background) <= 0:
        raise ValueError("Width, height and background static relative permittivity must be positive.")
    bias = values["top_V"] - values["bottom_V"]
    if not math.isfinite(bias) or bias == 0:
        raise ValueError("Use finite, distinct bottom and top voltages to measure capacitance.")
    ny, nz = (_dimension(config[name], name) for name in ("ny", "nz"))
    if ny * nz > MAX_CELLS:
        raise ValueError(f"This CPU electrostatic solver accepts at most {MAX_CELLS} cells.")
    dy, dz = width / ny, height / nz
    if min(dy, dz) * 1e-6 <= 0:
        raise ValueError("The physical mesh spacing must be representable in metres.")
    if not isinstance(config["rectangles"], list):
        raise ValueError("rectangles must be a list of axis-aligned dielectric regions.")
    epsilon = np.full((nz, ny), background)
    assigned = np.zeros_like(epsilon, dtype=bool)
    for rectangle in config["rectangles"]:
        if not isinstance(rectangle, dict) or set(rectangle) != RECTANGLE_NAMES:
            raise ValueError("Each rectangle requires y_min_um, y_max_um, z_min_um, z_max_um and epsilon_r.")
        region = {name: _number(rectangle[name], name) for name in RECTANGLE_NAMES}
        if region["epsilon_r"] <= 0:
            raise ValueError("Every static relative permittivity must be positive.")
        y0, y1 = (_face_index(region[name], -width / 2, dy, ny) for name in ("y_min_um", "y_max_um"))
        z0, z1 = (_face_index(region[name], 0, dz, nz) for name in ("z_min_um", "z_max_um"))
        if min(y1 - y0, z1 - z0) < 2:
            raise ValueError("Each positive-area rectangle must span at least two cells on each axis.")
        iz, iy = slice(z0, z1), slice(y0, y1)
        if np.any(assigned[iz, iy]):
            raise ValueError("Dielectric rectangles may touch but cannot overlap.")
        epsilon[iz, iy] = region["epsilon_r"]
        assigned[iz, iy] = True
    _check_width(epsilon)
    _check_width(epsilon.T)
    return epsilon, values


def _harmonic(a, b):
    low, high = np.minimum(a, b), np.maximum(a, b)
    return low * (2 / (1 + low / high))


def _peak_rss_bytes():
    try:
        from resource import RUSAGE_SELF, getrusage
    except ImportError:
        return None
    peak = getrusage(RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def solve_electrostatic(config):
    """Return (JSON-compatible scalar receipt, arrays ordered [z, y])."""
    try:
        return _solve(config)
    except (FloatingPointError, OverflowError, ZeroDivisionError) as exc:
        raise ValueError("Electrostatic geometry, permittivity or voltage exceeds numerical range.") from exc


def _solve(config):
    started = perf_counter()
    epsilon, values = prepare_electrostatic(config)
    try:
        import scipy
        from scipy.sparse import diags
        from scipy.sparse.linalg import spsolve
    except ModuleNotFoundError as exc:
        raise RuntimeError("The local electrostatic CPU target requires a Python environment with SciPy.") from exc

    nz, ny = epsilon.shape
    width, height = values["width_um"], values["height_um"]
    dy_m, dz_m = 1e-6 * width / ny, 1e-6 * height / nz
    bottom, top = values["bottom_V"], values["top_V"]
    bias = top - bottom
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        # Conductances below omit the common vacuum permittivity and unit x length.
        gy = _harmonic(epsilon[:, :-1], epsilon[:, 1:]) * (dz_m / dy_m)
        gz = _harmonic(epsilon[:-1, :], epsilon[1:, :]) * (dy_m / dz_m)
        bottom_face = 2 * epsilon[0] * (dy_m / dz_m)
        top_face = 2 * epsilon[-1] * (dy_m / dz_m)
        diag = np.zeros_like(epsilon)
        diag[:, :-1] += gy
        diag[:, 1:] += gy
        diag[:-1] += gz
        diag[1:] += gz
        diag[0] += bottom_face
        diag[-1] += top_face
        lateral = np.zeros_like(epsilon)
        lateral[:, :-1] = -gy
        matrix = diags(
            [-gz.ravel(), lateral.ravel()[:-1], diag.ravel(), lateral.ravel()[:-1], -gz.ravel()],
            [-ny, -1, 0, 1, ny], shape=(ny*nz, ny*nz), format="csc",
        )
        # Solve in units of the applied bias so a common voltage shift has no numerical effect.
        rhs = np.zeros_like(epsilon)
        rhs[-1] = top_face
        linear_started = perf_counter()
        u = spsolve(matrix, rhs.ravel(), permc_spec="MMD_AT_PLUS_A", use_umfpack=False).reshape(nz, ny)
        linear_seconds = perf_counter() - linear_started
        if not np.isfinite(u).all() or u.min() < -1e-8 or u.max() > 1+1e-8:
            raise ValueError("The electrostatic solution failed the finite-potential maximum principle.")

        signed_y = np.zeros((nz, ny + 1))
        signed_z = np.empty((nz + 1, ny))
        signed_y[:, 1:-1] = -gy * np.diff(u, axis=1)
        signed_z[1:-1] = -gz * np.diff(u, axis=0)
        signed_z[0] = -bottom_face * u[0]
        signed_z[-1] = -top_face * (1 - u[-1])
        flux_scale = EPSILON_0_F_PER_M * bias
        dy_faces = flux_scale * signed_y / dz_m
        dz_faces = flux_scale * signed_z / dy_m
        ey = (dy_faces[:, 1:] + dy_faces[:, :-1]) / (2 * EPSILON_0_F_PER_M * epsilon)
        ez = (dz_faces[1:] + dz_faces[:-1]) / (2 * EPSILON_0_F_PER_M * epsilon)

        q_bottom = flux_scale * np.sum(signed_z[0])
        q_top = -flux_scale * np.sum(signed_z[-1])
        c_charge = (q_top - q_bottom) / (2 * bias)
        # Each interior or electrode half-cell edge is counted exactly once.
        c_energy = EPSILON_0_F_PER_M * (
            np.sum(gy * np.diff(u, axis=1)**2) + np.sum(gz * np.diff(u, axis=0)**2)
            + np.dot(bottom_face, u[0]**2) + np.dot(top_face, (1 - u[-1])**2)
        )
        energy = .5 * c_energy * bias * bias
        net_node = np.diff(signed_y, axis=1) + np.diff(signed_z, axis=0)
        scale = np.max(epsilon) * (dy_m/dz_m + dz_m/dy_m)
        arrays = {
            "y_um": -width/2 + (np.arange(ny)+.5) * (width/ny),
            "z_um": (np.arange(nz)+.5) * (height/nz),
            "potential_V": bottom + bias*u, "Ey_V_per_m": ey, "Ez_V_per_m": ez, "epsilon_r": epsilon,
            "Dy_faces_C_per_m2": dy_faces, "Dz_faces_C_per_m2": dz_faces,
        }
        scalars = (c_charge, c_energy, energy, q_top, q_bottom)
        if (not np.isfinite(scalars).all() or min(c_charge, c_energy, energy) <= 0
                or not all(np.isfinite(a).all() for a in arrays.values())):
            raise ValueError("Physical units, material contrast or bias exceed the numerical range.")
        summary = {
            "capacitance_F_per_m": float(c_charge), "capacitance_energy_F_per_m": float(c_energy),
            "bottom_charge_C_per_m": float(q_bottom), "top_charge_C_per_m": float(q_top),
            "energy_J_per_m": float(energy), "charge_imbalance_relative": float(abs(q_bottom+q_top)/max(abs(q_top),abs(q_bottom))),
            "capacitance_difference_relative": float(abs(c_charge-c_energy)/c_energy),
            "gauss_residual_relative": float(np.max(abs(net_node))/scale),
            "cell_residual_relative_to_local_diagonal": float(np.max(abs(net_node)/diag)),
            "max_cell_net_flux_C_per_m": float(abs(flux_scale)*np.max(abs(net_node))),
            "boundary_conditions": "Bottom/top perfect equipotentials, insulated left/right, invariant along x",
            "array_order": "z,y", "cells": int(ny*nz), "ny": ny, "nz": nz,
            "dy_um": width/ny, "dz_um": height/nz, "epsilon_0_F_per_m": EPSILON_0_F_PER_M,
            "backend": "SciPy SuperLU CPU", "numpy": np.__version__, "scipy": scipy.__version__,
            "linear_solve_seconds": linear_seconds, "wall_seconds": perf_counter()-started,
            "process_peak_rss_bytes": _peak_rss_bytes(),
        }
        conservative_errors = (
            summary["charge_imbalance_relative"], summary["capacitance_difference_relative"],
            summary["gauss_residual_relative"], summary["cell_residual_relative_to_local_diagonal"],
        )
        if max(conservative_errors) > 1e-8:
            raise ValueError("Electrostatic charge, energy or Gauss conservation failed; review material contrast and grid aspect ratio.")
    return summary, arrays
