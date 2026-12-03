"""FDTDX colocated six-component detectors at physical scene coordinates."""
import numpy as np

from .guide_point_readout import COMPONENTS, complex_poynting, summarize_points


def probe_grid(point, layout):
    """Trilinear weights from FDTDX's native colocated (i,j,k+1/2) lattice."""
    shape = np.asarray(layout["shape"])
    dx = layout["dx_um"]
    xyz = np.asarray([point[axis + "_um"] for axis in "xyz"], dtype=float)
    grid = xyz / dx + shape / 2 - np.array([0, 0, .5])
    lo = np.floor(grid).astype(int)
    frac = grid - lo
    pml = layout["pml_cells"]
    if np.any(lo < pml) or np.any(lo + 1 >= shape - pml):
        raise ValueError("Move the complete probe interpolation block inside the nonabsorbing region.")
    factors = np.stack((1 - frac, frac), axis=1)
    weights = np.einsum("i,j,k->ijk", *factors)
    return xyz, tuple(map(int, lo)), weights


def detectors(fdtdx, config, layout):
    receivers, constraints = [], []
    for i, point in enumerate(config.get("sheet_probes_um", [])):
        _, lo, _ = probe_grid(point, layout)
        shared = dict(partial_grid_shape=(2, 2, 2), components=COMPONENTS, exact_interpolation=True,
                      reduce_volume=False, plot=False)
        history = fdtdx.FieldDetector(name=f"probe_history_{i}", **shared)
        phasor = fdtdx.PhasorDetector(name=f"probe_phasor_{i}", scaling_mode="continuous",
                    wave_characters=(fdtdx.WaveCharacter(wavelength=config["wavelength_um"] * 1e-6),), **shared)
        for detector in (history, phasor):
            receivers.append(detector)
            constraints.append(detector.set_grid_coordinates(axes=(0, 1, 2), sides=("-", "-", "-"), coordinates=lo))
    return receivers, constraints


def readout(config, layout, state, steps, step_seconds):
    points = config.get("sheet_probes_um", [])
    if not points:
        return {}, {}
    coords, histories, phasors = [], [], []
    for i, point in enumerate(points):
        xyz, _, weights = probe_grid(point, layout)
        history = np.asarray(state[f"probe_history_{i}"]["fields"])
        native = np.asarray(state[f"probe_phasor_{i}"]["phasor"])
        if history.shape != (steps, 6, 2, 2, 2) or native.shape != (1, 1, 6, 2, 2, 2):
            raise ValueError("FDTDX detector sample shapes disagree with the completed Maxwell evolution.")
        coords.append(xyz)
        histories.append(np.einsum("tcxyz,xyz->tc", history, weights))
        phasors.append(np.einsum("cxyz,xyz->c", native[0, 0], weights))
    coords = np.asarray(coords)
    fields = np.stack(histories, axis=1)
    phasors = np.asarray(phasors)
    time_seconds = np.arange(steps) * step_seconds
    frequency = 299792458. / (config["wavelength_um"] * 1e-6)
    offline = (2. / steps) * np.einsum("t,tpc->pc", np.exp(2j * np.pi * frequency * time_seconds), fields)
    time_fs = time_seconds * 1e15
    meta = summarize_points(coords, time_fs, fields, phasors, offline)
    meta.update(point_probe_samples=steps, point_probe_synchronized_samples=steps,
                point_probe_frequency_per_um=1. / config["wavelength_um"],
                point_probe_convention="FDTDX colocates six Yee components at (i,j,k+1/2) and averages adjacent H half-steps before observation. The requested physical coordinates interpolate the surrounding eight detector locations. Both source-frequency phasors use exp(+i omega n dt) and 2/N on the native detector clock n=0..N-1.")
    return dict(probe_xyz_um=coords, probe_synchronized_time_fs=time_fs, probe_synchronized_fields=fields,
                probe_native_dft=phasors, probe_offline_dft=offline, probe_spectral_poynting=complex_poynting(phasors)), meta
