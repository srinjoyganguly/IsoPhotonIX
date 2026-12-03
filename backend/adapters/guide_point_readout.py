"""Compact signed-field previews and a common independent DFT comparison."""
import numpy as np


COMPONENTS = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")


def complex_poynting(phasors):
    """One half E cross conjugate(H), in the recorded solver field normalization."""
    values = np.asarray(phasors)
    if values.ndim != 2 or values.shape[1] != 6 or not np.isfinite(values).all():
        raise ValueError("Expected six finite complex field components at each receiver.")
    return .5 * np.cross(values[:, :3], values[:, 3:].conj())


def summarize_points(coords, times_fs, fields, native, offline):
    if fields.shape != (len(times_fs), len(coords), len(COMPONENTS)):
        raise ValueError("Signed field history must contain every time, point and component.")
    if native.shape != (len(coords), 6) or offline.shape != native.shape:
        raise ValueError("Expected a complex phasor for each observed field component.")
    if not all(np.isfinite(a).all() for a in (coords, times_fs, fields, native, offline)):
        raise ValueError("Nonfinite measured point field or native clock.")
    bins = np.array_split(np.arange(len(times_fs)), min(len(times_fs), 240))
    preview = np.asarray([[np.min(fields[b].real, axis=0), np.max(fields[b].real, axis=0)] for b in bins])
    flow = complex_poynting(native)
    comparison_flow = complex_poynting(offline)
    rows = []
    for i, point in enumerate(coords):
        norm = np.linalg.norm(native[i])
        amplitudes = np.abs(native[i])
        resolved = amplitudes > .01 * amplitudes.max()
        residual = float(np.linalg.norm(native[i] - offline[i]) / norm) if norm > 0 else None
        phases = abs(np.angle(offline[i, resolved] * native[i, resolved].conj()))
        max_phase = float(max(phases)) if phases.size else None
        flow_norm = np.linalg.norm(flow[i])
        flow_residual = float(np.linalg.norm(flow[i] - comparison_flow[i]) / flow_norm) if flow_norm else None
        rows.append(dict(position_um=point.tolist(), spectral_poynting_real=flow[i].real.tolist(),
                         spectral_poynting_imag=flow[i].imag.tolist(), spectral_poynting_relative_residual=flow_residual, preview_min=preview[:, 0, i].T.tolist(),
                         preview_max=preview[:, 1, i].T.tolist(), native_frequency_real=native[i].real.tolist(),
                         native_frequency_imag=native[i].imag.tolist(),
                         peak_magnitude=np.max(abs(fields[:, i]), axis=0).tolist(),
                         dft_vector_relative_residual=residual, dft_max_resolved_phase_residual_rad=max_phase,
                         dft_check_qualified=bool(residual is not None and residual <= .01 and
                                                  max_phase is not None and max_phase <= .05)))
    return dict(point_probes=rows, point_probe_components=list(COMPONENTS),
                point_probe_preview_bounds_fs=[[float(times_fs[b[0]]), float(times_fs[b[-1]])] for b in bins])
