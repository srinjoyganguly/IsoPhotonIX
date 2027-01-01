"""Bounded access to immutable numerical 3D fields, in [z,y,x] order."""
from functools import lru_cache
from pathlib import Path

import numpy as np

COMPONENTS = ("Ex", "Ey", "Ez")


def validate_volume(arrays, allow_zero=False, config=None):
    from .solver_environment import planned_grid
    grid = planned_grid(config or {})
    return _validate(arrays, allow_zero, grid)


def _validate(arrays, allow_zero, grid):
    required = ("field", "fields", "epsilon", "x_um", "y_um", "z_um")
    result = {name: arrays[name] for name in required}
    if 'epsilon_components' in arrays:
        result['epsilon_components'] = arrays['epsilon_components']
    if any(value.dtype.kind not in "fiu" for value in result.values()):
        raise ValueError("3D snapshots must contain real numeric samples, not complex or object values.")
    if not all(np.isfinite(value).all() for value in result.values()):
        raise ValueError("3D results contain non-finite values.")
    field, fields, epsilon = result["field"], result["fields"], result["epsilon"]
    axes = [result[f"{axis}_um"] for axis in "xyz"]
    if any(axis.ndim != 1 or len(axis) < 2 or np.any(np.diff(axis) <= 0) for axis in axes):
        raise ValueError("3D result axes must be finite, increasing one-dimensional coordinates.")
    shape = tuple(len(axis) for axis in reversed(axes))
    if field.ndim != 3 or field.shape != shape or epsilon.shape != shape or fields.shape != (3, *shape):
        raise ValueError("3D field, material and coordinate shapes do not agree.")
    if 'epsilon_components' in result:
        material = result['epsilon_components']
        if material.shape != (3,*shape) or np.any(material<1) or not np.array_equal(epsilon,material[1]):
            raise ValueError('Component material grids must match Ex/Ey/Ez and primary Ey permittivity.')
    if grid and (shape != grid[::-1] or 'epsilon_components' in result):
        raise ValueError("Saved CUDA volume does not match the requested large grid.")
    if grid:
        from .solver_environment import DENSE_GUIDES, BUFFER_GUIDES, FINE_GRID
        for resolution, dims in (*DENSE_GUIDES.items(), *BUFFER_GUIDES.items(), (52,FINE_GRID)):
            if dims != grid:
                continue
            if any(a.dtype != np.float32 for a in (field, fields, epsilon)):
                raise ValueError("Dense guide fields and permittivity require float32 samples.")
            for axis, n in zip(axes, grid):
                expected = (np.arange(n)+.5-n/2)/resolution
                if axis.dtype != np.float64 or not np.allclose(axis, expected, rtol=0, atol=1e-12):
                    raise ValueError("Dense guide requires centred float64 coordinates in µm.")
    if not grid and field.size > 1_200_000:
        raise ValueError("Saved 3D grid exceeds the supported output limit.")
    if not np.array_equal(field, fields[1]):
        raise ValueError("The primary 3D field must be the recorded Ey component.")
    if (not allow_zero and not np.any(fields)) or np.any(epsilon < 1):
        raise ValueError("Expected a nonzero electric field vector and positive dielectric material grid.")
    for value in result.values():
        value.setflags(write=False)
    return result


@lru_cache(maxsize=2)
def _stored_volume(filename, modified_ns, size, allow_zero, grid):
    del modified_ns, size
    with np.load(filename, allow_pickle=False) as arrays:
        result = _validate(arrays, allow_zero, grid)
    # Keep both members in the immutable artifact. In the cache, share the
    # already checked vector component only when even signed zeros are identical.
    ey, vector = result["field"], result["fields"][1]
    if (grid and ey.dtype == vector.dtype == np.float32 and
            np.array_equal(ey.view(np.uint32), vector.view(np.uint32))):
        result["field"] = vector
    return result


def stored_volume(output, allow_zero=False, config=None):
    from .solver_environment import planned_grid
    path = Path(output) / "arrays.npz"
    stat = path.stat()
    return _stored_volume(str(path.resolve()), stat.st_mtime_ns, stat.st_size, allow_zero, planned_grid(config or {}))


def volume_info(data):
    peaks = {name: float(np.max(np.abs(data["fields"][i]))) for i, name in enumerate(COMPONENTS)}
    return {"components": list(COMPONENTS), "shape": list(data["field"].shape),
            **{f"{a}_um": data[f"{a}_um"].tolist() for a in "xyz"},
            "field_peak_abs": peaks["Ey"], "field_peaks_by_component": peaks}


def volume_slice(data, plane="xy", index=None, component="Ey"):
    if plane not in ("xy", "xz", "yz") or component not in COMPONENTS:
        raise ValueError("Choose XY, XZ or YZ and Ex, Ey or Ez.")
    u_axis, v_axis, normal = {"xy": ("x", "y", "z"), "xz": ("x", "z", "y"), "yz": ("y", "z", "x")}[plane]
    coordinate = data[f"{normal}_um"]
    if index is None:
        index = int(np.argmin(np.abs(coordinate)))
    if index < 0 or index >= len(coordinate):
        raise IndexError("Slice index is outside this run's recorded grid.")
    selection = {"xy": (index, slice(None), slice(None)),
                 "xz": (slice(None), index, slice(None)),
                 "yz": (slice(None), slice(None), index)}[plane]
    field = data["fields"][COMPONENTS.index(component)][selection]
    epsilon = (data['epsilon_components'][COMPONENTS.index(component)] if 'epsilon_components' in data else data['epsilon'])[selection]
    return {"field": field.tolist(), "epsilon": epsilon.tolist(),
            "u_um": data[f"{u_axis}_um"].tolist(), "v_um": data[f"{v_axis}_um"].tolist(),
            "u_axis": u_axis, "v_axis": v_axis, "normal_axis": normal,
            "coordinate_um": float(coordinate[index]), "index": index, "plane": plane, "component": component}
