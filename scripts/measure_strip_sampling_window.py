"""Cross the PEC window and FEM mesh. Save raw E before changing the readout.

Run as a module with the CPU solver Python, the corner-fem-validation overlay,
and the original strip-mode-area directory. Restart at a completed pair only.
"""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import resource
import time

import numpy as np
from scripts.check_strip_observation_grid import measured

PROOF = Path(__file__).resolve().parents[1] / "docs/verification"
PROTOCOL = PROOF / "strip-sampling-window-protocol.json"
CASES = ((14, 4), (22, 4), (14, 5), (22, 5))
OFFSETS = np.array([1e-6, 1e-5])
POL = ("quasi_TE", "quasi_TM")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def inputs(folder):
    for name, expected in json.loads(PROTOCOL.read_bytes())["inputs"].items():
        path = (folder if name.startswith("tidy") else PROOF) / name
        if digest(path) != expected:
            raise ValueError(f"Input identity changed for {name}.")
    grid = measured(folder, 15)
    geometry = json.loads((folder / "tidy-r15-native.json").read_bytes())["geometry"]
    return grid, np.array([complex(*v) for v in geometry["native_epsilon"]])


def points(grid):
    y, z = np.meshgrid(grid["y"], grid["z"] - .11, indexing="ij")
    nodes = np.stack([y.ravel(), z.ravel()])
    signs = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    return nodes + OFFSETS[:, None, None, None] * signs[:, :, None]


def sample(modes, coords):
    """Apply the same interpolation operator to both modes in bounded batches."""
    groups = [m.basis.split(m.E) for m in modes]
    query = coords.transpose(2, 0, 1, 3).reshape(2, -1)
    components = []
    for part in zip(*groups, strict=True):
        basis = part[0][1]
        coefficients = np.column_stack([a for a, _ in part])
        values = []
        for block in np.array_split(query, 256, axis=1):
            values.append((basis.probes(block) @ coefficients).reshape(-1, block.shape[1], 2))
        components.append(np.concatenate(values, axis=1))
    field = np.concatenate(components).reshape(3, 2, 4, coords.shape[-1], 2)
    return field.transpose(1, 2, 4, 0, 3)


def acquire(count, span, grid, eps):
    from femwell.maxwell.waveguide import compute_modes
    from skfem import Basis, ElementTriP0, MeshTri
    from scripts.check_measured_corners_fem import grid_axis
    from scripts.measure_strip_area_fem import areas

    mesh = MeshTri.init_tensor(grid_axis(.5, span, round(count * .5 / .22)),
                               grid_axis(.22, span, count))
    mesh = MeshTri(np.array([-mesh.p[0], mesh.p[1]]), mesh.t)
    basis = Basis(mesh, ElementTriP0(), intorder=8)
    y, z = mesh.p[:, mesh.t].mean(axis=1)
    core = (abs(y) < .25) & (abs(z) < .11)
    coords = points(grid)
    if abs(basis.dx[core].sum() - .11) > 1e-12 or np.max(abs(coords)) >= span / 2:
        raise ValueError("Invalid silicon area or sampling region.")
    found = compute_modes(basis, np.where(core, eps[0], eps[1]), 1.55, num_modes=3,
                          order=2, metallic_boundaries=True, n_guess=3.45)
    guided = [m for m in found if 1.46 < m.n_eff.real < 3.48]
    modes = [max((m for m in guided if accept(m)), key=lambda m: m.n_eff.real)
             for accept in (lambda m: m.te_fraction > .8, lambda m: m.te_fraction < .2)]
    volume = [areas(m) for m in modes]
    print("Sampling", count, span, [r["area_um2"] for r in volume], flush=True)
    field = sample(modes, coords)
    if field.shape != (2, 4, 2, 3, 4331) or not np.isfinite(field).all():
        raise ValueError("Missing field components.")
    return dict(elements=int(mesh.nelements), volume=volume), dict(
        electric=field, coordinates_um=coords, coefficients=np.stack([m.E for m in modes]),
        mesh_nodes_um=mesh.p, triangles=mesh.t, epsilon=eps)


def stage(out, count, span, grid, eps):
    name = f"height{count}-span{span}"
    receipt, raw = out / (name + ".json"), out / (name + ".npz")
    identity = dict(stage=name, protocol=digest(PROTOCOL), acquisition=digest(Path(__file__)),
                    device="CPU", versions={p: version(p) for p in ("numpy", "scipy", "femwell", "scikit-fem")})
    if receipt.exists():
        saved = json.loads(receipt.read_bytes())
        if any(saved[k] != v for k, v in identity.items()) or digest(raw) != saved["arrays_sha256"]:
            raise ValueError(f"Checkpoint mismatch for {name}.")
        return saved
    if raw.exists():
        raise FileExistsError(raw)
    start = time.monotonic()
    record, arrays = acquire(count, span, grid, eps)
    with raw.open("xb") as handle:
        np.savez(handle, **arrays)
    record.update(identity, arrays_sha256=digest(raw), seconds=time.monotonic() - start,
                  process_peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    with receipt.open("x") as handle:
        json.dump(record, handle, allow_nan=False, indent=2)
    print("Saved", name, record["seconds"], record["process_peak_KiB"], flush=True)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    grid, epsilon = inputs(args.folder)
    for cells, width in CASES:
        stage(args.out, cells, width, grid, epsilon)
