"""Intervene only on the dielectric interface at the original local Tidy3D sites."""
import argparse
import gzip
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from reduce_lossy_target import K0, balanced, contrast, identity, power_loss

RULE = Path("docs/verification/vector-lossy-interface-protocol.json")
ARMS = ("binary", "fractional")


def fractions(edges, coords, half, radius):
    centers = (edges[1:]+edges[:-1])/2
    if not np.array_equal(coords, centers if half else edges[:-1]):
        raise ValueError("Unexpected Yee lattice.")
    dual = edges if half else np.r_[centers[-1]-np.ptp(edges), centers]
    width = np.diff(dual)
    inside = np.maximum(0., np.minimum(dual[1:], radius)-np.maximum(dual[:-1], -radius))
    return inside/width, width


def construct(res, k, arm):
    from measure_lossy_target import td, CORE, CLAD, boundaries, WAVE, ModeSolver

    freq = td.C_0/WAVE
    y, z = (boundaries(face, 3., res) for face in (.25, .11))
    base = td.Simulation(size=(.2, 3., 3.), run_time=1e-12, medium=td.Medium(permittivity=CLAD**2),
        structures=[td.Structure(geometry=td.Box(size=(td.inf, .5, .22)),
                                 medium=td.Medium.from_nk(n=float(CORE), k=k, freq=freq))],
        grid_spec=td.GridSpec(grid_x=td.UniformGrid(dl=.05), grid_y=td.CustomGridBoundaries(coords=y),
                              grid_z=td.CustomGridBoundaries(coords=z)),
        boundary_spec=td.BoundarySpec.all_sides(boundary=td.Periodic()))
    solver = ModeSolver(simulation=base, plane=td.Box(size=(0., 3., 3.)), freqs=[freq],
        mode_spec=td.ModeSpec(num_modes=1, target_neff=1.8, precision="double", num_pml=(int(.4*res),)*2))
    core, bg = complex(CORE, k)**2, CLAD**2
    tensors, arrays, audit = {}, {}, {}
    for key, axis in zip(("Ex", "Ey", "Ez"), ("xx", "yy", "zz")):
        binary = base.epsilon_on_grid(solver._solver_grid, key, freq).isel(x=0).transpose("y", "z")
        fy, dy = fractions(y, binary.y.values, key == "Ey", .25)
        fz, dz = fractions(z, binary.z.values, key == "Ez", .11)
        fy, fz = fy[:, None], fz[None, :]
        area = (fy*fz*dy[:, None]*dz[None, :]).sum()
        if abs(area-.11) > 1e-12:
            raise ValueError("Physical silicon area changed.")
        if arm == "binary":
            eps = binary.values
        elif key == "Ex":
            eps = bg + fy*fz*(core-bg)
        elif key == "Ey":
            eps = bg + fz*(1/(fy/core+(1-fy)/bg)-bg)
        else:
            eps = bg + fy*(1/(fz/core+(1-fz)/bg)-bg)
        arrays[key] = eps
        audit[key] = dict(area_um2=float(area), changed_sites=int((abs(eps-binary.values)>2e-5).sum()))
        coords = dict(x=[0.], y=binary.y.values, z=binary.z.values)
        samples = td.SpatialDataArray(eps[None, :, :], coords=coords)
        tensors[axis] = td.CustomMedium.from_eps_raw(samples, freq=freq, interp_method="nearest")
    fill = td.Structure(geometry=td.Box(size=(td.inf,)*3), medium=td.CustomAnisotropicMedium(**tensors))
    sim = base.updated_copy(structures=[fill])
    updated = solver.updated_copy(simulation=sim)
    for key, eps in arrays.items():
        actual = sim.epsilon_on_grid(updated._solver_grid, key, freq).isel(x=0).transpose("y", "z")
        if (not np.array_equal(getattr(updated._solver_grid.boundaries, "y"), y)
                or not np.array_equal(getattr(updated._solver_grid.boundaries, "z"), z)
                or not np.allclose(actual.values, eps, rtol=0, atol=2e-5)):
            raise ValueError("Constitutive samples or spatial grid changed.")
        audit[key]["sample_error"] = float(abs(actual.values-eps).max())
        arrays[key] = actual.values
    return updated, y, z, arrays, audit


def stage(folder, res, k, arm):
    import resource
    import measure_lossy_target as m
    from uuid import uuid4

    case = folder/f"{arm}-r{res}-k{k}"
    checkpoint, path = case/"receipt.json", case/"fields.npz"
    cfg = dict(source=m.sha(Path(__file__)), rule=m.sha(RULE), api=m.sha(Path(m.__file__)),
               review=m.sha(Path("scripts/reduce_lossy_target.py")), sdk=m.td.__version__,
               arm=arm, res=res, k=k)
    if not checkpoint.exists():
        case.mkdir()
        run = dict(config=cfg, job_id=uuid4().hex, device="local CPU")
        (case/"start.json").write_text(json.dumps(run)+"\n")
        start = perf_counter()
        solver, y, z, samples, audit = construct(res, k, arm)
        before = perf_counter()
        data = solver.solve()
        elapsed = perf_counter()-before
        n = complex(data.n_complex.values.item())
        field = m.fields_from_sampler(data)
        if not m.valid_field(field) or not np.isfinite(n):
            raise ValueError("Invalid modal fields.")
        with path.open("xb") as out:
            np.savez_compressed(out, n_eff=n, tangential_EH=field, y_boundaries=y, z_boundaries=z,
                                y_um=m.POINTS[:, 0, 0], z_um=m.POINTS[0, :, 1], **samples)
        row = dict(**run, tensor_audit=audit, n_eff=[n.real, n.imag], fields_sha256=m.sha(path),
                   shape=[len(y)-1, len(z)-1], solver_wall_s=elapsed, stage_wall_s=perf_counter()-start,
                   process_peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        checkpoint.write_text(json.dumps(row, allow_nan=False)+"\n")
        print(case.name, n, elapsed, flush=True)
    row = json.loads(checkpoint.read_bytes())
    n = complex(*row["n_eff"])
    with np.load(path, allow_pickle=False) as saved:
        if row["config"] != cfg or saved["n_eff"].item() != n:
            raise ValueError("Interface checkpoint changed.")
    return n, m.read_fields(path, row["fields_sha256"], res, 3., n), row


def passes(check):
    return all(x["passed"] for x in [check["loss"], *check["index"]])


def run(root, step, basis):
    import measure_lossy_target as m

    if (m.sha(m.PROTOCOL) != json.loads(RULE.read_bytes())["target_protocol_sha256"]
            or m.td.__version__ != "2.11.2"):
        raise ValueError("Unexpected protocol or SDK.")
    refs, old = m.controls(step, basis)
    rows, measurements, mesh = [], {}, {}
    for r in (40, 80):
        for arm in ARMS:
            pair = [stage(root, r, k, arm) for k in m.K]
            values = [p[0] for p in pair]
            overlaps = [[balanced(field, ref[r0, k][1]) for ref, r0 in ((refs, 40), (refs, r), (old, r))]
                        for k, (_, field, _) in zip(m.K, pair)]
            same = balanced(pair[0][1], pair[1][1])
            matched = identity([same, *np.ravel(overlaps)])
            native = contrast([refs[r, k][0] for k in m.K], values, matched, .05)
            result = dict(arm=arm, res=r, identity=matched, overlaps=overlaps, pair_overlap=same,
                          stages=[p[2] for p in pair], signed_leakage_per_um=2*K0*values[0].imag,
                          increment_per_um=power_loss(values) if matched else None, vs_native=native)
            if arm == "binary":
                check = contrast([old[r, k][0] for k in m.K], values, matched, 1e-5)
                result["binary_max_index_error"] = max(i["relative"] for i in check["index"]) if matched else None
                result["binary_loss_error"] = check["loss"]["relative"]
                result["binary_replay_pass"] = bool(matched and min(q[2] for q in overlaps) >= .99999
                    and check["loss"]["passed"] and result["binary_max_index_error"] <= 1e-5)
            measurements[r, arm] = values, [p[1] for p in pair], matched
            rows.append(result)
    for arm in ARMS:
        a, f, left = measurements[40, arm]
        b, g, right = measurements[80, arm]
        scores = [balanced(x, y) for x, y in zip(f, g)]
        mesh[arm] = dict(overlaps=scores, **contrast(a, b, left and right and identity(scores), .03))
    support = (all(row["binary_replay_pass"] for row in rows if row["arm"] == "binary")
               and all(passes(row["vs_native"]) for row in rows if row["arm"] == "fractional")
               and passes(mesh["fractional"]))
    return dict(overlap_order=["native40", "native_same_resolution", "original_binary"],
                cases=rows, mesh=mesh, fractional_agreement_with_valid_control=support)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "step", "basis", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    args.root.mkdir(parents=True, exist_ok=True)
    report = run(args.root, args.step, args.basis)
    with args.output.open("xb") as out:
        out.write(gzip.compress(json.dumps(report, separators=(",", ":"), allow_nan=False).encode(), mtime=0))
