"""Test whether a degenerate four-mode span can contain the independently measured guide field."""
import argparse
import json
from pathlib import Path

import numpy as np

PROTOCOL = Path("docs/verification/vector-lossy-cluster-protocol.json")
ACQUISITION = Path("docs/verification/vector-lossy-tidy-tracking-protocol.json")


def projection_bounds(fields, reference, weights):
    def weighted_unit(field):
        values = (weights * field).ravel()
        return values / np.linalg.norm(values)

    columns = np.column_stack([weighted_unit(field) for field in fields])
    target = weighted_unit(reference)
    left, singular, _ = np.linalg.svd(columns, full_matrices=False)
    tolerance = singular[0] * max(columns.shape) * np.finfo(float).eps
    rank = int(np.count_nonzero(singular > tolerance))
    svd = float(np.linalg.norm(left[:, :rank].conj().T @ target))
    q, _ = np.linalg.qr(columns, mode="reduced")
    qr = float(np.linalg.norm(q.conj().T @ target))
    mixing = np.fft.fft(np.eye(columns.shape[1]), norm="ortho")
    rotated, rotated_s, _ = np.linalg.svd(columns @ mixing, full_matrices=False)
    if np.count_nonzero(rotated_s > tolerance) != rank:
        raise ValueError("The candidate-subspace numerical rank changed after a unitary rotation.")
    after_rotation = float(np.linalg.norm(rotated[:, :rank].conj().T @ target))
    return dict(columns=columns.shape[1], rank=rank, singular_values=singular.tolist(),
                rank_tolerance=float(tolerance), SVD_projection=svd, QR_projection=qr,
                rotated_projection=after_rotation)


def measure(raw, native_dir, require_all=True):
    from check_open_lossy_tidy import POINTS, native, overlap, sha

    weights = np.ones(POINTS.shape[:2])
    weights[[0, -1], :] *= .5
    weights[:, [0, -1]] *= .5
    weights = np.sqrt(weights)
    rows, missing = [], []
    for resolution, offset in ((28, 0.), (40, 0.), (40, -.25), (40, .25), (80, 0.)):
        for extinction in (0., .001):
            stage = raw / f"r{resolution}-offset{offset}-k{extinction}"
            if not (stage / "receipt.json").is_file():
                missing.append(stage.name)
                continue
            row = json.loads((stage / "receipt.json").read_bytes())
            path = stage / "fields.npz"
            _, target, target_sha = native(native_dir, 40, extinction)
            config = row["config"]
            if ((config["resolution"],config["grid_offset_cells"],config["extinction"]) != (resolution,offset,extinction)
                    or config["protocol_sha256"] != sha(ACQUISITION) or sha(path) != row["fields_sha256"]
                    or target_sha != row["native_tracking_source_sha256"]):
                raise ValueError("The original candidate or reference fields have changed.")
            with np.load(path, allow_pickle=False) as saved:
                candidates = saved["tangential_EH"]
                if (candidates.shape != (4,4,81,49) or not np.array_equal(saved['y_um'],POINTS[:,0,0])
                        or not np.array_equal(saved['z_um'],POINTS[0,:,1])):
                    raise ValueError("The registered comparison aperture or candidate set changed.")
            original = [overlap(target, field) for field in candidates]
            recompute_error = max(abs(a-b) for a,b in zip(original,row["overlaps"]))
            if recompute_error > 1e-12:
                raise ValueError("The original per-candidate field overlaps did not reproduce.")
            E, H = [projection_bounds(candidates[:,group],target[group],weights)
                    for group in (slice(0,2),slice(2,4))]
            bound = (E["SVD_projection"]+H["SVD_projection"])/2
            agreement = max(abs(p["SVD_projection"]-p[k]) for p in (E,H)
                            for k in ("QR_projection","rotated_projection"))
            independent = all(p["rank"]==p["columns"] for p in (E,H)) and agreement <= 1e-9
            if max(original) > bound + 1e-10:
                raise ValueError("A measured field exceeds its full linear-space bound.")
            rows.append(dict(resolution=resolution, offset_cells=offset, extinction=extinction,
                             original_fields_sha256=row["fields_sha256"], native_fields_sha256=target_sha,
                             original_identity=row["identity_pass"], best_original_overlap=max(original),
                             original_overlap_reconstruction_error=recompute_error, electric=E, magnetic=H,
                             relaxed_EH_upper_bound=bound, full_rank_checks_pass=bool(independent),
                             method_agreement=agreement, rotation_excluded=bool(independent and bound<.95)))
    if require_all and missing:
        raise ValueError(f"Full registered candidate set is pending: {missing}")
    return dict(protocol_sha256=sha(PROTOCOL), original_protocol_sha256=sha(ACQUISITION),
                analysis_source_sha256=sha(Path(__file__)), original_sites=list(POINTS.shape[:2]),
                comparison_y_um=[float(POINTS[0,0,0]),float(POINTS[-1,0,0])],
                comparison_z_um=[float(POINTS[0,0,1]),float(POINTS[0,-1,1])],
                missing=missing, cases=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("raw","native","output"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--partial",action="store_true",help="Write an explicitly incomplete private diagnostic.")
    args = parser.parse_args()
    result = measure(args.raw,args.native,not args.partial)
    args.output.write_text(json.dumps(result,separators=(",",":"),allow_nan=False)+"\n")
    for row in result["cases"]:
        print(row["resolution"],row["offset_cells"],row["extinction"],row["best_original_overlap"],
              row["relaxed_EH_upper_bound"],row["rotation_excluded"])
