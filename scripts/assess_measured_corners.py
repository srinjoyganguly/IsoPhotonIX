"""Compare like-for-like modal predictions for two optically extracted die means."""
import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assess(root):
    results = {}
    for die in ("center", "edge"):
        source = read(root / f"{die}-extraction.json")
        field = read(root / f"{die}-result/metadata.json")
        fem = [read(p) for p in sorted(root.glob(f"{die}-fem-*.json"))]
        second = {r["cells_over_height"]: r for r in fem
                  if r.get("element_order") == 2 and r["span_um"] == 3}
        broad = next(r for r in fem if r.get("element_order") == 2 and r["span_um"] == 4)
        if set(second) != {6, 10, 14} or not all(abs(r["analytic_area_um2"] - r["core_area_um2"]) < 1e-12 for r in fem):
            raise ValueError("The registered conforming grids or area controls are incomplete.")
        fine, previous = second[14], second[10]
        mpb = [r for r in read(root / "mpb-measurements.json")["records"] if r["die"] == die]
        mpb += [read(p) for p in sorted(root.glob(f"{die}-mpb-r*.json"))]
        fd = [read(p) for p in sorted(root.glob(f"{die}-tidy-r*.json"))]
        results[die] = dict(measurement=source, conforming_fem=fem, mpb=mpb, local_tidy3d=fd,
                meep_field=dict(shape=field["field_shape"], steps=field["time_steps"], duration_fs=field["actual_duration_fs"],
                               measured_components=field["field_components"], native_sha256=sha(root / f"{die}-result/arrays.npz")),
                fem_neff=fine["neff"], magnitude_change_10_to_14=abs(fine["neff"] - previous["neff"]),
                magnitude_change_larger_window_flipped_mesh=abs(fine["neff"] - broad["neff"]),
                highest_mpb_minus_fem=max(mpb,key=lambda r:r["mesh"])["neff"] - fine["neff"],
                highest_local_tidy3d_minus_fem=max(fd,key=lambda r:r["resolution"])["neff"] - fine["neff"])
        finite = [read(p) for p in sorted(root.glob(f"{die}-invariant-r*-span*.json"))]
        fitted = [read(p) for p in sorted(root.glob(f"{die}-tidy-fit-r*.json"))]
        by_resolution = {r["resolution"]: r["neff"] for r in fitted}
        fine_mpb = next(r for r in finite if r["mesh"] == 256 and r["invariant_extrusion_um"] == 1)
        extrusion_indices = [r["neff"] for r in finite if r["mesh"] == 96]
        extrapolated = 2 * by_resolution[640] - by_resolution[320]
        results[die]["invariant_axis_control"] = dict(
            finite_mpb=finite, local_tidy3d_face_fitted=fitted,
            sampled_area_controls=[r for r in read(root/"mpb-prism-sampling.json") if r["die"]==die],
            finite_mpb_minus_fem=fine_mpb["neff"]-fine["neff"],
            finite_extrusion_range_neff=max(extrusion_indices)-min(extrusion_indices),
            finest_local_tidy3d_minus_fem=by_resolution[640]-fine["neff"],
            extrapolated_local_tidy3d_neff=extrapolated,
            extrapolation="First-order 320/640 cells per µm. This is an estimate; the raw 640-mesh result is recorded separately.")
    controls = [read(root / f"pec-te10-order{k}.json") for k in (1,2)]
    return dict(schema="isophotonix-paired-measured-die-means-v1", citation="https://doi.org/10.1364/PRJ.6.001008",
            published_input="Table 4 paired width/height means and uncertainties, Fig. 2/Section 6 sidewall assumption.",
            published_source_sha256=sha(root/"xing-2018.pdf"),
            studio=read(root/"studio-browser.json"),
            conditions=dict(wavelength_um=1.55,core_index=3.48,cladding_index=1.44,sidewall_from_wafer_deg=85),
            independent_analytic_guide=controls, results=results,
            edge_minus_center_predicted_neff=results["edge"]["fem_neff"]-results["center"]["fem_neff"],
            interpretation="Geometry measurements come from the publication; the indices and optical fields are local predictions. The conforming FEM has explicit boundary/mesh checks. Native MPB and staircase Tidy3D differences are retained. These two die means do not determine a wafer yield or foundry validation.")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    text=json.dumps(assess(args.root),indent=2,allow_nan=False)
    with args.output.open("x") as out:out.write(text+"\n")
