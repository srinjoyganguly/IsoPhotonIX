"""Build and re-read hierarchical masks, then measure their four physical ports in Meep."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path

from backend.calibrated_geometry import multiport_model
from scripts.calibrate_multiport import measure_physical_model


def mask_model(count, folder):
    import gdstk
    import klayout.db as kdb

    base = multiport_model("coupler")
    half = abs(base["ports"][0]["x"])
    grid = 0.001
    lib = gdstk.Library(unit=1e-6, precision=grid*1e-6)
    child = lib.new_cell("COUPLER")
    for outline in base["polygons"]:
        clipped = [(min(half, max(-half, x)), round(y / grid) * grid) for x, y in outline]
        child.add(gdstk.Polygon(clipped, layer=1))
    top = lib.new_cell("NETWORK")
    centres = [(2*i - count + 1)*half for i in range(count)]
    top.add(*(gdstk.Reference(child, origin=(x, 0)) for x in centres))
    limit = base["straight_extent"] + (count-1)*half
    for lo, hi in ((-limit, -count*half), (count*half, limit)):
        for y in (-1.25, 1.25):
            top.add(gdstk.rectangle((lo, y-.25), (hi, y+.25), layer=1))
    path = folder / "design.gds"
    lib.write_gds(path, max_points=199, timestamp=datetime(2000, 1, 1))
    reopened = gdstk.read_gds(path, unit=1e-6)
    actual = reopened["NETWORK"].get_polygons()
    rails = gdstk.boolean(actual, [], "or", precision=grid)
    if len(rails) != 2:
        raise ValueError("Expected two disjoint continuous silicon rails after mask processing.")
    layout = kdb.Layout()
    layout.read(str(path))
    top_cell = layout.cell("NETWORK")
    mask = kdb.Region(top_cell.begin_shapes_rec(layout.layer(1, 0)))
    native = kdb.Region()
    for rail in rails:
        native.insert(kdb.Polygon([kdb.Point(round(x/grid), round(y/grid)) for x, y in rail.points]))
    difference = (mask ^ native).area()
    if difference or not abs(layout.dbu-grid) < 1e-12 or sum(1 for _ in top_cell.each_inst()) != count:
        raise ValueError("Independent layout reader disagrees with the solved cross-section or hierarchy.")
    for port in base["ports"]:
        shift = -port["inward_sign"]*(count-1)*half
        port["source_x"] += shift
        port["x"] += shift
    base["cell"][0] += 2*(count-1)*half
    base.update(case=f"coupler-network-{count}", polygons=[p.points.tolist() for p in rails], straight_extent=limit)
    audit = dict(schema="isophotonix-cascaded-mask-v1", file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                 child_instances=count, child_centres_um=centres, precision_um=layout.dbu,
                 mask_area_um2=mask.merged().area()*grid**2, independent_xor_um2=difference*grid**2,
                 grid_aligned_reference_planes_um=[p["x"] for p in base["ports"]])
    return base, audit


def prepare(root):
    for count in (1, 2):
        out = root / f"mask-{count}"
        out.mkdir(parents=True, exist_ok=False)
        model, audit = mask_model(count, out)
        for name, value in (("model", model), ("geometry-audit", audit)):
            (out / (name + ".json")).write_text(json.dumps(value, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--mesh", type=int, choices=(16, 20))
    parser.add_argument("--count", type=int, choices=(1, 2))
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=2)
    parser.add_argument("--after-time", type=int, choices=(140,300),default=140,help="registered maximum post-source time in µm/c")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.root)
    else:
        if args.count is None or args.mesh is None:
            parser.error("A run needs --mesh and --count.")
        case = args.root / f"mask-{args.count}"
        if hashlib.sha256((case/"design.gds").read_bytes()).hexdigest() != json.loads((case/"geometry-audit.json").read_bytes())["file_sha256"]:
            raise ValueError("The physical mask changed since preparation.")
        model=json.loads((case/"model.json").read_bytes())
        out = args.root / f"r{args.mesh}-n{args.count}"
        if args.after_time != 140:
            out = out.with_name(out.name+f"-cap{args.after_time}")
        result = measure_physical_model(model, out, args.mesh, float(args.after_time), jobs=args.workers,
                                        minimum_ringdown=32., resume=out.exists())
        print(result["case"], result["all_stages_settled"], flush=True)
