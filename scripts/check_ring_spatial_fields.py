"""Measure angular orders in actual staggered mid-plane electric-field snapshots."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.loaded_ring_x_registration import ROOT, digest, key, read

PROTOCOL = ROOT / "docs/verification/ring-spatial-fields-protocol.json"
NMAX = 80
RADIAL_OFFSETS = (-0.05, 0.0, 0.05)


def bilinear(field, x, y):
    i = np.floor(x).astype(int)
    j = np.floor(y).astype(int)
    if i.min() < 0 or j.min() < 0 or i.max()+1 >= field.shape[0] or j.max()+1 >= field.shape[1]:
        raise ValueError("Circle sampling exceeded the retained physical field.")
    a, b = x-i, y-j
    return ((1-a)*(1-b)*field[i,j] + a*(1-b)*field[i+1,j] +
            (1-a)*b*field[i,j+1] + a*b*field[i+1,j+1])


def moments(fields, grid_center, radius_cells, size):
    theta = 2*np.pi*np.arange(size)/size
    c, s = np.cos(theta), np.sin(theta)
    x = grid_center[0]+radius_cells*c
    y = grid_center[1]+radius_cells*s
    ex = bilinear(fields[0], x-.5, y)
    ey = bilinear(fields[1], x, y-.5)
    radial = ex*c + ey*s
    azimuthal = -ex*s + ey*c
    fr, fa = (np.fft.rfft(v) / size for v in (radial,azimuthal))
    positive = abs(fr[1:NMAX+1])**2+abs(fa[1:NMAX+1])**2
    if not np.isfinite(positive).all() or positive.sum() <= 0:
        raise ValueError("Ring-plane field has no resolvable positive angular components.")
    weight = positive/positive.sum()
    top = 1+np.argsort(-weight)[:5]
    carrier = np.exp(-1j*top[0]*theta)
    direct = abs(np.mean(radial*carrier))**2+abs(np.mean(azimuthal*carrier))**2
    return dict(top=[dict(m=int(k),weight=float(weight[k-1])) for k in top],
                field_squared_in_orders_1_to_80=float(positive.sum()),
                fft_vs_direct_ratio_error=float(abs(direct/positive[top[0]-1]-1)))


def synthetic(shape, center, mesh, radius):
    # The two native electric components live on different mesh edges.
    ix, iy = np.indices(shape)
    ex = np.arctan2(iy-center[1], ix+.5-center[0])
    ey = np.arctan2(iy+.5-center[1], ix-center[0])
    fields = np.stack((np.cos(24*ex)*np.cos(ex), np.cos(24*ey)*np.sin(ey)))
    checks = [moments(fields,center,(radius+d)*mesh,n)["top"][0]
              for n in (512,1024) for d in RADIAL_OFFSETS]
    passed = all(c["m"]==24 and c["weight"]>=.995 for c in checks)
    if not passed:
        raise ValueError("Manufactured order-24 test failed on the actual staggered grid.")
    return dict(analytic_order=24,minimum_weight=min(c["weight"] for c in checks),passed=passed)


def three_probe_condition(indices, center, orders):
    # Native Hz is at x+1/2 and y+1/2 on the Yee lattice.
    xy=indices[:,:2]+.5-np.asarray(center)
    angles=np.arctan2(xy[:,1],xy[:,0])
    result={}
    for m in sorted(orders):
        design = np.exp(1j*angles[:,None]*np.array([m,-m])[None,:])
        cond = np.linalg.cond(design)
        result[str(m)] = dict(condition=float(cond) if np.isfinite(cond) else None,
                              condition_le_3=bool(cond<=3))
    return dict(angles_rad=angles.tolist(),magnitude_radius_cells=np.hypot(xy[:,0],xy[:,1]).tolist(),
                two_sign_condition=result,direction_identified=False,
                limit="The three stored points have no independent calibrated traveling-field radial weighting.")


def inspect(data, receipt):
    result=json.loads(receipt.read_bytes())
    mesh=json.loads((data/"certificate.json").read_bytes()).get("mesh",24)
    if result.get("resolution",mesh)!=mesh:
        raise ValueError("Native material and optical meshes differ.")
    native,filename=read(data,key(mesh,"plus-half"))
    if digest(filename)!=result["native_timings"]["plus-half"]["field_sha256"]:
        raise ValueError("Unexpected full-device acquisition.")
    geo=native["config"]["geometry"]
    center=np.array(geo["shape"][:2])/2+[geo["ring_x_shift_cells"],0]
    radius=geo["radius_um"]
    rows=[]
    with np.load(filename,allow_pickle=False) as a:
        images=a["E_midplane_snapshots"]
        times=a["snapshot_times_um_c"]
        pts=a["probe_xyz_grid"]
        witness=synthetic(tuple(geo["shape"][:2]),center,mesh,radius)
        for frame,when in zip(images,times,strict=True):
            if when<=geo["pulse_end_um_c"]:
                continue
            for d in RADIAL_OFFSETS:
                low=moments(frame[:2],center,(radius+d)*mesh,512)
                high=moments(frame[:2],center,(radius+d)*mesh,1024)
                same=low["top"][0]["m"]==high["top"][0]["m"]
                diff=abs(low["top"][0]["weight"]-high["top"][0]["weight"])
                rows.append(dict(time_um_over_c=float(when),radius_um=radius+d,
                                 leading_weight_change_512_to_1024=diff,quadrature_pass=bool(same and diff<=.005),
                                 **high))
    if len(rows)!=6:
        raise ValueError("Expected both post-pulse snapshots at all registered radii.")
    leading={r["top"][0]["m"] for r in rows}
    robust=len(leading)==1 and all(r["quadrature_pass"] and r["top"][0]["weight"]>=.40 for r in rows)
    actual_top_orders={r["top"][i]["m"] for r in rows for i in range(5)}
    return dict(acquisition_id=native["native"]["performance"]["acquisition_id"],mesh_cells_per_um=mesh,
                measured_fields_sha256=digest(filename),native_receipt_sha256=digest(receipt),source_off_um_over_c=geo["pulse_end_um_c"],
                synthetic_test=witness,samples=rows,robust_leading_positive_order=bool(robust),
                leading_orders=sorted(leading),three_probe_fit=three_probe_condition(pts,center,actual_top_orders),
                interpretation="Broadband spatial electric-field amplitudes. The stored real frames do not distinguish clockwise from counterclockwise propagation or assign a central-resonance frequency.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("optical_receipt",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    report=inspect(args.data,args.optical_receipt)
    report.update(protocol_sha256=digest(PROTOCOL),analysis_sha256=digest(Path(__file__)))
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
