"""Change only the controlled Meep reference-solid representation after an independent static audit."""
import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import meep as mp
import numpy as np

import check_vector_step_material as material
import measure_vector_step_meep as native


PROTOCOL = Path("docs/verification/vector-eme-prism-reference-protocol.json")


def rectangular_prism(left, right):
    if left != right: raise ValueError("This correction is defined only for straight references.")
    corners=[(-4.,-left/2),(4.,-left/2),(4.,left/2),(-4.,left/2)]
    return mp.Prism(vertices=[mp.Vector3(x,y,-.11) for x,y in corners],height=.22,material=mp.Medium(epsilon=native.CORE))


def identity(folder):
    folder.mkdir(exist_ok=True,parents=True)
    cfg=dict(supplement_sha256=native.digest(Path(__file__)),protocol_sha256=native.digest(PROTOCOL),
             acquisition_sha256=native.digest(Path(native.__file__)),static_source_sha256=native.digest(Path(material.__file__)))
    marker=folder/"control-identity.json"
    if marker.exists():
        if json.loads(marker.read_bytes())!=cfg: raise ValueError("Reference-control implementation or protocol changed.")
    else:marker.write_text(json.dumps(cfg,indent=2)+"\n")


def equivalent(raw):
    originals=raw/"material-plane";corrected=raw/"prism-static";identity(corrected);out=[]
    for mesh in (24,32):
        # This comparison runs the identical registered material-map acquisition, changing only its geometry factory.
        with patch.object(material,"connected_strip",rectangular_prism):
            refs={w:material.measure(corrected,mesh,(w,w)) for w in (.46,.5)}
        for left,right in ((.5,.46),(.46,.5)):
            cube,x,weight,record=material.measure(originals,mesh,(left,right))
            planes=[]
            for i,value in enumerate(x):
                ref=refs[left if value<0 else right]
                delta=abs(cube[i]-ref[0][i])
                planes.append(dict(x_um=float(value),width_nm=round(1000*(left if value<0 else right)),
                    max_abs=float(delta.max()),area_mean=float(np.average(delta,weights=weight)),above_tol=int((delta>1e-6).sum())))
            out.append(dict(mesh=mesh,widths=[left,right],planes=planes,native_source=record["sha256"],
                            corrected_refs=[refs[w][3]["sha256"] for w in (left,right)]))
    return out


def optical(raw,mesh,span,polarization,width_nm):
    static=json.loads((raw/"prism-static.json").read_bytes())
    original=json.loads(Path("docs/verification/vector-eme-meep-cross-section.json").read_bytes())
    stage=[p for row in static if row["mesh"]==mesh for p in row["planes"] if p["width_nm"]==width_nm]
    old=[p for row in original if row["mesh"]==mesh for p in row["comparisons"]
         if round(1000*row["widths_um"][int(p["x_um"]>0)])==width_nm]
    if not stage or not old or max(p["above_tol"] for p in stage)>0 or max(p["above_tolerance_count"] for p in old)==0:
        raise ValueError("A corrective run requires a measured original mismatch and validated equivalent-prism terminal maps.")
    dest=raw/"prism-optical";identity(dest)
    with patch.object(native,"connected_strip",rectangular_prism):
        native.acquire(dest,mesh,span,polarization,(width_nm/1000,width_nm/1000))


def reflected(raw, mesh, span, pol, widths):
    src,dst=widths
    device=raw/native.stage_name(mesh,span,pol,(src,dst));ref=raw/"prism-optical"/native.stage_name(mesh,span,pol,(src,src))
    def flux(path):
        a=path/"fields.npz";digest=native.digest(a)
        if json.loads((path/"receipt.json").read_bytes())["archive_sha256"]!=digest:raise ValueError("Certified native Fourier accumulator changed.")
        with np.load(a,allow_pickle=False) as data:return data["incident_flux_E"],data["incident_flux_H"],digest
    de,dh,ds=flux(device);re,rh,rs=flux(ref);te=pol=="TE"
    parity=mp.ODD_Y+mp.EVEN_Z if te else mp.EVEN_Y+mp.ODD_Z
    sim=mp.Simulation(cell_size=mp.Vector3(6.,span,span),resolution=mesh,Courant=.5,k_point=mp.Vector3(),
        default_material=mp.Medium(epsilon=native.CLAD),geometry=[native.connected_strip(src,dst)],eps_averaging=True,
        symmetries=[mp.Mirror(mp.Y,phase=-1 if te else 1),mp.Mirror(mp.Z,phase=1 if te else -1)],boundary_layers=[mp.PML(.625,direction=mp.X)])
    # Allocate electromagnetic fields in the matching 3D parity subspace. Restoring the full
    # saved DFT arrays below replaces any contribution from this zero-duration setup.
    sim.change_sources([mp.Source(mp.GaussianSource(native.FREQ,fwidth=.22,cutoff=3.5),component=mp.Ey if te else mp.Ez,
                                  center=mp.Vector3(-1.875))])
    probe=sim.add_flux(native.FREQ,0,1,mp.FluxRegion(center=mp.Vector3(-1.25),size=mp.Vector3(0,span,span),direction=mp.X))
    try:
        sim.run(until=0);expected=sim.get_flux_data(probe);out=[]
        if de.shape[1:]!=expected.E.shape or dh.shape[1:]!=expected.H.shape:raise ValueError("Native saved flux monitor chunk layout changed.")
        for time in range(2):
            actual=type(expected)(de[time]-re[time],dh[time]-rh[time]);sim.load_flux_data(probe,actual)
            sample=sim.get_eigenmode_coefficients(probe,[1],eig_parity=parity,eig_tolerance=1e-10).alpha[0,0]
            out.append([[float(v.real),float(v.imag)] for v in sample])
        return dict(native_coherent_alpha=out,ref_sha256=rs,device_sha256=ds)
    finally:sim.reset_meep()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);sub=p.add_subparsers(dest="action",required=True)
    sub.add_parser("static");q=sub.add_parser("acquire");q.add_argument("--mesh",type=int,choices=(24,32),required=True)
    q.add_argument("--span",type=float,choices=(3.,4.5),required=True);q.add_argument("--width",type=int,choices=(460,500),required=True)
    q.add_argument("--polarization",nargs="+",choices=("TE","TM"),default=["TE","TM"])
    q=sub.add_parser("reproject");q.add_argument("--mesh",type=int,choices=(24,32),required=True)
    q.add_argument("--span",type=float,choices=(3.,4.5),required=True);q.add_argument("--width",type=int,choices=(460,500),required=True)
    q.add_argument("--polarization",nargs="+",choices=("TE","TM"),default=["TE","TM"]);a=p.parse_args()
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});mp.verbosity(0)
    if a.action=="static":(a.raw/"prism-static.json").write_text(json.dumps(equivalent(a.raw),separators=(",",":"))+"\n")
    else:
        for pol in a.polarization:
            if a.action=="acquire":optical(a.raw,a.mesh,a.span,pol,a.width)
            else:
                widths=(a.width/1000,(960-a.width)/1000);key=native.stage_name(a.mesh,a.span,pol,widths)
                result=reflected(a.raw,a.mesh,a.span,pol,widths)
                (a.raw/"prism-optical"/(key+"-coherent.json")).write_text(json.dumps(result,indent=2)+"\n")
