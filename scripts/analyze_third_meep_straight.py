"""Compare a field-identified native 3D Meep launch with its independent guided fields and sampled flux."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from check_third_meep_source import external,digest
from compare_vector_step_meep import project
from measure_open_vector_step_meep import APERTURES,area_file,verified
from measure_third_meep_step import launch_file


def joint(field,weights):
    e,h=(q.ravel() for q in (field[:2]*np.sqrt(weights),field[2:]*np.sqrt(weights)))
    return np.r_[e/np.linalg.norm(e),h/np.linalg.norm(h)]/np.sqrt(2)


def anchored_basis(fields,weights,template):
    basis=fields[-1,-1].copy()
    flux=.5*np.sum(weights*(basis[0]*basis[3].conj()-basis[1]*basis[2].conj())).real
    if flux<=0:
        raise ValueError("The actually propagated native guide mode carries no positive axial power.")
    gauge=np.vdot(joint(template,weights),joint(basis,weights))
    basis*=np.exp(-1j*np.angle(gauge))/np.sqrt(flux)
    return basis,gauge


def analyze(raw,source,original,recovered,width,*,refined=False):
    folder=raw/f"THIRD-{width}-{width}"
    native=verified(folder)
    cfg=native["configuration"]
    path=launch_file(source,width,cfg["mesh"],float(cfg["span_um"]),refined)
    acquisition=json.loads(path.read_bytes())
    if cfg["source_identities"][str(width)]!=digest(path):
        raise ValueError("Straight launch and independently solved native source differ.")
    chosen,=[r for r in acquisition["candidates"] if r["admitted"]]
    original_source=path.with_name("fields.npz" if refined else "native-source.npz")
    if acquisition["fields_sha256"]!=digest(original_source):raise ValueError("A signed launch field changed.")
    with np.load(original_source,allow_pickle=False) as solver:
        modes=[RegularGridInterpolator((solver["y_um"],solver["z_um"]),row,bounds_error=True) for row in solver["Ey_Ez_Hy_Hz"][chosen["band"]-1]]
    tables=[]
    for ap in APERTURES:
        with np.load(folder/area_file(ap),allow_pickle=False) as stage:
            w=stage["weights"];y,z=stage["y"],stage["z"]
            if not np.allclose(y,z) or not np.isclose(w.sum(),ap**2):raise ValueError("Port quadrature changed.")
            yy,zz=np.meshgrid(y,z,indexing="ij");pts=np.stack([yy,zz],axis=-1)
            # Meep interpolation gives partial weight to some nodes outside the declared
            # aperture. Compare the measured source shape only on their common support.
            valid=(abs(yy)<=2.5)&(abs(zz)<=2.5)

            compare_weights=np.where(valid,w,0.)
            mpb=np.zeros((4,*yy.shape),complex)
            for i,interpolate in enumerate(modes):mpb[i,valid]=interpolate(pts[valid])
            bounds=[external(p,width/1000,y) for p in (original,recovered)]
            dft=stage["fields"]
            basis,gauge=anchored_basis(dft,w,bounds[0][2])
            coeff=project(dft,basis,w)
            native_alpha=stage["native_alpha"][-1];net=stage["native_net_flux"][-1]
            purity=(abs(native_alpha[:,0])**2-abs(native_alpha[:,1])**2)/net
            through=coeff[:,-1,0]/coeff[:,0,0]
            centers=stage["x_um"]
            beta=np.angle(coeff[-1,[1,3],0]/coeff[-1,[0,2],0])/(centers[[1,3]]-centers[[0,2]])
            overlaps=[[float(abs(np.vdot(joint(f,w),joint(dft[-1,plane],w)))) for f in group]
                      for plane in [0,-1] for group in bounds]
            mpb_overlaps=[float(abs(np.vdot(joint(mpb,compare_weights),joint(dft[-1,plane],compare_weights)))) for plane in [0,-1]]
            row=dict(aperture_um=ap,source_overlap_fraction_of_quadrature=float(compare_weights.sum()/w.sum()),negative_incident_ratio=float(abs(coeff[-1,0,1]/coeff[-1,0,0])),
                n_from_two_propagating_planes=(beta*1.55/(2*np.pi)).tolist(),source_mpb_n=chosen["real_n"],
                net_transmission=float(net[-1]/net[0]),native_mode_fraction=purity.tolist(),incident_and_output_mpb_field_overlaps=mpb_overlaps,
                input_and_output_EME_mode_overlaps=overlaps,through_signed=[float(through[-1].real),float(through[-1].imag)],
                through_power=float(abs(through[-1])**2),relative_temporal_complex_change=float(abs(through[-1]-through[0])),
                field_reference_overlap=float(abs(gauge)),projected_phase_convention="positive axial power, positive real combined tangential overlap with the independently measured third EME port")
            row["gates"]=dict(straight_through=abs(row["through_power"]-1)<=.02,backward=row["negative_incident_ratio"]<=.02,
                              temporal=row["relative_temporal_complex_change"]<=.005,native_purity=bool(np.all(purity>=.98)),
                              propagated_identity=min(ol[2] for ol in overlaps)>=.95 and min(mpb_overlaps)>=.95)
            tables.append(row)
    area_change=float(abs(complex(*tables[-1]["through_signed"])-complex(*tables[-2]["through_signed"])))
    return dict(reference_sha256=digest(folder/"receipt.json"),physical_source_sha256=digest(path),
        actual_steps=native["actual_steps"],full_grid=native["full_grid_cells"],cpu_wall_s=native["actual_cpu_wall_s"],
        physical_reference_planes=native["configuration"]["positions_um"],width_nm=width,aperture_4_to_5_complex_delta=area_change,
        aperture_gate=area_change<=.01,measurements=tables,physical_purity_gate=all(tables[-1]["gates"].values()) and area_change<=.01)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for label in ("raw","sources","original","recovered","output"):p.add_argument(label,type=Path)
    p.add_argument("--refined",action="store_true")
    p.add_argument("--width",choices=(460,500),type=int,required=True);a=p.parse_args()
    a.output.write_text(json.dumps(analyze(a.raw,a.sources,a.original,a.recovered,a.width,refined=a.refined),indent=2,allow_nan=False)+"\n")
