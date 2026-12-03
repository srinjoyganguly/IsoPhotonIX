"""Check bilateral transmission in the measured Lorentz metric, without fitting port phases."""
import argparse
import json
from pathlib import Path

import numpy as np

from analyze_third_meep_straight import anchored_basis
from check_third_meep_source import digest,external
from measure_open_vector_step_meep import APERTURES,area_file


def pair(z):
    return [float(z.real),float(z.imag)]


def coefficient(eh,weights):
    """Half the unconjugated axial electric/magnetic surface product for one positive-x mode."""
    ey,ez,hy,hz=eh
    return .5*np.sum(weights*(ey*hz-ez*hy))


def compare(t,reverse,left,right):
    a=right*t;b=left*reverse
    scale=max(abs(a),abs(b))
    if scale<=1e-10:raise ValueError("The measured reciprocity weights vanish.")
    residual=abs(a-b)/scale
    # Independent change of port gauges. Each term must acquire the same overall factor.
    ph=np.exp(1j*np.array([.31,-.24]))
    changed=(right*ph[1]**2*(t*ph[0]/ph[1]),left*ph[0]**2*(reverse*ph[1]/ph[0]))
    if max(abs(np.array(changed)-ph.prod()*np.array([a,b])))>1e-10:
        raise ValueError("Lorentz diagnostic depends on the arbitrary modal phase reference.")
    return dict(C500=pair(left),C460=pair(right),forward_t=pair(t),reverse_t=pair(reverse),
                raw_complex_delta=float(abs(t-reverse)),relative_complex_CS_asymmetry=float(residual),
                weighted_phase_difference_rad=float(np.angle(a/b)),weighted_magnitude_difference=float(abs(a)-abs(b)))


def run(time_domain,old,r32,step_file,matched):
    study=json.loads(step_file.read_bytes());fine=json.loads(matched.read_bytes())
    if study["matched_EME_sha256"]!=digest(matched) or fine["original_matrix_sha256"]!=digest(old/"arrays.npz"):
        raise ValueError("Reciprocity requires the two originally identified native port bases.")
    native=[]
    for ap in APERTURES:
        weights={}
        for width in (500,460):
            f=time_domain/f"THIRD-{width}-{width}"
            raw_file=f/area_file(ap)
            source=next(v for v in study["meep"] if v["widths_nm"]==[width,width])
            if source["field_archives"][raw_file.name]!=digest(raw_file):
                raise ValueError("The physical Lorentz weight uses a different propagated source.")
            with np.load(raw_file,allow_pickle=False) as a:
                template=external(old,width/1000,a["y"])[2]
                basis,_=anchored_basis(a["fields"],a["weights"],template)
                weights[width]=coefficient(basis,a["weights"])
        transfer=[complex(*s["planes"][0]["t"]) for s in study["apertures"][str(ap)]["step"]]
        native.append(dict(aperture_um=ap,**compare(*transfer,weights[500],weights[460])))
    C=[]
    for j,width in enumerate((500,460)):
        group=[]
        for i in range(3):
            rec=fine["native_modes"][j*3+i]
            path=r32/f"side{j}-mode{i+1}"/"fields.npz"
            if rec["arrays_sha256"]!=digest(path):raise ValueError("A matched EME port field changed.")
            with np.load(path,allow_pickle=False) as a:
                gauge=complex(*rec["phase_gauge"])
                group.append(np.concatenate([a["E"][1:],a["H"][1:]])*gauge)
        # Cjk = 1/2 int e_j cross h_k for the forward power orientation.
        C.append(np.asarray([[coefficient(np.concatenate([e[:2],h[2:]]),1/32**2) for h in group] for e in group]))
    Cfull=np.zeros((6,6),complex)
    Cfull[:3,:3],Cfull[3:,3:]=C
    m=next(v for v in fine["measured"] if v["plane_um"]==1.25)
    S=np.array(m["S_re"])+1j*np.array(m["S_im"])
    cs=Cfull@S
    return dict(step_sha256=digest(step_file),matched_EME_sha256=digest(matched),wavelength_um=1.55,
        reference_planes_um=[-1.25,1.25],native_apertures=native,
        EME=dict(**compare(S[5,2],S[2,5],C[0][2,2],C[1][2,2]),
                 maximum_relative_offdiagonal_C=float(abs(Cfull-np.diag(Cfull.diagonal())).max()/abs(Cfull.diagonal()).max()),
                 full_relative_CS_frobenius_asymmetry=float(np.linalg.norm(cs-cs.T)/np.linalg.norm(cs))),
        normalization="Raw field-projected t in the registered real-power-normalized port gauge. Each positive-x C is one half of the unconjugated native E-cross-H surface integral. Finite-aperture FDTD uses the actually propagated single mode at each port. Full EME additionally checks all three modes on each side.",
        source="https://doi.org/10.1103/PhysRevA.87.013838",
        limitation="Diagnostic for these measured port spaces. The finite-aperture scalar projection excludes other guided or radiation fields. Original power, reflection and interface limits remain in place.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("native_fdtd","original_eme","matched_fields","step","matched","output"):p.add_argument(name,type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.native_fdtd,a.original_eme,a.matched_fields,a.step,a.matched),indent=2,allow_nan=False)+"\n")
