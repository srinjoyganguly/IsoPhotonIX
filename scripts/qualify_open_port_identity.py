"""Check physically tracked open-port labels and gauge-invariant changes from the original absorber."""
import argparse
import json
from pathlib import Path

import numpy as np
from qualify_weak_port_window import common, digest, normalized

PROTO=Path("docs/verification/vector-eme-open-port-identity-protocol.json")
ORIGINAL=Path("docs/verification/vector-eme-near-cutoff-window.json")


def evaluate(raw,baseline):
    cases=[]
    for span,reference in ((6.,baseline),(7.5,raw/"w7.5-p0.5")):
        candidate=raw/"recovered"/f"w{span}-p0.75";previous=raw/f"w{span}-p0.75"
        meta=json.loads((candidate/"metadata.json").read_bytes());native=meta["wavelengths"][0]
        if meta["reference_planes_x_um"]!=[-20.,20.] or meta["config"]["pml_um"]!=.75 or meta["config"]["mode_count"]!=3:
            raise ValueError("Recovery changed the signed project planes, absorber or requested port count.")
        with np.load(reference/"arrays.npz",allow_pickle=False) as src, np.load(candidate/"arrays.npz",allow_pickle=False) as got:
            index=got["beta"][0]*1.55/(2*np.pi);rindex=src["beta"][0]*1.55/(2*np.pi)
            s=got["S"][0];sref=src["S"][0]
            phases=[];ports=[]
            for side in range(2):
                for mode in range(3):
                    def joint(f):
                        return np.concatenate([normalized(f[k][side,mode,1:]).ravel() for k in ("E","H")])/np.sqrt(2)
                    score=np.vdot(joint(src),joint(got));angle=float(np.angle(score));phases.append(angle)
                    m=native["modes"][side][mode];identity=m["open_port_identity"]
                    if identity["tangential_EH_overlap"]<.95 or identity["margin_over_other_seeds"]<.05 or m["pml_intensity_fraction"]>.5:
                        raise ValueError("A physical output port did not meet the registered seed identity.")
                    ports.append(dict(side=side,ordinal=mode+1,seed_identity=identity,same_mode_overlap_across_absorbers=float(abs(score)),
                        overlap_gauge_angle_rad=angle,neff=[index[side,mode].real,index[side,mode].imag],
                        reference_neff=[rindex[side,mode].real,rindex[side,mode].imag],pml_intensity_fraction=m["pml_intensity_fraction"],
                        native_eigen_residual=m["residual"],continuity=native["native_continuity_residuals"][0][side*3+mode]))
            rot=np.exp(1j*np.array(phases))
            aligned=rot[:,None]*s*rot.conj()[None,:]
            for i,port in enumerate(ports):
                j=(i+3)%6
                r,t=aligned[i,i],aligned[j,i]
                port.update(measured_through=[s[j,i].real,s[j,i].imag],measured_reflection=[s[i,i].real,s[i,i].imag],
                    common_field_gauge_through=[t.real,t.imag],common_field_gauge_reflection=[r.real,r.imag],
                    complex_through_change=float(abs(t-sref[j,i])),complex_reflection_change=float(abs(r-sref[i,i])),
                    gates=dict(identity=port["same_mode_overlap_across_absorbers"]>=.95,continuity=port["continuity"]<=.10,
                               pml_intensity=port["pml_intensity_fraction"]<=.005,residual=port["native_eigen_residual"]<=1e-7))
        cases.append(dict(window_um=span,reference_pml_um=.5,recovered_pml_um=.75,ports=ports,
            arrays_sha256=digest(candidate/"arrays.npz"),metadata_sha256=digest(candidate/"metadata.json"),
            original_failed_label_arrays_sha256=digest(previous/"arrays.npz"),physical_thinner_absorber_sha256=digest(reference/"arrays.npz"),
            native_cpu_seconds=meta["timings"]["total_s"],overall=native["gates"]))
    return dict(protocol_sha256=digest(PROTO),original_sha256=digest(ORIGINAL),cases=cases,
        gauge="Coefficient comparisons use only the signed tangential modal-field phase at each physical port. Original unrotated coefficients are retained. No phase was fitted to transmission or reflection.",
        qualification="Physical modal identity and signed field continuity are separate. The near-cutoff third-port scattering remains withheld when continuity exceeds 0.10.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path);p.add_argument("baseline",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(evaluate(a.raw,a.baseline),separators=(",",":"),allow_nan=False)+"\n")
