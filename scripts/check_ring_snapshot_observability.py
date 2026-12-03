"""Check whether captured electric-field planes identify two independent complex residues."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.loaded_ring_x_registration import digest


def design(times, branches):
    """Map four real residue coordinates to real E(t) for two known damped poles."""
    elapsed=times-times.min()
    columns=[]
    for branch in branches:
        lam=.001*np.mean(branch["wavelength_range_nm"])
        quality=np.mean(branch["q_range"])
        omega=2*np.pi/lam
        evolution=np.exp((-omega/(2*quality)-1j*omega)*elapsed)
        columns.extend((evolution.real,-evolution.imag))
    return np.stack(columns,axis=1)


def angular(theta,m):
    basis=np.stack((np.exp(1j*m*theta),np.exp(-1j*m*theta)),axis=1)
    s=np.linalg.svd(basis,compute_uv=False)
    return float(s[0]/s[-1])


def review(short,long,identification):
    measured=json.loads(identification.read_bytes())
    if digest(long)!=measured["field_sha256"]:
        raise ValueError("Temporal identification and full-plane source must be the same physical acquisition.")
    sources=[];originals={};immutable=True;switch=[]
    for path in (short,long):
        native=json.loads(path.with_suffix(".json").read_bytes())
        if native["arrays_sha256"]!=digest(path):
            raise ValueError("A saved plane archive differs from its native receipt.")
        switch.append(native["native"]["source_switch_end_um_c"])
        with np.load(path,allow_pickle=False) as z:
            t=z["snapshot_times_um_c"];planes=z["E_midplane_snapshots"]
            for instant,plane in zip(t,planes):
                if float(instant) in originals:
                    immutable &= np.array_equal(originals[float(instant)],plane)
                else:
                    originals[float(instant)]=plane.copy()
        sources.append(dict(archive_sha256=digest(path),native_id=native["native"]["performance"]["acquisition_id"],
                            snapshot_times_um_over_c=t.tolist()))
    if not immutable or switch[0]!=switch[1]:
        raise ValueError("The native electric field at a shared timestamp or source timing changed.")
    eligible=np.array(sorted(t for t in originals if t>max(switch)))
    matrix=design(eligible,measured["conditioned_pair_branches"])
    _,s,vh=np.linalg.svd(matrix,full_matrices=True)
    rank=int(np.linalg.matrix_rank(matrix))
    error=float(np.linalg.norm(matrix@vh[-1])/np.linalg.norm(matrix))
    # Normalizing each temporal row isolates its phase geometry from the physical decay.
    row_normalized=matrix/np.linalg.norm(matrix,axis=1,keepdims=True)
    t=np.asarray(measured["ring_Hz_angles_rad"])
    dense=2*np.pi*np.arange(128)/128
    spatial={}
    for m in range(18,31):
        spatial[str(m)]=dict(existing_three=angular(t,m),dense_128=angular(dense,m),
                             even_64=angular(dense[::2],m),odd_64=angular(dense[1::2],m))
    counts=[b["stable_hz_phases"] for b in measured["conditioned_pair_branches"]]
    return dict(method_sha256=digest(Path(__file__)),signed_doublet_receipt_sha256=digest(identification),
        native_fields=sources,source_switched_off_um_over_c=switch[0],duplicate_snapshots_bit_exact=bool(immutable),
        postdrive_times_um_over_c=eligible.tolist(),postdrive_design_shape=list(matrix.shape),matrix_rank=rank,
        real_residue_dimensions=4,guaranteed_nullity=4-rank,unobservable_unit_vector=vh[-1].tolist(),
        relative_null_response=error,singular_values=s.tolist(),row_normalized_singular_values=np.linalg.svd(row_normalized,compute_uv=False).tolist(),
        eligible_Hz_phases_by_branch=counts,angular_singular_value_condition_by_order=spatial,
        measured_phase_identity_qualified=bool(rank==4 and all(c>=2 for c in counts)),
        scope="Local real electric-plane residues for two known damped temporal poles. Each vector field component has independent unknown complex spatial residues. A common unknown broadband background only increases ambiguity. Angular matrix conditions describe a hypothetical passive signed Hz sampling design; they are independent of optical power and do not constitute a measured mode decomposition.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("short","long","identification","output"):p.add_argument(name,type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(review(a.short,a.long,a.identification),indent=2,allow_nan=False)+"\n")
