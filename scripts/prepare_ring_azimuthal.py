"""Attach a passive angular field receiver to a hash-verified native traveling-wave or temporal-doublet ring."""
import argparse
import hashlib
import json
from pathlib import Path

from scripts.loaded_ring_x_registration import ROOT, digest
from scripts.replay_registered_ring import bind_tree, certificate, put

PROTOCOL = ROOT / "docs/verification/ring-frequency-azimuth-protocol.json"
RECEIVER = "scripts/ring_azimuthal_receiver.py"


def prepare(parent, data, long_doublet=False):
    parent, data = Path(parent).resolve(), Path(data).resolve()
    source = parent/"frozen"
    material = json.loads((parent/"certificate.json").read_bytes())
    revised = "static_qualification_sha256" in material
    protocol = (ROOT/"docs/verification/ring-long-azimuth-protocol.json") if long_doublet else PROTOCOL
    if long_doublet:
        parent_record=json.loads((ROOT/"docs/verification/ring-r24-duration.json").read_bytes())
        if (digest(parent/"certificate.json")!=parent_record["geometry_sha256"] or material.get("duration_scale")!=2
            or not parent_record["duration_only_test"]["all_physical_time_checks_pass"]):
            raise ValueError("The temporal doublet observer requires the measured doubled-duration r24 parent.")
    elif material != certificate(20, "matched" if revised else "registered"):
        raise ValueError("The observer requires the acquired registered r20 primary model.")
    bind_tree(parent,material)
    parent_manifest = json.loads((source/"vertical-manifest.json").read_bytes())
    files = {name:(source/name).read_bytes() for name in parent_manifest["files"]}

    def replace(name, original, revised):
        text = files[name].decode()
        if text.count(original) != 1:
            raise ValueError(f"Unexpected frozen numerical source at {name}.")
        files[name] = text.replace(original,revised).encode()

    worker = "scripts/calibrate_loaded_ring3d.py"
    replace(worker, "    def sample(carry, _, material_links=None):", """    if not reference:
        from scripts.ring_azimuthal_receiver import ANGLES, OFFSETS, receiver_grid
        observer_x,observer_y,observer_weights = [jax.device_put(v,target) for v in receiver_grid(g)]
    def sample(carry, _, material_links=None):""")
    replace(worker, "        return following,(jnp.stack(result),probes)", """        if not reference:
            angular=(new.H[2,observer_x,observer_y,shape[2]//2]*observer_weights).sum(axis=0)
            probes=jnp.concatenate((probes,angular.reshape(-1)))
        return following,(jnp.stack(result),probes)""")
    replace(worker, "ring_Hz=np.concatenate(probes),probe_xyz_grid", "ring_Hz=np.concatenate(probes)[:,:3],probe_xyz_grid")
    replace(worker, "    if not all(np.isfinite(v).all() for v in raw.values()):", """    if not reference:
        raw["azimuth_Hz"]=np.concatenate(probes)[:,3:].reshape(size,len(OFFSETS),ANGLES)
        raw["azimuth_theta_rad"]=np.arange(ANGLES)*2*np.pi/ANGLES
        raw["azimuth_radii_um"]=g["radius_um"]+np.asarray(OFFSETS)
    if not all(np.isfinite(v).all() for v in raw.values()):""")
    reciprocal = "scripts/reciprocal_ring_wall.py"
    name = "scripts/native_ring_matched_wall.py" if revised else "scripts/grating_cuda_identity.py"
    replace(reciprocal, "'"+name+"')", "'"+name+"','"+RECEIVER+"')")
    replace(reciprocal, "required=max(estimates)", "required=max(estimates)+128  # registered passive receiver headroom in MiB")
    files[RECEIVER]=(ROOT/RECEIVER).read_bytes()
    files[str(protocol.relative_to(ROOT))]=protocol.read_bytes()
    hashes = {n:hashlib.sha256(v).hexdigest() for n,v in files.items()}
    manifest = (json.dumps(dict(files=hashes,parent_sha256=digest(source/"vertical-manifest.json"),
                                observer_protocol_sha256=digest(protocol)),sort_keys=True)+"\n").encode()
    for name,payload in files.items():
        dest=data/"frozen"/name
        if not dest.resolve().is_relative_to((data/"frozen").resolve()):
            raise ValueError("Invalid frozen source path.")
        put(dest,payload)
    put(data/"frozen/vertical-manifest.json",manifest)
    cert=dict(material,frozen_sources_sha256=hashlib.sha256(manifest).hexdigest())
    put(data/"certificate.json",(json.dumps(cert,indent=2)+"\n").encode())
    if revised:
        for row in (parent/"wall").iterdir():
            if row.is_file() and row.suffix in (".npz",".json"):
                put(data/"wall"/row.name,row.read_bytes())
        if not list((data/"wall").glob("*.npz")):
            raise ValueError("The measured curved operator is missing.")
    return dict(model="revised" if revised else "original",parent_certificate_sha256=digest(parent/"certificate.json"),
                observer_certificate_sha256=digest(data/"certificate.json"),observer_protocol_sha256=digest(protocol),
                frozen_manifest_sha256=digest(data/"frozen/vertical-manifest.json"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent",type=Path)
    parser.add_argument("data",type=Path)
    parser.add_argument("--long-doublet",action="store_true")
    args=parser.parse_args()
    record=prepare(args.parent,args.data,args.long_doublet)
    put(args.data/"observer.json",(json.dumps(record,indent=2)+"\n").encode())
