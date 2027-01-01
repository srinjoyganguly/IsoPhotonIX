"""Check the original thermal-grating blocks and retain all normalisation failures."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from scripts import collect_mat01 as s
p, g = s.p, s.p.g


def pack(array):
    return np.packbits(array).tobytes().hex()


def one(fields,reference,kernel,obs):
    spectrum = np.array([complex(*x[:2]) for x in reference[0][1:]])
    previous = np.array(reference[1])[0]
    field_error = abs(fields[:,39]*(1-p.w.Q**2)**.25-spectrum).max()/abs(spectrum).max()
    values = s.power(kernel,fields)
    # Angular rule x stop/shift x admitted orders x time rule x K x background x test.
    curves,positive,errors = s.profiles(values,obs)
    if not positive[:,:,2].all():
        raise ValueError("Lost isolated first order")
    isolated_error = abs(curves[:,:,2]-previous).max()
    ordinary = abs(fields[0,38])**2*kernel[:2,:,0,38,38].real
    hot = abs(fields[-1,39])**2*kernel[:2,:,0,39,39].real
    if not np.all(hot>0):
        raise ValueError("Dark hot signal")
    return curves,positive,errors,ordinary/hot,[field_error,isolated_error,abs(np.diff(values,axis=3)).max()]


def compare(samples,errors,raw_checks,quadrature):
    curves,valid,miss,cold,checks = map(np.stack,zip(*samples))
    # Retain the original validity mask. Never quote an apparent error where a
    # background-subtracted reference is nonpositive.
    mask = valid.all(axis=0)
    difference = abs(curves[0]-curves[1]).max(axis=(-1,-2))
    mesh = mask & (difference<=.001)
    angle = abs(curves[:,0]-curves[:,2]).max(axis=(-1,-2))
    angle_ok = valid[:,0]&valid[:,2]&(angle<=.001)
    timed = abs(curves[:,:,:,:,0]-curves[:,:,:,:,1]).max(axis=(-1,-2))
    time_ok = valid.all(axis=4)&(timed<=.001)
    controls = np.array([np.all(checks<=[1e-10,.001,1e-9]),np.all(raw_checks<=[1e-10,1e-8]),
                         np.max(quadrature)<=1e-9])
    stable = mesh.all(axis=3)&time_ok.all(axis=0)&np.all(controls)
    vector = stable[0]&stable[2]&angle_ok.all(axis=(0,3))
    precise = np.stack((vector,stable[1]))
    accepted = valid & (miss<=.05)
    success = accepted.all(axis=(0,4))
    failure = (~accepted).all(axis=(0,4))
    # Both meshes and integrations must agree on a pass or failure.
    def coherent(decision):
        return np.stack((decision[0]&decision[2],decision[1])) & precise
    full = coherent(success)[:,:,0]
    block = coherent(failure)[:,:,1]
    mimic = full&block
    clean = np.max(cold,axis=0)<=.01
    qualified = mimic&clean[...,None]
    pairs = precise[:,:,0]&precise[:,:,1]
    errors.append(dict(curves=curves,valid=valid,miss=np.where(valid,miss,np.nan),cold=cold,
                       stable=precise,mimic=mimic,clean=clean))
    both = valid[:,0]&valid[:,2]
    maxima = [np.max(difference[mask]),np.max(angle[both]),np.max(timed[valid.all(axis=4)])]
    return dict(checks=np.max(checks,axis=0),maxima=maxima,verified=controls,
                positive=pack(valid),within=pack(accepted),stable=pack(precise),
                full=pack(full),mimic=pack(mimic),clean=pack(clean),
                compared=pairs.sum(axis=1),counts=mimic.sum(axis=1),low_leak=qualified.sum(axis=1))


def review(root,details,paper):
    prior,_ = p.history()
    if g.digest(details)!=prior["detail"]:
        raise ValueError("Original angular amplitudes")
    reference = json.loads(gzip.decompress(details.read_bytes()))
    obs = p.prev.observations(paper)[2]
    kernel,quadrature = s.forms()
    rows,raw,keys,checks = [],[],[],[]
    for i,case in enumerate(p.cases()):
        file = root/f"field{i}.npz"
        fields,aux = p.read(file,case)
        keys.append(g.digest(file))
        checks.append(aux)
        if not i%2:
            samples = []
        samples.append(one(fields,reference[i],kernel,obs))
        if i%2:
            record = compare(samples,raw,np.array(checks[-2:]),quadrature)
            rows.append(record)
            print(case,record["counts"],record["low_leak"],flush=True)
    path = root/"profiles.npz"
    with path.open("xb") as out:
        np.savez_compressed(out,**{k:np.stack([d[k] for d in raw]) for k in raw[0]})
    return dict(plan=p.PIN,source=g.digest(p.__file__),collection=g.digest(s.__file__),
                review=g.digest(__file__),inputs=keys,profiles=g.digest(path),rows=rows,
                optics=np.max(checks,axis=0),kernel=np.max(quadrature,axis=0),
                static=prior["static_pass"],available=prior["available"])


if __name__=="__main__":
    record = review(*map(Path,sys.argv[1:4]))
    raw = json.dumps(record,default=lambda x:x.tolist(),allow_nan=False,separators=(",",":"))
    with Path(sys.argv[4]).open("xb") as out:
        out.write(gzip.compress(raw.encode(),mtime=0))
