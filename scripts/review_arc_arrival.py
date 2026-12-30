"""Replay fixed slow and reflected path hypotheses without retiming the west cuts."""
import argparse
import json
from math import asin, pi
from pathlib import Path

import numpy as np

from scripts import review_ring_arc as arc

sha, require, load = arc.sha, arc.require, arc.old.load
PLAN = arc.run.PLAN.with_name("ring-arc-arrival-protocol.json")
CASES = (("S", "lower-only", "straight"), ("C1", "near-arc", "near-straight"),
         ("C2", "far-arc", "far-straight"))
GUARDS = ("upper6", "upper3", "echo6", "echo3")


def times(centre, m, y, height):
    ng = {24: 4.625129, 28: 4.543714}[m]
    radius = 3.1
    s = radius*asin(y/radius)
    return [centre+ng*(length-s)-width/.28 for length in (pi*radius,2*radius*asin(height/radius))
            for width in (6,3)]


def weighted_squares(a, b, w):
    """Squared relative E,H norm of a using the energy of b as the denominator."""
    def energy(x):
        x = x.reshape(len(x),2,-1)
        return np.einsum("tki,tki->tk", x, x)
    denom = w@energy(b)
    require(np.all(denom>0), "Empty control")
    return .5*np.sum((w@energy(a))/denom, axis=1)


def signed(a, b, m):
    return .5*np.real(np.sum(a[:,0]*b[:,3].conj()-a[:,1]*b[:,2].conj(), axis=(1,2)))/m**2


def split(t, guard, kernel, raw, scales, whole, m):
    # Each wave has its own incident phasor. A spectral cut is linear in
    # each field before interference, not in the spectral power.
    a,b = raw
    before = t < guard
    require(before.any() and not before.all(), "Missing time interval")
    def part(mask):
        terms = []
        for f,scale in zip(raw,scales,strict=True):
            flat = f.reshape(len(f), -1)
            k = kernel*mask
            v = (k.real@flat + 1j*(k.imag@flat))/scale[:,None]
            terms.append(v.reshape(len(kernel), *f.shape[1:]))
        return terms[0]-terms[1]
    early, late = part(before), part(~before)
    A,B = whole
    np.testing.assert_allclose(early+late,A-B,atol=1.e-13,rtol=1.e-9)
    spectral = arc.seam.measures(B+early, B, m)
    delta = signed(late, B+early, m)+signed(B+early, late, m)+signed(late, late, m)
    np.testing.assert_allclose(spectral[:,2]+delta, signed(A,A,m),atol=1e-15,rtol=1e-9)
    w = abs(kernel[:18])**2/(t[1]-t[0])
    raw_delta = a-b
    cut = b.copy()
    cut[before] = a[before]
    pulse = arc.seam.measures(cut, b, m, w)
    dq = 2*(signed(a,a,m)-signed(b,b,m))
    np.testing.assert_allclose(pulse[:,2]-pulse[:,3], w[:,before]@dq[before],atol=1e-15,rtol=1e-9)
    np.testing.assert_allclose(pulse[:,2]+w[:,~before]@dq[~before], w@(2*signed(a,a,m)),atol=1e-15,rtol=1e-9)
    full = weighted_squares(raw_delta, b, w)
    require(np.all(full>0), "Undefined residual fraction")
    fraction = weighted_squares(cut-b, b, w)/full
    np.testing.assert_allclose(pulse[:,1]**2, fraction*full,atol=1e-15,rtol=1e-9)
    return np.vstack((spectral,pulse)), fraction


def failed(values):
    require(np.isfinite(values).all() and (values[:,3]!=0).all(), "Undefined comparison")
    return np.any(abs(values[:,:2]) > [.05,.15], axis=1)


def counts(mask, misses, new, before, fraction):
    def block(select):
        return [int(x.sum()) for x in (select,select & misses,select & misses & new,select & misses & before)]
    values = fraction[mask[36:] & misses[36:]]
    return [block(mask & (np.arange(54)<36)),block(mask & (np.arange(54)>=36)),
            [float(min(values)),float(max(values))] if len(values) else None]


def examine(fields, refs, case, y, pin, row):
    m = case["mesh"]
    t = refs["straight"]["time_um_c"]
    kernel, w = arc.kernels(t, case)
    raw, scales, spectrum = {}, {}, {}
    for label,device,ref in CASES:
        x = fields[device].astype(float)-fields[ref]
        raw[label] = x
        inc = np.array([arc.old.fit.incident(refs[ref], wave) for wave in arc.old.fit.WAVES])
        np.testing.assert_allclose(inc, [complex(*v) for v in row["incident_ri"][ref]], atol=0,rtol=1e-12)
        scales[label] = np.repeat(inc,18)
        spectrum[label] = arc.transform(x, kernel, scales[label])
    eligible = np.array(list(row["status"]+row["status"][:18]))!="-"
    isolated = eligible & np.tile(row["isolated"],3)
    end = np.tile([(case["centre_um_c"]+d)+h for h,d in arc.old.windows],3)
    detail, summary = [], []
    for pair, previous in zip(arc.PAIRS[1:],pin,strict=True):
        a,b = pair.split("/")
        original = np.vstack([arc.seam.measures(group[a], group[b], m, weights)
                              for group,weights in ((spectrum,None),(raw,w))])
        np.testing.assert_allclose(original, previous,rtol=1e-9,atol=1e-14)
        misses = failed(original)
        guards = times(case["centre_um_c"],m,y,2. if a=="C2" else 1.5)
        pair_rows, stats = [], []
        for g in guards:
            cut, fraction = split(t,g,kernel,(raw[a],raw[b]),(scales[a],scales[b]),(spectrum[a],spectrum[b]),m)
            new = failed(cut)
            np.testing.assert_allclose(cut[end<=g],original[end<=g],rtol=1e-8,atol=1e-13)
            stats.append([counts(mask,misses,new,end<=g,fraction) for mask in (eligible,isolated)])
            pair_rows.append([cut.tolist(),fraction.tolist()])
        summary.append(dict(pair=pair,guards=guards,counts=stats))
        detail.append(pair_rows)
    return summary,detail


def run(folder):
    parent = PLAN.with_name("ring-arc.json.gz")
    plan = json.loads(PLAN.read_bytes())
    prior = load(parent)
    require(sha(parent)==plan["parent"] and sha(PLAN.with_name("ring-junction-protocol.json"))==plan["launch"]
            and sha(arc.__file__)==prior["script"] and sha(arc.run.__file__)==prior["worker"]
            and sha(arc.run.PLAN)==prior["protocol"] and sha(folder/"full.json.gz")==prior["full"]
            and sha(arc.PARENT)==json.loads(arc.run.PLAN.read_bytes())["parent"], "Changed parent")
    stages = load(arc.PARENT)["stages"]
    full, rows = [], []
    for j,(c,row,saved) in enumerate(zip(load(arc.old.box.OUTPUT)["records"],prior["records"],
                                          load(folder/"full.json.gz"),strict=True)):
        m = c["mesh"]
        require(m==row["mesh"]==(24,28)[j], "Mesh")
        cuts,refs,info = arc.capture(folder,c,stages[3*j:3*j+3])
        require(info==prior["stages"][4*j:4*j+4], "Changed acquisition")
        data = np.array(saved, float)
        for i,y in enumerate(prior["planes_um"]):
            for k,(u,z) in enumerate(([slice(*v) for v in c["crop"]], [slice(None)]*2)):
                fields = {key:x[:,i,:,u,z] for key,x in cuts.items() if key!="open"}
                summary, detail = examine(fields,refs,c,y,data[1:,i,k],row)
                rows.append(dict(mesh=m,y_um=y,crop=("narrow","wide")[k],pairs=summary))
                full.append(detail)
                if y==0:
                    print(m,k, [p["counts"][0][0] for p in summary], flush=True)
                del fields
        del cuts
    out = folder/"arrival.json.gz"
    arc.old.write(out,full)
    return dict(rows=rows,plan=sha(PLAN),script=sha(__file__),parent=sha(parent),full=sha(out),guards=GUARDS,
                order="Counts by guard, primary then isolated. Spectrum, pulse and pulse residual fraction range "
                      "on original misses. Each quartet: eligible, original misses, still miss, gate ends by guard "
                      "among original misses. Full: row/pair/guard, cut metrics like parent, squared fractions.")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    arc.old.write(args.output,run(args.folder))
