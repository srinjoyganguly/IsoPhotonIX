"""Resolve the signed axial power balance from archived native Yee fields."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

if __package__:
    from .reduce_lossy_target import K0, balanced, identity, difference
else:
    from reduce_lossy_target import K0, balanced, identity, difference

RULE = Path("docs/verification/vector-lossy-balance-protocol.json")


def terms(e, h, eps, r):
    """Return material, y and z rates per um and the unstretched null controls.

    For direction j with cyclic components (j,a,b), curl(E)_b contains +d_j E_a
    and curl(E)_a contains -d_j E_b. Periodic summation by parts cancels the
    forward/backward pair before any stretching. D is twice the real axial
    flux divided by the common cell area, so the rates are power rates.
    """
    d = float((e[1]*h[2].conj()-e[2]*h[1].conj()).real.sum())
    if not np.isfinite(d) or d <= 0:
        raise ValueError("Unresolved forward power.")
    material = float(K0*(eps.imag*abs(e)**2).sum()/d)
    rates, null = [], []
    for j, a, b in ((1, 2, 0), (2, 0, 1)):
        axis = j-1
        node = np.arange(e.shape[j])/r-1.5
        def correction(u):
            depth = np.clip((abs(u)-1.1)/.4, 0., 1.)
            return np.expand_dims(1/(1+3j*depth**3)-1, 1-axis)
        forward = (np.roll(e, -1, axis=j)-e)*r
        backward = (h-np.roll(h, 1, axis=j))*r
        fe = h[b].conj()*forward[a]-h[a].conj()*forward[b]
        fh = e[b]*backward[a].conj()-e[a]*backward[b].conj()
        null.append(float((fe-fh).real.sum()/d))
        rates.append(float((correction(node+.5/r)*fe-correction(node).conj()*fh).real.sum()/d))
    return dict(power=d/(2*r*r), material=material, stretch_yz=rates, periodic_yz=null,
                reconstructed=material+sum(rates))


def aperture(e, h, r):
    """Bilinear interpolation on the four distinct transverse Yee lattices."""
    def sample(v, yhalf, zhalf):
        y = np.linspace(-1., 1., 81)*r + 1.5*r - .5*yhalf
        z = np.linspace(-.6, .6, 49)*r + 1.5*r - .5*zhalf
        i, j = y.astype(int), z.astype(int)
        vertical = v[:, j]*(1-z+j) + v[:, j+1]*(z-j)
        return vertical[i]*(1-y+i)[:, None] + vertical[i+1]*(y-i)[:, None]
    return np.stack((sample(e[1],1,0), sample(e[2],0,1), sample(h[1],0,1), sample(h[2],1,0)))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def audit(step, basis):
    prior = RULE.with_name("vector-lossy-default-refinement.json")
    if digest(prior) != json.loads(RULE.read_bytes())["prior_sha256"]:
        raise ValueError("Native archive catalogue changed.")
    tracker, cases = {}, []
    for c in json.loads(prior.read_bytes())["cases"]:
        r = c["resolution"]
        folder = basis if r == 40 else step/"fine-shared-tensor/native"
        data, fields = [], []
        for k, obs in zip((0., .001), c["observations"], strict=True):
            file = folder/f"r{r}-w3.0-p0.4-k{k}"/"fields.npz"
            if digest(file) != obs["native_archive_sha256"] or obs["k"] != k:
                raise ValueError("Different modal fields.")
            with np.load(file, allow_pickle=False) as raw:
                e, h, eps = raw["E"][0], raw["H"][0], raw["eps"]
                beta = complex(raw["beta"][0])
            if (any(x.shape != (3, 3*r, 3*r) for x in (e,h,eps))
                    or abs(beta-K0*complex(*obs["native_n"])) > 1e-12):
                raise ValueError("Physical mesh or propagation constant changed.")
            row = terms(e, h, eps, r)
            residual = row["reconstructed"]-2*beta.imag
            fields.append(aperture(e, h, r))
            if r == 40:
                tracker[k] = fields[-1]
            passed = (abs(row["power"]-1) <= 1e-10 and abs(residual) <= 1e-10
                      and max(map(abs, row["periodic_yz"])) <= 1e-11
                      and (row["material"] > 0 if k else row["material"] == 0))
            data.append(dict(k=k, fields_sha256=obs["native_archive_sha256"], **row,
                             index_rate=2*beta.imag, residual=residual, balance_pass=passed,
                             tracker_overlap=balanced(tracker[k], fields[-1])))
        pair = balanced(*fields)
        ok = identity([pair, *(d["tracker_overlap"] for d in data)])
        increment = data[1]["index_rate"]-data[0]["index_rate"]
        cases.append(dict(res=r, stages=data, pair_overlap=pair, identity=ok,
                          increment=increment if ok else None,
                          material_check=difference(data[1]["material"], increment, ok, .05)))
    if [c["res"] for c in cases] != [40, 56, 80]:
        raise ValueError("Incomplete mesh series.")
    return dict(protocol_sha256=digest(RULE), source_sha256=digest(Path(__file__)),
                units="inverse um except power and overlap", cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("step", "basis", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    report = audit(args.step, args.basis)
    with args.output.open("xb") as stream:
        stream.write(gzip.compress(json.dumps(report, separators=(",", ":"), allow_nan=False).encode(), mtime=0))
