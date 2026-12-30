"""Independent 633 nm transmission audit and processed midpoint checks.

Geist et al., J. Res. NIST 95 (1990), pp. 549–558. DOI 10.6028/jres.095.043.
Numeric observations from Tables 1–5, equations 1, 3, 6, 11, 12 and §4.3.
Publication in the US public domain per PMC4930019. No illustrations or source
documents included. Tables checked against the original scan and the PMC XML.
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts import forecast_si30 as f
from scripts.check_silicon_transfer import score


PDF = "https://nvlpubs.nist.gov/nistpubs/jres/095/jresv95n5p549_A1b.pdf"
PIN = "a56ac55e11ec3e553b30915e63b1a52a517b0976ba09c88b4e2443a23fe23f04"
FROZEN = "4cb1494c556976e90f02bdc0cc06900533a6415bd4a2d338413b2b99d3b956f2"
# Printed rows descend in k for transmittance and alpha, ascend for thickness.
import numpy as np
T = np.array([[802,778,824],[786,783,816],[766,768,800]])*1e-5
X = np.array([[12.87,12.75,12.69],[12.84,12.78,12.79],[12.89,12.88,12.81]])
A = np.array([[3114,3106,3090],[3114,3123,3128],[3099,3089,3081]])
# Interior 6x6 thickness matrix from Table 2. Row index n descending.
H = np.array([[1266,1280,1258,1260,1256,1224],[1282,1315,1283,1244,1266,1276],
              [1301,1279,1281,1254,1280,1288],[1279,1271,1296,1281,1279,1285],
              [1305,1295,1266,1302,1288,1250],[1290,1305,1314,1273,1258,1256]])/100
W = np.array([[0,3,1,0],[7,16,14,1],[11,16,16,3],[2,11,7,0]])
R, DH = .3454, .035  # reflectance per face and compression correction (µm)
SCALE = 633e-7/(4*np.pi)  # Converts intensity attenuation in cm^-1 to dimensionless k.


def average():
    # Table 3 rows descend in u, columns ascend in v. Use normalised weights once.
    blocks = np.lib.stride_tricks.sliding_window_view(H,(4,4))
    result = (blocks*W[::-1,::-1].T).sum(axis=(2,3))/108
    direct = [[sum(H[6-n,m-1]*W[2-(m-j-3),n-k-2]
                   for m in range(j+2,j+6) for n in range(k+2,k+6))/108
               for j in (-1,0,1)] for k in (1,0,-1)]
    np.testing.assert_allclose(result,direct,rtol=0,atol=1e-14)
    return result


def transmission(x,k):
    return (1-R)**2*np.exp(-4*np.pi*k*(x+DH)/.633)


def reduction(x):
    # Half of the least printed place, solely for a rounding consistency check.
    # Weighted thickness inherits at most 5 nm because the weights sum to one.
    def alpha(s):
        return 1e4*np.log((1-R+s*.00005)**2/(T-s*.000005))/(x+DH-s*.0055)
    a = alpha(0)
    np.testing.assert_allclose(transmission(x,a*SCALE),T,atol=1e-16,rtol=0)
    return dict(alpha_cm=a.tolist(),mean_k=float(a.mean()*SCALE),
                table5_rounding_overlap=((alpha(-1)<=A+.5)&(alpha(1)>=A-.5)).tolist())


def gates(truth,prediction,half):
    y,p,d = [np.atleast_1d(v).astype(float) for v in (truth,prediction,half)]
    r = score(y,p,d/y)
    if min(y-d)<=1e-4:
        raise ValueError("Below relative floor")
    def check(sign):
        v = y+d*sign
        return abs(p-v)<=np.minimum(.0005,v*.15)
    records = []
    for mask,key in [(check(0),"central_absolute_relative"),(check(-1)&check(1),"both_endpoints")]:
        np.testing.assert_array_equal(mask,np.all(r[key],axis=1))
        records.append("".join("1" if ok else "0" for ok in mask))
    return records


def reference(path, expected, nm):
    from zipfile import ZipFile

    if f.digest(path)!=expected:
        raise ValueError("Unrecognised ISFH data")
    with ZipFile(path) as z:
        lines = z.read("alphaSi_data.txt").decode("latin1").splitlines()
    start = lines.index("lambda [nm]\talpha [1/cm]\turel(alpha) k=2 [%]")+1
    stop = lines.index("lambda [nm]\tcT [1/K]",start)
    rows = [x.split() for x in lines[start:stop] if x.split() and x.split()[0].isdigit()]
    wave,alpha,u = np.array(rows,float).T
    idx = np.isin(wave,nm)
    np.testing.assert_array_equal(wave[idx],nm)
    k = alpha[idx]*nm*1e-7/(4*np.pi)
    np.testing.assert_allclose(np.exp(-2*np.pi*k*1000/nm)**2,np.exp(-alpha[idx]*1e-4),rtol=1e-14)
    return k,u[idx]/100


def assess(frozen,archive):
    if f.digest(frozen)!=FROZEN:
        raise ValueError("Unregistered prediction")
    d = json.loads(gzip.decompress(frozen.read_bytes()))
    if d["plan"]!=f.digest(f.PLAN) or d["targets"]!=f.TARGETS or d["code"]["forecast_si30.py"]!=f.digest(Path(f.__file__)):
        raise ValueError("Registration mismatch")
    weighted = average()
    readings = [X[::-1],weighted]
    raw = [reduction(x) for x in readings]
    if abs(3105*SCALE-.01564)>5e-6 or abs(A.mean()-3105)>.5:
        raise ValueError("Reported mean mismatch")
    nm = np.array(d["targets"][1:])
    truth,u = reference(archive,d["isfh"],nm)
    lo,hi = truth*(1-u),truth*(1+u)
    feasible = np.maximum(hi-.0005,.85*hi)<=np.minimum(lo+.0005,1.15*lo)
    rows = {}
    for label,group in d["models"].items():
        for name,v in group.items():
            k = v["k"][0]
            rows[label+"_"+name] = dict(
                fit=v["fit"]["qualified"] if "fit" in v else None,
                error=k-.01564,
                anchor=gates(.01564,k,.00031),
                means=[gates(r["mean_k"],k,.02*r["mean_k"]) for r in raw],
                peak_relative_t=[float(max(abs(transmission(x,k)/T-1).ravel())) for x in readings],
                midpoints=gates(truth,v["k"][1:],truth*u))
    return dict(plan=d["plan"],forecast=FROZEN,script=f.digest(Path(__file__)),isfh=d["isfh"],
                source=PDF,pdf_sha256=PIN,printed_alpha_mean_cm=float(A.mean()),
                scope="One p-type epitaxial Si film, nine overlapping sites. Temperature and coverage unspecified. "
                      "Use published k and limits. Recomputed means at 2% are sensitivity checks only. "
                      "Fixed measured reflectances. No phase, coherent etalon or spatial recalibration.",
                order="Tables 1 and 5 row order. First Table 4 by printed coordinates, then Eq. 12. "
                      "Masks central then both limits. Midpoints ascending. J Jellison, S Schinke (internal midpoints), G Green.",
                x_from_eq12_um=weighted.tolist(),reductions=raw,midpoint_nm=nm.tolist(),
                midpoint_endpoint_feasible=feasible.tolist(),models=rows)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("output",type=Path)
    a = p.parse_args()
    result = assess(f.DOC/"anchor-si30-forecast.json.gz",a.archive)
    f.save(a.output,result)
    print(result["models"])
