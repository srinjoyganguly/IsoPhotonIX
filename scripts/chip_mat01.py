"""Score coordinate-matched racetrack channel assignment with uncertain detector identities."""
from fractions import Fraction
import gzip
from hashlib import file_digest, sha256
import io
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import numpy as np

from scripts import wafer_mat01 as w

PIN = "5bcc99e1621cb65f408414d95a1f370e62e5e806dc0f202bf3a3f6115a6b96bf"
ROOT = "SiEPIC_A1_371_Rings_New"
FOLDER = ROOT+"/19/dry test/2013.10.13@16.33"
COUNT = 371


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def archive(root,j):
    plan = json.loads(w.checked(w.DOC/"chip-mat01-plan.json",PIN))
    meta = json.loads(w.checked(w.DOC/"chip-mat01-source.json",plan["source"]))
    w.checked(Path(w.__file__),meta["parent"])
    src = meta["sources"][j]
    path = root/src["archive"]
    if path.stat().st_size!=src["bytes"] or digest(path)!=src["sha256"]:
        raise ValueError("Archive changed")
    return ZipFile(path)


def point(x,y):
    a,b = Fraction(x)*1000,Fraction(y)*1000
    if a.denominator!=1 or b.denominator!=1:
        raise ValueError("Unrepresentable location")
    return int(a),int(b)


def identity(folder):
    with archive(folder,2) as z:
        info = z.read(ROOT+"/"+ROOT+".txt").decode().splitlines()
    points = []
    for line in info:
        if not line or line.startswith("%"):
            continue
        x,y,*v = line.split(",")
        if v!=["TE","1550","align",f"AlignGC1_Ring_{len(points)+1}","align"]:
            raise ValueError("Unexpected ID")
        points.append(point(x,y))
    if len(points)!=COUNT or len(set(points))!=COUNT:
        raise ValueError("Site count")
    return np.array(points,np.int64)


def paths(z):
    return [s for s in z.namelist() if not s.startswith("__MACOSX/") and s.endswith(".mat")]


def scans(folder,xy,test):
    from scipy.io import loadmat
    with archive(folder,2 if test else 0) as z:
        files = paths(z)
        if len(set(files))!=COUNT or len(files)!=COUNT:
            raise ValueError("Scan count")
        if test:
            order = [FOLDER+f"/AlignGC1_Ring_{i+1}/Scan1.mat" for i in range(COUNT)]
        else:
            lookup = {}
            for name in files:
                match = re.fullmatch(r"outputAlignGC1_Ring_x([0-9.]+)_y([0-9.]+)\.mat",Path(name).name)
                if not match:
                    raise ValueError("No coordinates")
                lookup[point(*match.groups())] = name
            order = [lookup[tuple(p)] for p in xy]
        if set(files)!=set(order):
            raise ValueError("Correspondence")
        power = []
        for name in order:
            data = loadmat(io.BytesIO(z.read(name)),simplify_cells=True,
                           variable_names=["scanResults"] if test else ["wavelengths","power_matrix"])
            if test:
                x = np.array([v["Data"] for v in data["scanResults"]])
                if x.shape!=(4,12001,2):
                    raise ValueError("Unexpected scan")
                nm = x[:,:,0]
                p = x[:,8400:9601,1]
                error = abs(nm-(1460000+10*np.arange(12001))*.001).max()
            else:
                if data["power_matrix"].shape!=(10000,2) or data["wavelengths"].shape!=(10000,):
                    raise ValueError("Unexpected scan")
                p = data["power_matrix"][4400:5601].T
                error = abs(data["wavelengths"]*1e9-(1500000+10*np.arange(10000))*.001).max()
            if not error<=1e-6:
                raise ValueError("Grid")
            power.append(p)
    return np.array(power).transpose(1,0,2)


def gallery(power,linear):
    invalid,events = [],[]
    for p in power:
        bad = not np.isfinite(p).all() or (linear and p.min()<=0)
        if not bad:
            z = 10*np.log10(p)+30 if linear else p
            bad = z.max()>=100
        invalid.append(bad)
        events.append([[],[]] if bad else [w.dips(z),w.dips(np.convolve(z,[.25,.5,.25],"same"))])
    return np.array(invalid),events


def decisions(events):
    def pilot(row):
        return min((v for v in row if abs(v)<=400),key=lambda x:(abs(x),x),default=None)
    def passed(row,centre):
        return centre is not None and any(abs(x-centre)<=30 for x in row)
    return np.array([[[passed(row,c) for row in records]
                      for c in [*(pilot(line) for line in records),0]]
                     for records in zip(*events,strict=True)])


def choices(xy,valid):
    # Lexicographic pairs. Prefer the compact control on a joint-score tie.
    d = ((xy[:,None,:]-xy[None,:,:])**2).sum(2)
    j,k = np.triu_indices(len(xy),1)
    edges = d[j,k]
    pairs,compact = [],[]
    for i,row in enumerate(valid):
        allow = (j!=i)&(k!=i)
        both = allow&row[j]&row[k]
        diameter = np.maximum(edges,np.maximum(d[i,j],d[i,k]))
        for store,mask in ((pairs,both if both.any() else allow),(compact,allow)):
            ix = np.argmin(np.where(mask,diameter,np.iinfo(np.int64).max))
            store.append((j[ix],k[ix]))
    return np.array(pairs),np.array(compact)


def disjoint(pairs):
    used,chosen = set(),[]
    for i,(a,b) in enumerate(pairs):
        sites = {i,a,b}
        if not sites&used:
            chosen.append(i)
            used.update(sites)
    return chosen


def mask(y):
    return np.packbits(y).tobytes().hex()


def assess(model,pairs,layout):
    bad,events = model
    ix = np.arange(len(bad))
    passed = events[:,ix,ix].all(0)
    keep = disjoint(pairs)
    results = []
    for (a,b),pilot in ((pairs.T,ix),(layout.T,ix),(pairs.T,-1)):
        joint = events[:,pilot,a]&events[:,pilot,b]
        good = joint.all(0)
        count = int(good[keep].sum())
        results.append(dict(raw=mask(joint[0]),smoothed=mask(joint[1]),both=mask(good),
                            count=int(good.sum()),subset=count))
    score = w.wilson(results[0]["subset"],len(keep))
    return dict(invalid=mask(bad),pilots=mask(passed),available=int(passed.sum()),
                scores=results,lower=score,passed=score>=.98)


def candidates(power):
    results = []
    for linear in (False,True):
        for p in power:
            bad,events = gallery(p,linear)
            results.append((bad,decisions(events)))
    return results


def train(root):
    import scipy
    xy = identity(root)
    fits = candidates(scans(root,xy,False))
    counts = [np.trace(z[:,:COUNT].all(0)) for _,z in fits]
    best = int(np.argmax(counts))
    if counts[best]==0:
        raise ArithmeticError("No training pilot")
    a,b = choices(xy,fits[best][1][:,:COUNT].all(0))
    return dict(code=digest(__file__),plan=PIN,numpy=np.__version__,scipy=scipy.__version__,
                xy=sha256(xy.astype("<i8").tobytes()).hexdigest(),best=best,
                pairs=(a+1).tolist(),layout=(b+1).tolist(),keep=(np.array(disjoint(a))+1).tolist(),
                channels=[assess(m,a,b) for m in fits])


def score(root,path,pin,trained):
    if json.loads(gzip.decompress(w.checked(path,pin)))!=trained:
        raise ValueError("Different frozen selection")
    xy = identity(root)
    a,b = [np.array(trained[k])-1 for k in ("pairs","layout")]
    fits = candidates(scans(root,xy,True))
    return dict(training=pin,channels=[assess(m,a,b) for m in fits])


if __name__=="__main__":
    root = Path(sys.argv[1])
    result = train(root)
    if len(sys.argv)==5:
        result = score(root,Path(sys.argv[2]),sys.argv[3],result)
    elif len(sys.argv)!=3:
        raise SystemExit("Supply ROOT [TRAIN PIN] OUTPUT")
    raw = json.dumps(result,separators=(",",":"),allow_nan=False)
    with Path(sys.argv[-1]).open("xb") as stream:
        stream.write(gzip.compress(raw.encode(),mtime=0))
