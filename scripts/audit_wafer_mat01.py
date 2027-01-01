"""Independent source and measurement checks on the pinned IME wafer archive."""
from collections import defaultdict
import gzip
import hashlib
import io
from itertools import combinations
import json
from pathlib import Path
import re
from statistics import median
import sys
import tempfile
from zipfile import ZipFile
import zlib

import numpy as np

from scripts.check_silicon_intersections import DOC, checked

PIN = "b46678ddea8997e5e104e14d49ecbe6e372f3d2440a7da6666e939ca8499732d"
LIMIT = "456c8ac909040e73235c6024df68425b8b785944c423a35b01ff7f0aee5e31d8"
BASE = "IME_A4_2015_02/"
IDS = np.arange(399, 460)


def layout(z):
    import gdstk
    with tempfile.NamedTemporaryFile() as t:
        t.write(z.read(BASE+"gds/IME_A4_20152_ring_only.gds"))
        t.flush()
        g = gdstk.read_gds(t.name)
    ring = next(c for c in g.cells if c.name == "yield_ring")
    rails = []
    for p in ring.polygons:
        box = np.rint(np.array(p.bounding_box())*1000).astype(int)
        if p.layer == 1 and (box[1]-box[0]).tolist() == [500, 4500]:
            rails.append(box.mean(axis=0))
    np.testing.assert_array_equal(sorted(a.tolist() for a in rails), [[14550,61550], [38550,61550]])
    if (g.unit != 1e-6 or g.precision != 1e-9 or not any(
            x.text.startswith("opt_in_TE_1550") and x.origin == (0,0) for x in ring.labels)):
        raise ValueError("GDS units or input marker")
    centre = np.mean(rails, axis=0)
    placed = {}
    for ref in g.top_level()[0].references:
        if (ref.cell != ring or ref.x_reflection or ref.magnification != 1
                or ref.rotation not in (0, 1.5*np.pi)):
            raise ValueError("Unexpected GDS placement")
        at = np.rint(np.array(ref.origin)*1000).astype(int)
        placed[tuple(at)] = at+(centre if ref.rotation == 0 else centre[::-1]*[1,-1])
    labels, sites, centres = {}, {}, {}
    for direction in ("left_to_right", "up_to_bottom"):
        text = z.read(BASE+"gds/coordinate_"+direction+".txt").decode()
        for line in text.splitlines()[1:]:
            x,y,pol,w,kind,name,_ = line.split(",")
            i = int(name.split("_")[-1])
            if (pol,w,kind) != ("TE","1550","device") or i in labels:
                raise ValueError("Coordinate entry")
            site = np.rint(np.array([x,y],float)*1000).astype(int)
            sites[i], centres[i], labels[i] = site, placed.pop(tuple(site)), line
    if placed or sorted(labels) != IDS.tolist():
        raise ValueError("Incomplete GDS match")
    return labels, sites, centres


def endpoints(pdf):
    content = zlib.decompress(pdf.split(b"stream\n", 1)[1]).decode("ascii")
    coords = content.split("0 0 1 RG")[1].split("S")[0].split()
    parts = content.split(r"Wavelength \(nm\)")
    if len(parts) != 2 or r"Power \(dBm\)" not in parts[1]:
        raise ValueError("Units")
    xx = re.findall(r"([\d.]+) 43\.2 m [\d.]+ 47\.2 l", parts[0])
    yy = re.findall(r"72 ([\d.]+) m 76 [\d.]+ l", parts[1])
    a,b = [np.array(re.findall(r"\(([\d.]+)\) Tj", p),float) for p in parts]
    ticks = re.split(r"72 [\d.]+ m 76 [\d.]+ l", parts[1])[1:]
    if len(ticks) != len(b):
        raise ValueError("Axis sign")
    b *= [-1 if "/Vera-minus Do" in t else 1 for t in ticks]
    if not np.all(np.diff(b)>0):
        raise ValueError("Non-monotonic scale")
    def decode(x, values, offset):
        px = np.array(x,float)
        if len(px) < 2 or len(px) != len(values) or not np.all(np.diff(px)>0):
            raise ValueError("Ticks")
        first, last = float(coords[offset]), float(coords[offset-3])
        return np.interp([first,last], px, values, left=np.nan, right=np.nan)
    return decode(xx,a,0), decode(yy,b,1)


def events(y):
    x = y.tolist()
    for i in range(100,1101):
        if x[i-1] <= x[i] or x[i+1] <= x[i] or min(x[i-10:i]+x[i+1:i+11]) <= x[i]:
            continue
        low = min(median(x[i-70:i-49]), median(x[i+50:i+71]))
        if low-x[i] >= 3 and low-max(x[i-1],x[i+1]) >= 1:
            yield i-600


def reread(z, labels):
    from scipy.io import loadmat
    series = defaultdict(list)
    errors, failed, flagged = [], [], []
    for name in z.namelist():
        if not name.startswith(BASE) or not name.endswith(".mat"):
            continue
        d = int(name.split("/")[-3][3:])*(-1 if "second measurement run" in name else 1)
        f = loadmat(io.BytesIO(z.read(name)), squeeze_me=True, struct_as_record=False)
        m, s = f["metadata"], f["scandata"]
        j = int(m.coord_file_line.split(",")[5].split("_")[-1])
        if m.coord_file_line != labels[j] or m.device != Path(name).stem:
            raise ValueError("Name mismatch")
        try:
            x, y = endpoints(z.read(name[:-3]+"pdf"))
            err = [np.max(abs(x-s.wavelength[[0,-1]]*1e9)), np.max(abs(y-s.power[[0,-1]]))]
            if np.isfinite(err).all():
                errors.append(err)
            if not np.all(np.less_equal(err,[1e-6,1e-5])):
                failed.append([d,j,"values"])
        except (ValueError, IndexError) as exc:
            failed.append([d,j,str(exc)])
        pm = np.rint(s.wavelength*1e12).astype(int)
        wanted = np.arange(1544000,1556001,10)
        i = np.searchsorted(pm, wanted)
        np.testing.assert_array_equal(pm[i], wanted)
        invalid = (s.power>=100) | ~np.isfinite(s.power)
        if invalid.any():
            v = invalid & (pm>=wanted[0]) & (pm<=wanted[-1])
            flagged.append([d,j,int(invalid.sum()),int(v.sum()),int(invalid[i].sum()),
                            float(max(s.power[np.isfinite(s.power)]))])
        x = s.power[i]
        dips = [list(events(v)) for v in (x,(np.roll(x,1)+np.roll(x,-1)+2*x)/4)]
        series[d,j].append((m.time_seconds, dips))
    if sorted(k for k,v in series.items() if len(v)>1) != [(2,436),(2,437),(2,440)]:
        raise ValueError("Repetitions")
    rows = defaultdict(dict)
    for (d,j), records in series.items():
        if d<0 and (-d,j) in series and min(records)[0]<=max(series[-d,j])[0]:
            raise ValueError("Time order")
        rows[d][j] = max(records)[1]
        if len(records)>1:
            rows[0][j] = min(records)[1]
    return rows, dict(n=sum(map(len,series.values())), maxima=np.max(errors,axis=0).tolist(),
                      failed=failed, flagged=flagged)


def outcomes(row):
    def centres(p):
        return [min((i for i in y if abs(i)<=400), key=lambda x:(abs(x),x), default=-5000)
                for y in p]
    tests = [centres(row[j]) for j in IDS]+[[0,0]]
    return np.array([[[any(abs(t-i)<=30 for i in v) for t,v in zip(z,row[j])]
                      for j in IDS] for z in tests])


def ranking(matrices, points):
    xy = np.array([points[j] for j in IDS])
    dist2 = ((xy[:,None]-xy)**2).sum(axis=2).astype(np.int64)
    best = {}
    for i,pilot in enumerate(IDS):
        table = np.array([matrices[d][i] for d in matrices if d>0 and d%2]).all(axis=2)
        j,k = np.array(list(combinations([n for n in range(61) if n!=i],2))).T
        diameter = np.maximum.reduce([dist2[i,j],dist2[i,k],dist2[j,k]])
        valid = table[:,i].sum()
        left, right = table[:,j], table[:,k]
        a = (left & right).sum(axis=0)
        b = left.sum(axis=0)*right.sum(axis=0)/max(1,valid)
        for label,score in (("joint",a),("product",b),("compact",np.zeros_like(a))):
            w = np.lexsort((k,j,diameter,-score))[0]
            ids = [int(pilot),int(IDS[j[w]]),int(IDS[k[w]])]
            value = (-score[w],diameter[w],ids)
            best[label] = min(value,best.get(label,value))
    return {label:value[-1] for label,value in best.items()}


def mask(rows):
    return ["".join("+" if b else "-" for b in y) for y in rows]


def review(path):
    import gdstk
    from scipy.stats import binomtest
    if json.loads(checked(DOC/"wafer-mat01-overrange.json", LIMIT))["audit"] != PIN:
        raise ValueError("Control")
    protocol = json.loads(checked(DOC/"wafer-mat01-audit.json", PIN))
    prior = json.loads(gzip.decompress(checked(DOC/"wafer-mat01.json.gz", protocol["receipt"])))
    source = json.loads(checked(DOC/"wafer-mat01-protocol.json", prior["plan"]))
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest() != source["sha256"]:
            raise ValueError("Archive")
    with ZipFile(path) as z:
        labels, sites, centres = layout(z)
        data, pdf = reread(z,labels)
    early = data.pop(0)
    mat = {d:outcomes(row) for d,row in data.items()}
    masked = mat.copy()
    disabled = defaultdict(set)
    for d,j,*_ in pdf["flagged"]:
        disabled[d].add(j)
    for d,invalid in disabled.items():
        masked[d] = outcomes({**data[d], **{j:[[],[]] for j in invalid}})
    choices = ranking(mat,sites)
    if choices != prior["choice"] or sorted(data) != sorted(d*(-1 if k=="repeat" else 1)
            for k,row in prior["rows"].items() for d in row["dies"]):
        raise ValueError("Ranking or split mismatch")
    rows = {}
    for group,q in prior["rows"].items():
        rows[group] = {}
        for case in (*choices, "fixed"):
            ix = choices["joint" if case=="fixed" else case]
            p = 61 if case=="fixed" else ix[0]-399
            r = np.array([mat[-d if group=="repeat" else d][p] for d in q["dies"]])
            a,b = r[:,ix[1]-399], r[:,ix[2]-399]
            both = np.array([a,b,a&b])
            if q[case]["masks"] != mask(both.all(axis=2)):
                raise ValueError("Disagreeing masks")
            n = (a&b).all(axis=1).sum()
            low = binomtest(n,len(a)).proportion_ci(method="wilson").low
            if n!=q[case]["count"] or abs(low-q[case]["lower"])>1e-14:
                raise ValueError("Disagreeing counts or interval")
            clean = [masked[-d if group=="repeat" else d][p] for d in q["dies"]]
            u = np.array(clean)[:,np.array(ix[1:])-399].all(axis=2)
            rows[group][case] = dict(extractors=[mask(v) for v in both.transpose(2,0,1)],
                                     masked=mask([u[:,0],u[:,1],u.all(axis=1)]))
    p = choices["joint"][0]-399
    changes = [int(sum(mat[d][p].all(axis=1)!=mat[-d][p].all(axis=1))) for d in (2,5,6)]
    repeats = []
    for d in (2,5,6):
        bad = disabled[d] | disabled[-d]
        valid = [j not in bad and p+399 not in bad for j in IDS]
        delta = mat[d][p].all(axis=1)!=mat[-d][p].all(axis=1)
        sensitivity = masked[d][p].all(axis=1)!=masked[-d][p].all(axis=1)
        repeats.append([int(sum(valid)),int(sum(delta & valid)),int(sum(sensitivity))])
    other = outcomes({**data[2],**early})
    duplicates = [int(mat[2][p,j-399].all()!=other[p,j-399].all()) for j in sorted(early)]
    if changes!=prior["changes"] or duplicates!=prior["duplicates"]:
        raise ValueError("Individual repeats")
    return dict(pin=PIN, limit=LIMIT, repeats=repeats, masked_choices=ranking(masked,sites),
                gdstk=gdstk.__version__, pdf=pdf, rows=rows, centres=ranking(mat,centres),
                code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


if __name__ == "__main__":
    result = review(Path(sys.argv[1]))
    with Path(sys.argv[2]).open("xb") as out:
        out.write(gzip.compress(json.dumps(result, allow_nan=False).encode(),mtime=0))
