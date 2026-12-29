"""Score disjoint Jellison predictions and bound what the passive fitter can do.

For wavelength w and positive Lorentz poles, q = w*n*k is proportional to
Im(epsilon)/f = sum(positive constants / D). For each pole let
t=(resonant wavelength/w)^2 and d=gamma/resonance. Then D=1-(2-d²)t+t².
For a<b<c in nm with 2-d²>2*t_a, D increases. Hence q decreases and

(q_b-q_c)/(q_a-q_b) = (t_b-t_c)/(t_a-t_b)
    * (1+(t_a-t_c)/(2-d²-t_a-t_b)) * D_a/D_c

for one pole. Drop the last factor and maximise the middle one at the
largest permitted resonant wavelength and damping ratio. The resulting
linear inequality on q sums over arbitrarily many poles. It need not hold
for general causal materials. The constant real background cancels.
"""
import argparse
import csv
from fractions import Fraction as Q
import gzip
import json
from math import comb
from pathlib import Path

import numpy as np

from scripts import forecast_silicon_local as fc
from scripts.check_silicon_reserved import DOC, ROOT, checked, digest, fit, grade, linear_grade, predict
from scripts.qualify_paired_silicon_limits import CSV_SHA, META_SHA

FORECAST = DOC/"silicon-local-forecast.json.gz"
SEAL = "8984fef1ce35d1dcd90d1879cf3adefd83df2fcb9bdaf596888f12273acebce5"


def require(ok):
    if not ok:
        raise ValueError("Inconsistent silicon control")


def certificate():
    """Independent polynomial sign proof on the continuous rectangle.

    X=(resonant wavelength / maximum)^2 and Y=(d/0.30)^2 in [0,1].
    Bound the denominator-cleared inequality by its Bernstein coefficients.
    Products B_i^4(X)*B_j^2(Y) are nonnegative and sum to one.
    """
    def t(w):
        return Q(74000,101*w)**2
    a,b,c = map(t,[775,805,820])
    s = Q(191,100)
    require(2*a<s and 2*Q(63500,101*715)**2<s)
    r = (b-c)/(a-b)*(1+(a-c)/(s-a-b))

    def D(u):
        return {(0,0):Q(1), (1,0):-2*u, (1,1):Q(9,100)*u, (2,0):u*u}

    def product(x,y,i,j):
        return sum(v*z*comb(i,m+k)*comb(j,n+l)/(comb(4,m+k)*comb(2,n+l))
                   for (m,n),v in D(x).items() for (k,l),z in D(y).items())

    weights = [(1+r)*product(a,c,i,j)-r*product(b,c,i,j)-product(a,b,i,j)
               for i in range(5) for j in range(3)]
    require(max(weights)==0 and max(weights[3:])<0)
    return r,weights


def obstruction(values, weights):
    """All admissible responses satisfy sum(weight_i*q_i)<=0.

    Minimise on the n,k box. A positive minimum at the specified error
    requires a larger k error even ignoring the relative-k restriction.
    """
    result = {}
    for name,p in [("printed",Q(0)),("half_digit",Q(1,2000))]:
        constant = scale = 0
        for w,m in weights.items():
            n,k = values[w]
            x = m*w*(n-(1 if m>0 else -1)*(Q(1,100)+p))
            constant += x*k
            scale += abs(x)
        floor = max(Q(0),constant/scale-p)
        result[name] = dict(necessary_max_abs_k=float(floor),excluded=floor>Q(1,2000))
    return result


def bounds(prior):
    values = {w:tuple(Q(str(x)) for x in nk) for section in ("reserved","legacy")
              for w,nk in zip(prior[section]["nm"],prior[section]["observed_nk"],strict=True)}
    r,weights = certificate()
    tests = {"775-805-820":{775:-r,805:1+r,820:-1}}
    for a,b in [(775,805),(805,820),(715,730)]:
        tests[f"{a}-{b}"] = {a:-1,b:1}
    return dict(r=float(r),bernstein=list(map(float,weights)),
                tests={k:obstruction(values,v) for k,v in tests.items()})


def owner(parts,w):
    return min((p for p in parts if p[0]<=w<=p[1]),key=lambda p:(abs(sum(p)-2*w),sum(p)))


def load(path,sha):
    require(digest(path)==sha)
    return json.loads(gzip.decompress(path.read_bytes()))


def score(folder,output):
    frozen = load(FORECAST,SEAL)
    plan = json.loads(checked(fc.PLAN,fc.PLAN_SHA))
    require(frozen["plan"]==fc.PLAN_SHA and frozen["code"]==[digest(p) for p in (
        Path(fc.__file__),ROOT/"backend/material_fit.py",ROOT/"backend/material_fit_refinement.py")])
    prior = load(DOC/"silicon-reserved.json.gz",plan["prior"])
    paired = folder/"jellison-paired-limits"
    checked(paired/"jellison_1992.toml",META_SHA)
    control = checked(paired/"jellison_1992__k_100.csv",CSV_SHA)
    csv_rows = {int(float(r["x"])):r for r in csv.DictReader(control.splitlines())}
    forecasts = iter(frozen["forecasts"])
    report = {}
    local = []
    for a,b,*parts in plan["bands_nm"]:
        grid = set(range(a,b+1,5))
        values = fc.read(folder,grid)
        train,test = fc.split(a,b)
        for w,(n,k) in values.items():
            row = csv_rows[w]
            require(float(row["value"])==k)
            raw = float(row["printed"].split("|")[2].split("±")[0])
            require(n==raw or (w,n,raw)==(595,3.948,2.948))
        observed = [values[w] for w in test]
        windows = {}
        for lo,hi in [[a,b],*parts]:
            waves = list(range(lo,hi+1,5))
            source = json.loads((ROOT/"examples/material-fit/jellison-room-temperature.json").read_bytes())
            source.update(wavelength_um=[w/1000 for w in waves],n=[values[w][0] for w in waves],
                          k=[values[w][1] for w in waves])
            material,record = fit(source,"refined")
            inputs,targets = fc.split(lo,hi)
            entry = next(forecasts)
            require(record["trained_nm"]==inputs and not set(inputs)&set(test)
                    and entry["band"]==[lo,hi] and entry["test"]==targets)
            predictions = predict(material,np.array(targets)/1000)
            np.testing.assert_allclose(predictions,entry["nk"],atol=1e-12,rtol=0)
            marks = grade([values[w] for w in targets],predictions)
            require(record["qualified"]==(marks["joint_count"]==len(targets)))
            if (lo,hi)==(740,840):
                require(record==prior["original"]["refined"] and observed==prior["legacy"]["observed_nk"])
            local.append(dict(table=source,fit=record,marks=marks))
            windows[(lo,hi)] = dict(zip(targets,predictions,strict=True))
        selected = [windows[tuple(owner(parts,w))][w] for w in test]
        linear = linear_grade(observed,test,train,[values[w] for w in train])
        rows = {f"{lo}-{hi}":row["marks"] for (lo,hi),row in zip(windows,local[-len(windows):],strict=True)}
        combined = grade(observed,selected)
        whole = next(iter(rows.values()))
        gain = (combined["maximum"][1]<whole["maximum"][1] and combined["maximum"][0]<=.01
                and combined["joint_count"]>whole["joint_count"])
        rows.update(local=combined,linear=linear)
        for row in rows.values():
            del row["predicted_nk"]
        report[a] = dict(nm=test,observed=observed,results=rows,improved=gain,
                         k_halfwidths=sorted({float(csv_rows[w]["sigma"]) for w in test}))
    require(next(forecasts,None) is None)
    result = dict(forecast=SEAL,review=digest(Path(__file__)),bands=report,bounds=bounds(prior),
                  scope="Same specimen. Separate narrow materials. 775, 790 and 805 nm are oxide anchors. CC0 corrected n at 595 nm retained. Bounds concern printed values, not unknown true indices.")
    fc.save(output/"fits.json.gz",local)
    fc.save(output/"review.json.gz",result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    score(args.folder,args.output)
