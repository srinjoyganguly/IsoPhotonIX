"""Retrospective feasibility only. Run from the checkout with an output .json.gz path."""
import argparse
import csv
from decimal import Decimal
from fractions import Fraction as Q
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/verification"
PLAN = DOC / "silicon-intersections-protocol.json"
PI = Q("3.141592653589793238462643383279")
GRID = range(740,841,5)
A, R = Q(1,2000), Q(3,20)


def checked(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Changed input {path.name}")
    return data


def inputs(base, plan):
    def previous(name):
        data = checked(DOC/name, plan["inputs"][name])
        return json.loads(gzip.decompress(data) if name.endswith(".gz") else data)

    paired = previous("silicon-paired-error-limits.json")
    fixed = previous("silicon-midpoints-protocol.json")
    ref = json.loads(checked(ROOT/"examples/material-fit/jellison-room-temperature.json",
                             fixed["jellison"]),parse_float=Q)
    folder = base/"checkpoint-items-1-5/jellison-paired-limits"
    checked(folder/"jellison_1992.toml",paired["source_record_sha256"])
    rows = checked(folder/"jellison_1992__k_100.csv",paired["table_sha256"])
    j = {Q(r["x"]):(Q(r["value"]),Q(r["sigma"]),Q(1,2000)) for r in csv.DictReader(
        rows.decode().splitlines()) if Q(r["x"]) in GRID}
    if {1000*w:k for w,k in zip(ref["wavelength_um"],ref["k"],strict=True)} != {
            w:v[0] for w,v in j.items()}:
        raise ValueError("Jellison centres differ")
    rows = checked(base/"silicon-transfer-295/table1.csv",fixed["wang"])
    wang = {}
    for row in csv.DictReader(rows.decode().splitlines()):
        k = Q(row["k"])
        wang[int(row["nm"])] = (k,k*Q(row["expanded_percent"])/100,Q(1,200000))
    data = checked(base/"independent-silicon-observations/isfh-alpha.zip",fixed["isfh"])
    with ZipFile(io.BytesIO(data)) as z:
        lines = z.read("alphaSi_data.txt").decode("latin1").splitlines()
    schinke = {}
    for line in lines[lines.index("lambda [nm]\talpha [1/cm]\turel(alpha) k=2 [%]")+1:]:
        if line.startswith("lambda"):
            break
        if line.split() and line.split()[0].isdigit() and int(line.split()[0]) in GRID:
            nm,alpha,u = line.split()
            k_pi = Q(alpha)*int(nm)/40000000
            half = Q(10)**Decimal(alpha).as_tuple().exponent/2
            schinke[int(nm)] = (k_pi,k_pi*Q(u)/100,half*int(nm)/40000000)
    if set(j)!=set(GRID) or set(schinke)!=set(GRID) or set(wang)!=set(GRID[::2]):
        raise ValueError("Incomplete wavelength support")
    return dict(J=j,W=wang,S=schinke), previous("silicon-transfer-295.json.gz"), previous("silicon-midpoints.json.gz")


def bounds(ranges, robust=False):
    """Above the relative floor both edges of the prediction band increase with k.

    Union over possible truths takes the outer edges. Requiring every truth
    takes the inner edges. Keep crossed bounds to quantify infeasibility.
    """
    if not ranges or any(lo<=Q(1,10000) or lo>hi for lo,hi in ranges):
        raise ValueError("Invalid range or relative floor reached")
    x,y = zip(*[(hi,lo) if robust else (lo,hi) for lo,hi in ranges])
    low = max(max(v-A,(1-R)*v) for v in x)
    high = min(min(v+A,(1+R)*v) for v in y)
    # Independent certificate. A positive target separation needs at least
    # this common multiple of the two error budgets (triangle inequality).
    worst = max(max(0,a-b)/(min(A,R*a)+min(A,R*b)) for a in x for b in y)
    if (worst<=1) != (low<=high):
        raise ArithmeticError("Pairwise feasibility disagrees")
    return low,high


def decision(values, mode):
    def evaluate(pi):
        intervals = []
        for key,(k,u,r) in values.items():
            width = (0,r,u,u)[mode]
            scale = pi if key=="S" else 1
            intervals.append(((k-width)/scale,(k+width)/scale))
        return bounds(intervals, mode==3)

    # Each edge is nonincreasing in pi. Certify even the sign at contact.
    low, high = evaluate(PI)
    small, tight = evaluate(PI+Q(1,10**30))
    if low>tight and small<=high:
        raise ArithmeticError("Increase pi precision")
    return low<=tight, [round(float(v),15) for v in (low,high)]


def assess(base):
    raw = PLAN.read_bytes()
    plan = json.loads(raw)
    tables,transfer,mid = inputs(base,plan)
    masks,detail = {},{}
    for key in ("J","W","S","JW","JS","WS","JWS"):
        masks[key] = {}
        for nm in GRID:
            if "W" in key and nm%10:
                continue
            values = {k:tables[k][nm] for k in key}
            result = [decision(values,i) for i in range(4)]
            masks[key][nm] = "".join("+" if ok else "-" for ok,_ in result)
            if nm in (810,830) or key=="JWS" or key=="WS" and nm==780:
                detail.setdefault(nm,{})[key] = [pair for _,pair in result]

    failures = {}
    def classify(name,target,nm,score,predicted):
        central,avoidable,impossible = [],[],[]
        for w,c,e,p in zip(nm,score["central_absolute_relative"],score["both_endpoints"],predicted,strict=True):
            k,u,_ = tables[target][w]
            # Direct pointwise errors from the frozen predictions. Confirm
            # absolute and relative masks separately, including both endpoints.
            p = Q(str(p))
            for scale in ((PI,PI+Q(1,10**30)) if target=="S" else (1,)):
                for values,mask in [([k],c),([k-u,k+u],e)]:
                    tests = [all(abs(p-v/scale)<=limit(v/scale) for v in values)
                             for limit in (lambda _: A,lambda t:R*t)]
                    if tests!=mask:
                        raise ValueError("Frozen score disagrees")
            if not all(c):
                central.append(w)
            if masks[target][w][-1]=="+":
                if not all(e):
                    avoidable.append(w)
            else:
                if all(e):
                    raise ValueError("Frozen score contradicts impossible endpoints")
                impossible.append(w)
        failures[name] = dict(central_misses=central,feasible_endpoint_misses=avoidable,
                              impossible_endpoints=impossible)

    for key,row in transfer["transfer"].items():
        classify(key,"W",row["nm"],row["scores"],row["scores"]["predicted_k"])
    for key in ("registered_mixed_wafers","posthoc_one_wafer"):
        row = transfer[key]
        for model in ("linear_k","root_absorption"):
            classify(key+"/"+model,"W",row["test_nm"],row[model],row[model]["predicted_k"])
    forecast = json.loads(gzip.decompress(checked(DOC/"silicon-midpoints-forecast.json.gz",mid["forecast"])))
    for region in ("single_wafer","wafer_change"):
        nm = mid[region]["nm"]
        for key,score in mid[region]["models"].items():
            if key.startswith("wang_"):
                predicted = forecast[region]["models"][key[5:]]["k"]
            else:
                predicted = [forecast["forecasts"][key]["k"][forecast["nm"].index(w)] for w in nm]
            classify(region+"/"+key,"S",nm,score,predicted)
    return dict(protocol=sha256(raw).hexdigest(), script=sha256(Path(__file__).read_bytes()).hexdigest(),
                cases=plan["cases"], feasible_plus=masks, prediction_bounds=detail,
                J_oxide_anchors=list(range(765,806,5)), frozen_failures=failures)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--inputs",type=Path,default=ROOT/"datasets")
    args = parser.parse_args()
    result = assess(args.inputs)
    with args.output.open("xb") as out:
        out.write(gzip.compress(json.dumps(result,separators=(",",":")).encode(),mtime=0))
