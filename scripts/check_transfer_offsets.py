"""Retrospective controls. Neither correction changes a registered verdict."""
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path


def read(name, pin):
    raw = Path("docs/verification", name+".json.gz").read_bytes()
    if sha256(raw).hexdigest()!=pin:
        raise ValueError(name)
    return json.loads(gzip.decompress(raw))


def ring():
    """Predict loaded 28−24 shifts using an offset from an unloaded turn."""
    old = read("ring-slide01","008e84804bf484030c76be1dc046d799a29218296b19129144995192d5629de0")["index"]
    new = read("slide16","f32ff298e5ef5a516bea0fc619961327858497e23a9c6cd93d3e29c2685a7a45")["added"]
    turn = read("bend-transfer01","3dbcb840a5e3e7c2c929ecd852d88f53dbe0217c6b7854c6e796389f6e351674")
    data = read("ring-between01","992560b3691a648450e198ca196e5fef2f38884c1099c0d2e3fb7b390865d1c4")["values"]

    def index(r,j,c,refine):
        def mean(d):
            v = old[r][j][d]
            if refine and d<2:
                v = v+new[r][j][d]
            return math.fsum(x[c] for x in v)/len(v)
        return math.fsum(w*mean(i) for i,w in enumerate((527,527,625,625)))/2304

    # Full counterclockwise trace, half-cell placement and first crop.
    phase = turn["results"]["half"]["phase"]
    if not phase["usable"][9][0] or turn["directions"][0]!="ccw":
        raise ValueError("Unavailable calibration")
    measured = phase["corrected_rad"][0][9][0]/(turn["k_per_um"]*math.pi*3.1)
    prior = index("28",2,0,False)-index("24",2,0,False)
    bias = measured-prior
    for mode,b,g in (("raw",0,1),("offset",bias,1),("reverse",-bias,1),("gain",0,measured/prior)):
        windows,registered = [],[]
        for j,label in enumerate(("zero","quarter","half")):
            row = data[label]
            for c in range(2):
                dn = index("28",j,c,True)-index("24",j,c,True)
                for scale in row["scale_nm"]:
                    prediction = (g*dn+b)*scale
                    windows.extend(abs(prediction-y) for y in row["windows_nm"])
                    registered.append(abs(prediction-row["registered_nm"]))
        yield mode,b,windows,registered


def grating():
    """Interval intersection for one gain on guided power, tolerance 0.02."""
    data = read("span01-result","e75aa93ca3e2add6e4c91f503f276fd9a8738dfed574e99698f63992319407ef")
    d = 10**(.08/10)
    both = []
    for name in ("fixed","wide","both"):
        if name!="both":
            rows = list(zip(data[name]["full"]["power"],data["vendor"],strict=True))
            both.extend(rows)
        else:
            rows = both
        # Highest required lower edge and lowest allowed upper edge.
        for label,f in (("nominal",1),("throughout",d),("favourable",1/d)):
            low = max((v*f-.02)/p for p,v in rows)
            high = min((v/f+.02)/p for p,v in rows)
            # Eliminate gain between every lower/upper pair at unknown tolerance.
            err = max((v*f*q-w/f*p)/(p+q) for p,v in rows for q,w in rows)
            if (low<=high)!=(err<=.02):
                raise ArithmeticError("Interval and pair results disagree")
            yield (name,label),low,high,err


if __name__=="__main__":
    for mode,bias,windows,registered in ring():
        for errors in (windows,registered):
            print(mode,bias,sum(x<=.30 for x in errors),len(errors),max(errors),"nm")
    for arms,low,high,err in grating():
        print(*arms,low,high,low<=high,100*err,"points")
