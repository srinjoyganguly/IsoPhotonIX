"""Forecast withheld silicon temperatures using a passive permittivity blend."""
from hashlib import sha1, sha256
import json
from pathlib import Path
import sys

import numpy as np

PLAN = Path(__file__).resolve().parents[1]/"docs/verification/temperature-mat01-protocol.json"
PIN = "49749d48421132d5b6f1725ab6802758cd78ffaac0d421fc8b7023462311e07e"
FROZEN = "5aae757bae633015fe604604ad50f6d4a92d2640fc1cc5f689873111ee9a6458"
TEMPS = (25,35,45,55,65)
THICKNESS = .224
NS = 1.45


def table(root, i):
    from scripts.soi_mat01 import checked
    spec = json.loads(checked(PLAN,PIN))
    raw = (root/f"Wang-{TEMPS[i]}C.yml").read_bytes()
    if sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()!=spec["blobs"][i]:
        raise ValueError("Changed ellipsometry")
    rows = np.loadtxt(raw.decode().split("data: |")[1].splitlines())
    part = rows[(rows[:,0]>=.74)&(rows[:,0]<=.84)]
    if part.shape!=(20,3) or not np.isfinite(part).all() or not np.all(part>0):
        raise ValueError("Incomplete data")
    return part[:,0], part[:,1:], sha256(raw).hexdigest()


def blend(a,b,h):
    if h in (0,1):
        return a if h==0 else b
    return dict(a,id=f"blend-{int(25+40*h)}", name=f"SOI {int(25+40*h)} C prediction",
                notes="Convex permittivity blend of 25 and 65 C fits.",
                epsilon_inf=a["epsilon_inf"]*(1-h)+b["epsilon_inf"]*h,
                poles=[dict(p,delta_epsilon=p["delta_epsilon"]*v)
                       for m,v in ((a,1-h),(b,h)) for p in m["poles"]])


def shift(m, rate, delta):
    return dict(m,id=f"shift-{int(25+delta)}", name=f"SOI {int(25+delta)} C shift",
                notes="Common fractional resonance shift of the 25 C fit.",
                poles=[dict(p,resonance_per_um=p["resonance_per_um"]*(1-rate*1e-6*delta))
                         for p in m["poles"]])


def forecast(root):
    from scripts.soi_mat01 import fit, predict, score
    x,y,_ = table(root,0)
    wave,z,_ = table(root,4)
    np.testing.assert_array_equal(x,wave)
    hold = (np.arange(len(x))%3==1)
    hold[-1] = False

    def model(values, t):
        def train(v):
            return fit(dict(name=f"SOI {t} C",temperature_K=t+273.,
                            source="https://doi.org/10.1063/5.0276240",
                            wavelength_um=x.tolist(),n=v[:,0].tolist(),k=v[:,1].tolist()),"refined")[0]
        m = train(values)
        dummy = values.copy()
        dummy[hold] = [4,.01]
        np.testing.assert_array_equal(predict(m,x),predict(train(dummy),x))
        return m, score(values[hold],predict(m,x[hold]))

    a, cold = model(y,25)
    b, hot = model(z,65)
    def loss(rate):
        f = 1/x[~hold]
        eps = complex(a["epsilon_inf"])
        for p in shift(a,rate,40)["poles"]:
            u = p["resonance_per_um"]**2
            eps = eps+p["delta_epsilon"]*u/(u-f*f-1j*p["gamma_per_um"]*f)
        n = np.sqrt(eps)
        return np.sum(((np.column_stack([n.real,n.imag])-z[~hold])/[.01,.0005])**2)
    eta = min(range(-500,501), key=lambda r:(loss(r),abs(r),r))
    models = [blend(a,b,i/4) for i in range(5)]
    shifted = [shift(a,eta,t-25) for t in TEMPS]
    series = dict(fixed=[y]*5,linear=[y+(z-y)*(i/4) for i in range(5)],
                  blend=[predict(m,x) for m in models],shift=[predict(m,x) for m in shifted])
    return dict(wave=x,eta=eta,models=models,shifted=shifted,series=series,endpoints=[cold,hot],plan=PIN)


def encode(data):
    return json.dumps(data,separators=(",",":"),allow_nan=False,default=lambda v:v.tolist()).encode()


if __name__=="__main__":
    data = forecast(Path(sys.argv[1]))
    content = encode(data)
    if sha256(content).hexdigest()!=FROZEN:
        raise ValueError("Forecast mismatch")
    with Path(sys.argv[2]).open("xb") as f:
        f.write(content)
    print(sha256(content).hexdigest(),data["eta"],data["endpoints"])
