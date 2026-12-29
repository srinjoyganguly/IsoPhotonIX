"""Test the frozen grating return hypothesis on the unaltered complex histories."""
import argparse
import cmath
import gzip
import hashlib
import json
import math
from pathlib import Path

DOC = Path(__file__).resolve().parents[1]/"docs/verification"
PLAN = DOC/"finite-fiber-echo-protocol.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path, pin):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=pin:
        raise ValueError("Unexpected observation or control")
    return json.loads(gzip.decompress(data) if path.suffix==".gz" else data)


def check(x, y):
    if not abs(x-y)<=1e-11:
        raise ValueError("Independent coefficient mismatch")


def predict(original, refined, k, delta, failed):
    """No fitting. The forecast uses only the coarse late increment."""
    early = refined[k]-original[k]
    actual = refined[-1]-original[-1]
    late = original[-1]-original[k]
    measured = refined[-1]-refined[k]
    check(early+measured-late,actual)
    integrated = sum(b-a for a,b in zip(original[k:],original[k+1:]))
    p,q = math.cos(2*delta)-1,math.sin(2*delta)
    independent = complex(p*integrated.real-q*integrated.imag,p*integrated.imag+q*integrated.real)
    def forecast(n):
        return late*(cmath.exp(1j*n*delta)-1)
    check(independent,forecast(2))
    error = abs(actual-forecast(2))
    controls = [abs(actual-forecast(n)) for n in (0,1,-2)]
    close = error<=.005 and (not failed or error<min(controls))
    def pair(z):
        return [z.real,z.imag]
    return dict(early=pair(early),late=pair(measured-late),total=pair(actual),predicted=pair(forecast(2)),
                original_miss=failed,residual=error,controls=controls,sufficient=close)


def components(d):
    return [complex(x,y) for x,y in zip(d['real'],d['imag'],strict=True)]


def histories(row, anchor, endpoint, time):
    device=row["native"]["device"]
    if device["window_fs"]!=time or device["dt_seconds"]!=3.6e-17:
        raise ValueError("Different sample clock")
    def gauge(p):
        return [complex(x,y) for x,y in zip(p["gauge_real"],p["gauge_imag"],strict=True)]
    planes=row["common_physical_planes"]
    if any(planes[key]!=anchor[key] for key in ("input_plane_z_um","output_plane_x_um","source_x_um","source_y_um")):
        raise ValueError("Different phase origin")
    weights=[x/y for x,y in zip(gauge(planes),gauge(anchor),strict=True)]
    result=[]
    for name,key,power in (("guide_history","s21",1),("return_history","s11",2)):
        series=row["spectrum"][name]
        traces=[components({"real":r,"imag":i}) for r,i in zip(series["real"],series["imag"],strict=True)]
        if len(traces)!=len(time):
            raise ValueError("Incomplete history")
        for raw,want,g in zip(zip(*traces,strict=True),components(endpoint["spectrum"][key]),weights,strict=True):
            samples=[v*g**power for v in raw]
            check(samples[-1],want)
            if power==2:
                result.append(samples)
    return result


def analyze(root):
    protocol=json.loads(PLAN.read_bytes())
    a=read(DOC/"finite-fiber-axial30.json.gz",protocol["axial"])
    c=read(DOC/"finite-fiber-collection.json.gz",protocol["control"])
    source=read(DOC/"finite-fiber-axial30-forecast.json",a["forecast_sha256"])
    t=a["window_fs"]
    if a["prediction"]!=source or c["window_fs"]!=t:
        raise ValueError("Changed forecast or timeline")
    records=[]
    for folder,report,endpoint in (("collection/upper-wide",c,"original"),("axial30/taper-inner-30nm",a,"refined")):
        values=read(root/folder/"spectrum.json",report["spectrum_sha256"])
        if values["wavelength_um"]!=a["wavelength_um"]:
            raise ValueError("Different wavelengths")
        records.append(histories(values,report["anchor"],a[endpoint],t))
    rows=[]
    weak=a["axial"]["direct"]["weak_return"]
    if not all(weak["amplitude_available"]):
        raise ValueError("Missing return decisions")
    for split in (1080,1200,1320):
        k=min(range(len(t)),key=lambda j:abs(t[j]-split))
        if abs(t[k]-split)>.036+1e-9:
            raise ValueError("Missing split")
        for nm,x,y,delta,ok in zip(source["wavelength_nm"],*records,source["forecast_rad"],weak["amplitude_pass"],strict=True):
            r=predict(x,y,k,delta,not ok)
            if (r["controls"][0]<=.005)!=ok:
                raise ValueError("Changed original return mask")
            rows.append(dict(wave_nm=nm,split_fs=t[k],**r))
    return dict(protocol=digest(PLAN),script=digest(Path(__file__)),rows=rows,
                controls="No change, one forward pass, two reversed passes. Absolute complex error.",
                sufficient=all(r["sufficient"] for r in rows))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    result=analyze(args.root)
    data=gzip.compress(json.dumps(result,allow_nan=False,separators=(",",":")).encode(),mtime=0)
    if args.output.exists():
        if args.output.read_bytes()!=data:
            raise ValueError("Different replay")
    else:
        with args.output.open("xb") as f:
            f.write(data)
    print(result["sufficient"],sum(r["sufficient"] for r in result["rows"]),len(result["rows"]))
