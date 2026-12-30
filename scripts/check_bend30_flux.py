"""Retrospective port test with archived Meep flux arrays, without MPB in the readout.

For propagation towards -x, Q(u)=Re sum(E_u H_u*) is negative. The native
flux arrays already carry orientation and quadrature. Polarise this real
power form to compare an output u with a co-propagating straight field v.
Use only matched aperture and grid within each run. Never pair one mesh's
samples with another mesh's. Time dependence is that of the stored DFT.
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts import bend30_clock as c

PINS = ("f68e2c6a99993ee13fff13aa88331c56d0fd80edf414908f56d33b133a0eadb4",
        "d10aa83f915a8338063aa00591dfa8d72a80a26772424530b6943e124137c838")
OUTPUT = c.PLAN.with_name("circuit-bend30-flux.json.gz")


def flux(u):
    return (u[0]*u[1].conj()).real.sum(axis=0)


def project(u,v):
    """Row zero is mutual flux. Other rows are separate E and H fits."""
    if (u.shape!=v.shape or u.ndim!=3 or u.shape[0]!=2 or u.shape[-1]!=3
            or not u.shape[1] or not np.isfinite([u,v]).all()
            or not np.iscomplexobj(u) or not np.iscomplexobj(v)):
        raise ValueError("Invalid signed port data")
    q = flux(v)
    if not np.all(-q > max(0.,max(-q)*1e-6)):
        raise ValueError("Dark or wrong-way straight template")
    a = (u*v[::-1].conj()).sum(axis=(0,1))/(2*q)
    b = (flux(u+v)-flux(u-v)+1j*(flux(u+1j*v)-flux(u-1j*v)))/(4*q)
    np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-12)
    return np.vstack((a,(u*v.conj()).sum(axis=1)/(abs(v)**2).sum(axis=1)))


def load(row,r,q):
    folder = c.ROOT if q is None else c.ROOT/"z"
    def fields(role,ports):
        prefix = "ref" if role=="reference" else "device"
        f = folder/(prefix+str(r if q is None else q))
        rec = c.read(f/"stage.json")
        data = f/"fields.npz"
        key = rec["key"]
        if (c.sha(f/"stage.json")!=row[role][0] or c.sha(data)!=rec["raw"]
                or key["mesh"]!=r or key.get("q")!=q or key["target"]!="cpu"
                or not c.parent.settled(rec["stage"],r)):
            raise ValueError("Changed native receipt")
        with np.load(data) as raw:
            return [np.stack([raw[k+str(i)].reshape(-1,3) for k in "EH"]) for i in ports]

    inc,out = fields("reference",(3,1))
    dev = fields("device",(0,1))
    h = project(out,inc)
    aperture = np.stack([flux(u)/flux(inc) for u in dev],axis=1)
    np.testing.assert_allclose(aperture,np.asarray(row["aperture"])[:,:2],atol=1e-12,rtol=0)
    s = np.asarray(row["s"])[:,:2]@[1,1j]
    straight = np.asarray(row["H"])@[1,1j]
    direct,left = [np.stack([project(u,v) for u in dev],axis=-1) for v in (inc,out)]
    # Same-plane comparison propagated by the measured straight response.
    return dict(mpb=s[None],incident=direct,transmitted=left*h[:,:,None],
                through=np.vstack([straight,h]))


def compare(first,last):
    def shift(a,b):
        if min(abs(a).min(),abs(b).min())<=.02:
            raise ValueError("Weak transmitted field")
        return np.angle(b*a.conj()),abs(b)**2-abs(a)**2
    phase,power = shift(first["mpb"],last["mpb"])
    h,_ = shift(first["through"],last["through"])
    def error(x):
        return np.angle(np.exp(1j*x))
    result = dict(straight_rad=h.tolist(),mpb_rad=phase[0].tolist(),mpb_power=power[0].tolist(),
                  mpb_power_pass=int((abs(power)<=.035).sum()),
                  mpb_phase_pass=int((abs(phase)<=.12).sum()),
                  mpb_complex_pass=int((abs(last["mpb"]-first["mpb"])<=.06).sum()),
                  mpb_minus_straight_rad=error(phase[0]-h[0,:,None]).tolist())
    for name in ("incident","transmitted"):
        a,b = first[name],last[name]
        phi,delta = shift(a,b)
        result[name] = dict(mutual_rad=phi[0].tolist(),mutual_power=delta[0].tolist(),
            max_error_rad=abs(error(phi-phase)).max(axis=(1,2)).tolist(),
            max_error_power=abs(delta-power).max(axis=(1,2)).tolist(),
            power_pass=(abs(delta)<=.035).sum(axis=(1,2)).tolist(),
            complex_pass=(abs(b-a)<=.06).sum(axis=(1,2)).tolist(),
            phase_pass=(abs(phi)<=.12).sum(axis=(1,2)).tolist())
    return result


def review():
    records = []
    for suffix,pin in zip(("","-z"),PINS,strict=True):
        path = c.PLAN.with_name(f"circuit-bend30{suffix}.json.gz")
        if c.sha(path)!=pin:
            raise ValueError("Different signed spectrum")
        records.append(json.loads(gzip.decompress(path.read_bytes())))
    model = c.model()
    x,y = np.array([[p["x"],p["y"]] for p in model["ports"]]).T
    if (not records[1]["controls_valid"] or model["aperture"]!=[2.,2.5]
            or list(x)!=[-9.5,-9.5,9.5,9.5] or list(y)!=[-1.25,1.25,-1.25,1.25]):
        raise ValueError("Unsupported control or placement")
    def pair(r,q=None):
        row = records[0]["stages"][str(r)] if q is None else records[1]["stages"][q]
        return load(row,r,q)
    return dict(code=c.sha(Path(__file__)),parents=PINS,
        order="Right-upper incidence. Rows follow wavelength, columns left lower and upper. "
              "All changes are second minus first. Power is a fraction. Errors vs MPB and "
              "pass counts out of six are mutual flux, E only, H only. Straight phase rows "
              "start with MPB then those three. Incident uses right template only. "
              "Transmitted chains through the measured left template.",
        gates=dict(power=.035,phase_rad=.12,complex=.06,min_amplitude=.02),
        scope="Retrospective sensitivity check. Equal native Yee packing and integer-cell "
              "aperture translations assumed. Same launch and raw fields. Straight templates "
              "may include reflections or radiation. No independent source test or new "
              "convergence claim. Subtracting the straight phase is diagnostic only.",
        wavelength_um=(1/np.asarray(model["frequency_per_um"])).tolist(),
        r28_minus_r24=compare(pair(24),pair(28)),
        padded_half_minus_zero_r24=compare(pair(24,0),pair(24,1)))


def receipt():
    return gzip.compress(json.dumps(review(),allow_nan=False,separators=(",",":")).encode(),mtime=0)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write",action="store_true")
    args = p.parse_args()
    record = receipt()
    if args.write:
        with OUTPUT.open("xb") as f:
            f.write(record)
    elif gzip.decompress(record)!=gzip.decompress(OUTPUT.read_bytes()):
        raise ValueError("Different flux audit")
    print(gzip.decompress(record).decode())
