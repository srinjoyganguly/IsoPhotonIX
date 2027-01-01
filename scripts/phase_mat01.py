"""Predict the two-plane E and H ratios with independent straight-guide pulses."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from scripts import leak_mat01 as old

p,f = old.p,old.f
PLAN = old.PLAN.with_name("phase-mat01-plan.json")
PIN = "7e137a328e9d33bdb8a3c38fcdc9e2ab4905cae99daf0e4c8baddb9ebdee5e92"


def ratio(z):
    return z[1]/z[0]


def error(u,transfer,mode,w):
    rel = ratio(p.dot(mode,u,w))/transfer
    difference = u[1]-u[0]*np.repeat(transfer,2)[:,None,None]
    norm = np.sqrt(old.squared(difference,w)/old.squared(u[1],w))
    return abs(np.angle(rel)),abs(abs(rel)-1),norm


def pulses(field,mode,w,b,freq,lines):
    t = np.arange(961)/8
    # 12 complex poles, own-carrier normalisation and shortened records.
    full = np.exp(np.outer(2j*np.pi*lines[:,0]+lines[:,1]/2,t))
    cut = full.copy()
    full[:,[0,-1]] *= .5
    cut[:,[0,800]] *= .5
    cut[:,801:] = 0
    base = np.exp(2j*np.pi*freq*t)
    base[[0,-1]] *= .5
    rows = np.vstack((full,cut,base))/8
    direct = np.vstack((rows.real,rows.imag))@field.reshape(len(t),-1)
    a,c = np.split(direct,2)
    data = p.split((a+1j*c).reshape(-1,*field.shape[1:]))[:,b]
    z = p.dot(mode,data,w)
    before = [p.dot(mode,p.split(field[i:i+24])[:,b],w) for i in range(0,len(t),24)]
    check = (rows@np.concatenate(before).reshape(len(t),-1)).reshape(z.shape)
    n = len(lines)
    np.testing.assert_allclose(ratio(z.transpose(1,0,2)),ratio(check.transpose(1,0,2)),atol=1e-9,rtol=0)
    for full,short in zip(z[:n],z[n:2*n],strict=True):
        yield ratio(full),abs(ratio(short)/ratio(full)-1),abs(full/z[-1]).min(axis=0)


def analyse(root,alternate,r,prior,record,lines):
    grid,_,_ = old.q.basis(root,r)
    modes,_ = p.modes(root,r,grid)
    _,signal,_,h = p.capture(root,r,"loaded",grid,False)
    if h!=record["loads"][1]["trace"]:
        raise ValueError("Loaded trace")
    waves,reference = [],[]
    for i,start in enumerate(old.q.STARTS):
        for j,test in enumerate(lines[i]):
            u = old.trial(signal,grid[2],start,test)[0]
            result = old.profiles(u,modes,grid[2])
            np.testing.assert_allclose(result,prior[i]["adjusted"][j]["shape"],atol=1e-9,rtol=0)
            waves.append(u)
            reference.append(result)
    del signal
    w = grid[2]
    rows = []
    for b,source in enumerate((root,alternate)):
        for k,case in enumerate(p.a.GUIDE):
            _,field,_,h = p.capture(source,r,case,grid,b)
            launch = record[("even","odd")[b]][k]
            if h!=launch["trace"]:
                raise ValueError("Guide trace")
            for m,centre in enumerate((.64,.67)):
                mode,info = modes[b,centre]
                local = lines.reshape(-1,2,2)[:,m]
                runs = pulses(field,mode,w,b,int(case[1:])/100,local)
                for j,(pred,shift,level) in enumerate(runs):
                    shape = reference[j][m,b]
                    slope = (local[j,0]-centre)/info[1]
                    phase = abs(shape[2]-2*np.pi*p.DX*slope)
                    checks = error(waves[j][m,b],pred,mode,w)
                    rows.append([*phase,*level,*shift,*np.ravel(checks),shape[:2].min(),launch["passed"]])
            del field
    return np.array(rows).reshape(2,3,2,6,14)


def run(root,alternate,raw=None):
    spec = json.loads(PLAN.read_bytes())
    if f.sha(PLAN)!=PIN or f.sha(old.__file__)!=spec["leak"]:
        raise ValueError("Plan")
    def load(name,key):
        path = PLAN.with_name(name+"-mat01.json.gz")
        if f.sha(path)!=spec[key]:
            raise ValueError("Reference")
        return json.loads(gzip.decompress(path.read_bytes()))["records"]
    prior,parity = load("leak","prior"),load("parity","parity")
    lines = old.poles()
    data = np.stack([analyse(root,alternate,r,prior[i],parity[i],lines[i])
                     for i,r in enumerate((24,32))])
    if not np.isfinite(data).all():
        raise ArithmeticError("Undefined transfer")
    if raw is not None:
        with raw.open("xb") as out:
            np.save(out,data)
    def ok(a,b,t):
        return (data[...,a:b]<=t).all(axis=-1)
    criteria = np.stack((ok(0,2,.05), (data[...,2:4]>=.001).all(axis=-1),ok(4,6,.01),
        ok(6,8,.05),ok(8,10,.05),ok(10,12,.10),data[...,12]>=.95,data[...,13]==1),axis=-1)
    tests = np.concatenate((criteria,criteria[...,1:].all(axis=-1,keepdims=True)),axis=-1)
    return dict(plan=PIN,script=f.sha(__file__),counts=tests.sum(axis=(0,4)).tolist(),
                masks=np.packbits(tests).tobytes().hex(),maxima=data[...,6:12].max(axis=(0,4)).round(7).tolist())


if __name__=="__main__":
    value = run(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[4]) if len(sys.argv)>4 else None)
    with Path(sys.argv[3]).open("xb") as out:
        out.write(gzip.compress(json.dumps(value,allow_nan=False,separators=(",",":")).encode(),mtime=0))
