"""Check the diagonal tangent experiment and bracket two roots in the electric formulation."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts import ring_oblique30 as o


def electric(index,r,k0,dt):
    """Inverse iteration on MC* C instead of the magnetic eigensolve."""
    D,L,_=o.material(r,1.45,0,"tangent")
    target=(2*np.sin(k0*dt/2)/dt)**2
    values=[]
    for side in (-1,1):
        C,M=o.operators(k0*(index+1e-6*side),r,D,L,True)
        K=M@C.getH()@C
        lu=o.splu((K-.995*target*o.sp.eye(D.size)).tocsc(),permc_spec="MMD_AT_PLUS_A")
        v=np.random.default_rng(513).normal(size=D.size)
        for _ in range(16):
            v=lu.solve(v)
            v/=np.linalg.norm(v)
            w=K@v
            a=np.vdot(v,w).real
            if np.linalg.norm(w-a*v)<1e-10*a:
                break
        else:
            raise ValueError("Unresolved electric bracket")
        del lu
        o.check(side*(a-target)>0,"Wrong electric branch")
        values.append(a-target)
    return values


def review(data,folder):
    records={}
    source=json.loads(gzip.decompress((o.EV/"ring-grid-z-result.json.gz").read_bytes()))
    for r in (24,28):
        grid=np.empty((3,2,2))
        signatures=[]
        for h,z in enumerate((0,.5)):
            _,pins,dt,prediction=o.setup(data,r,z)
            k0=2*np.pi/prediction["lambda_um"]
            target=(2*np.sin(k0*dt/2)/dt)**2
            for i,kind in enumerate(o.BANDS):
                for j,crop in enumerate((1.45,1.65)):
                    file=folder/f"{r}-{crop}-{z}-{kind}.json"
                    case=json.loads(file.read_bytes())
                    signatures.append(o.digest(file))
                    o.check(case["inputs"]==pins and case["case"]==[r,crop,z,kind],"Wrong control")
                    m=case["result"]
                    steps=np.array(m["steps"])
                    n,w,te,res,overlap,slope=steps.T
                    o.check(len(n)<=7 and np.all((te>.65)&(res<=1e-8)&(overlap>.95)&(slope>0)&(n>1.4441))
                            and m["index"]==n[-1] and m["gradient"]<=2e-6 and m["margin"]>=-2e-7
                            and abs(w[-1]/target-1)<=1e-8 and (i or m["epsilon"]<=2e-5),"Control failed")
                    grid[i,j,h]=n[-1]
        dn=grid[:,:,0]-grid[:,:,1]
        error=abs(dn[0]-[v["delta_n"]["straight"] for v in prediction["control"].values()])
        motion=dn[:,:,None]*(1000*prediction["peaks_um"][1])/prediction["group_indices"]
        obs=source["meshes"][str(r)]["zero_minus_half"]["central_shift_nm"]
        ratio=(motion[1:]-motion[0])/(obs-motion[0])
        crop=max(np.ptp(dn,axis=1))
        eligible=bool(max(error)<=.0005 and crop<=.0008)
        def bounds(x):
            return np.stack((x.min((1,2)),x.max((1,2))),axis=1).tolist()
        def limits(extra):
            delta=motion[1:]-motion[0]
            o.check(np.all(delta!=0),"Zero sensitivity")
            radius=(.30+extra)/abs(delta)
            centre=(obs-motion[0])/delta
            return max(0.,np.max(centre-radius)),min(1.,np.min(centre+radius))
        records[r]=dict(acquisitions=sha256(''.join(signatures).encode()).hexdigest(),index=grid.tolist(),
           bracket=electric(grid[1,0,0],r,k0,dt),max_crop=crop,max_axial_error=max(error),
           limits=limits(0),sampling_only=limits(.10),controls=eligible,shift_nm=bounds(motion),relative_change=bounds(ratio),
           peak=np.all(abs(motion-obs)<=.3,axis=(1,2)).tolist(),
           trend=bool(np.all(ratio>0)),partial=bool(np.all((ratio>=.5)&(ratio<=1))),
           hull=bool(motion.min()<=obs+.3 and motion.max()>=obs-.3))
    return records


if __name__=="__main__":
    import resource
    import sys
    resource.setrlimit(resource.RLIMIT_AS,(1850*1024**2,)*2)
    data,folder,path=map(Path,sys.argv[1:])
    report=review(data,folder)
    with path.open("xb") as f:
        f.write(gzip.compress(json.dumps(report,allow_nan=False,separators=(",",":")).encode(),mtime=0))
