"""Read the original native Meep files. Compare four registered signed lines per pair."""
import argparse
import gzip
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np
from scripts import fine_guide as study
from scripts.review_dense_guides import profile, relative

d,check = study.d,study.check
BASE = Path("docs/verification/meep-dense-standalone.json.gz")


def rows(axes,ey):
    """Use float64 XYZ arrays. Check three transverse profiles in two interpolation orders."""
    x,y,z=axes
    result = {"axis":profile(axes,ey.T)}
    for p in (1.,1.5,2.):
        u=np.linspace(-1,1,101)
        i,j,k=np.searchsorted(x,p), np.searchsorted(y,u), np.searchsorted(z,0.)
        check(all(np.all((a>0)&(a<len(b))) for a,b in ((i,x),(j,y),(k,z))),"Out of grid")
        def blend(vector,axis,indices,location):
            frac = (location-axis[indices-1])/(axis[indices]-axis[indices-1])
            return (1-frac)*vector[indices-1]+frac*vector[indices]
        line=blend(blend(blend(ey,x,i,p).T,z,k,0.),y,j,u)
        np.testing.assert_allclose([x[i-1]+x[i],z[k-1]+z[k]],[2*p,0.],rtol=0,atol=1e-13)
        alt=np.interp(u,y,np.mean(ey[i-1:i+1,:,k-1:k+1],axis=(0,2)))
        np.testing.assert_allclose(line,alt,rtol=1e-11,atol=1e-13)
        result[str(p)]=line
    return result


def gpu_clock(record,r):
    b,t=record['backend'],record['timing']
    check(t['platform']=='gpu' and t['device']=='cuda:0' and 'NVIDIA' in t['device_kind']
          and t['grid_shape']==[8*r,4*r,4*r] and t['cells']==128*r**3
          and t['steps']==36*r and t['spacing_um']==1/r and t['pml_cells']==3*r//4
          and t['step_batches']==1 and 0<t['synchronized_step_seconds']<=record['wall_s']
          and math.isclose(t['simulated_time_fs'],18/.299792458,rel_tol=1e-13)
          and math.isclose(t['dt_seconds'],.5/r/.299792458*1e-15,rel_tol=1e-13)
          and b['precision']=='double' and b['processes']==1 and t['acquisition_id'],
          "Inconsistent CUDA timing, precision or grid")
    return t['acquisition_id']


def evaluate(cuda):
    plan=json.loads(study.PLAN.read_bytes())
    check(d.digest(BASE)==plan["parent"],"Changed parent")
    parent=json.loads(gzip.decompress(BASE.read_bytes()))["cases"][-1]
    contours,results,seen={},{},set()
    for r,c in {40:d.CASES[40],**study.inputs()}.items():
        cpu=d.read(c,"cpu")
        path=d.HOME/(c["name"]+"-cpu")
        sig=d.digest(path/"record.json")
        if r==40:
            check(sig==parent["receipt"] and cpu==parent["record"],"Different 40 control")
        blocks=np.array(cpu["timing"]["segments"])
        check(blocks.shape==(6,2) and np.isfinite(blocks).all() and (blocks>0).all()
              and (blocks[:,1]>=blocks[:,0]).all() and cpu["steps"]==36*r
              and math.isclose(cpu["steps"]*cpu["dt_fs"],18/.299792458,rel_tol=1.e-13),
              "Invalid CPU intervals or clock")
        def field(k):
            return np.load(path/(k+".npy"),allow_pickle=False,mmap_mode="r")
        contours[r]=rows([field(a) for a in "xyz"],field("Ey"))
        if r==40:
            continue
        results[r]=dict(cpu=cpu,receipt=sig,segment_sum_s=float(blocks[:,1].sum()))
        if cuda:
            gpu=study.verify(c)
            key=gpu_clock(gpu,r)
            if r==44:
                study.next_size(gpu)
            check(key not in seen and key!=parent["gpu"]["timing"]["acquisition_id"],"Repeated CUDA record")
            seen.add(key)
            results[r].update(gpu=gpu,standalone=d.digest(d.HOME/(c["name"]+"-gpu")/"record.json"))
    metrics={f"{i}-{j}":{k:relative(a,contours[j][k]) for k,a in contours[i].items()}
             for i,j in combinations(contours,2)}
    return dict(plan=study.SHA,review=d.digest(Path(__file__)),parent=plan["parent"],cases=results,
                mesh=metrics,mesh_pass=all(m["passed"] for row in metrics.values() for m in row.values()),
                native_cuda_parity=True if cuda else None)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--cuda",action="store_true")
    args=p.parse_args()
    report=evaluate(args.cuda)
    with args.output.open("xb") as stream:
        stream.write(gzip.compress(json.dumps(report,allow_nan=False,separators=(',',':')).encode(),mtime=0))
    print(report["mesh"],report["mesh_pass"],report["native_cuda_parity"])
