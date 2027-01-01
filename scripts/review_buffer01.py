"""Admit one wider CUDA case only after CPU interpolation, parity and resource checks."""
from time import perf_counter
START=perf_counter()
import argparse
import gzip
import json
import math
import os
from pathlib import Path
import resource

import numpy as np
from scripts import fine52 as f, review_buffer_guide as old
from scripts.buffer01 import ID, baseline, case, check, d, directory, w, worker

GRIDS=(44,48,52)
LIMITS=dict(host=22290,device=12530,disk=4096)


def admit(r,prior,free):
    check(r in GRIDS and prior["steps"]==36*(r-4) and all(
        type(free.get(k)) is int and free[k]>=n for k,n in LIMITS.items()),"capacity or order")
    for peak in (prior["peak_kib"]/1024,prior["peak_board_mib"]-prior["baseline_mib"]):
        check(0<peak*(r/(r-4))**3<4096,"predicted memory")


def run(r,prior):
    import meep as mp
    key=worker(case(r),"gpu")
    key.update(cuda_study=ID,driver=d.digest(Path(__file__)))
    path=directory(r,"gpu")
    with d.env.native_gpu_lock():
        free=d.env.check_cuda_capacity(w.HOME)
        admit(r,prior,free)
        path.mkdir()
        with d.native.board_usage(path,"gpu") as board:
            mp.verbosity(0)
            opts,name=d.native._selection(mp,"gpu")
            v=mp.Vector3
            cell=v(8,4.5,4)
            def launch(t):
                return -math.cos(2*math.pi*t/1.55)*min(1.,max(0.,t/6.2))
            sim=mp.Simulation(**opts,resolution=r,cell_size=cell,Courant=.5,
                boundary_layers=[mp.PML(.75)],geometry=[
                    mp.Block(size=v(8,4.5,1.75),center=v(z=-1.125),material=mp.Medium(index=1.44)),
                    mp.Block(size=v(8,.75,.5),material=mp.Medium(index=2))],
                sources=[mp.Source(mp.CustomSource(launch,start_time=0,center_frequency=1/1.55),
                            component=mp.Ey,center=v(-2.75),size=v(0,.75,.5))])
            sim.init_sim()
            field=sim.fields
            dims=[field.gv.nx(),field.gv.ny(),field.gv.nz()]
            check(field.backend_name()=="cuda" and field.dt==.5/r and sim.timestep()==0
                  and dims==[8*r,9*r//2,4*r],"unexpected native placement")
            timer=d.native.StageTiming(d.native._Target("gpu",name))
            timer.begin_steps()
            try:
                with timer.step():
                    sim.run(until=18.)
                    check(np.isfinite(sim.get_field_point(mp.Ey,v())),"nonfinite field")
            finally:
                timer.end_steps()
            check(sim.timestep()==36*r and abs(sim.meep_time()-18)<1e-12,"clock")
            timing=timer.report(shape=dims,steps=sim.timestep(),dt_seconds=field.dt/.299792458*1e-15,
                                spacing_um=1/r,pml_cells=3*r//4)
            timing["compile_seconds"]=None
            volume=mp.Volume(center=v(),size=cell)
            for k in d.native.keys[3:]:
                np.save(path/k,sim.get_array(component=getattr(mp,k),vol=volume))
            for k,a in zip(d.native.keys[:3],sim.get_array_metadata(vol=volume)[:3],strict=True):
                np.save(path/k,a)
            report=dict(identity=key,arrays=w.inspect(path,r),device=name,actual=field.backend_name(),
                        timing=timing,backend=d.native._receipt(sim,True),steps=sim.timestep(),
                        dt_fs=field.dt/.299792458,free_mib=free,core=list(os.sched_getaffinity(0)))
        report.update(board,baseline_mib=int((path/"board.csv").read_text().splitlines()[0].split(",")[2]),
                      peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,wall_s=perf_counter()-START)
        d.atomic(path/"record.json",report)


def verify(r,prior,cpu):
    p=directory(r,"gpu")
    gpu=json.loads((p/"record.json").read_bytes())
    admit(r,prior,gpu["free_mib"])
    key=dict(worker(case(r),"gpu"),cuda_study=ID,driver=d.digest(Path(__file__)))
    log=p/"board.csv"
    rows=[line.split(",") for line in log.read_text().splitlines()]
    check(gpu["identity"]==key and gpu["arrays"]==w.inspect(p,r) and len(gpu["core"])==1
          and gpu["board_sha256"]==d.digest(log) and len(rows)==gpu["samples"]
          and {int(x[0]) for x in rows}=={0} and int(rows[0][2])==gpu["baseline_mib"]
          and max(int(x[2]) for x in rows)==gpu["peak_board_mib"],"CUDA receipt")
    d.compare(cpu,gpu)
    for k in d.native.keys:
        a,b=[np.load(q/(k+".npy"),mmap_mode="r",allow_pickle=False) for q in (directory(r,"cpu"),p)]
        check(np.array_equal(a,b),"numeric mismatch")
    return gpu


def review(r,mode):
    controls=baseline()
    base=f.PLAN.with_name("meep-52.json.gz")
    check(d.digest(base)=="e49ae2547590fbf946eee8cbcd2ed6afde927943d8ea72ca84073d8379b58d47"
          and d.digest(Path(old.__file__))=="42dbce40314e864ff12c02bfd6a8a64662d47ca256cec2bdf660e71f58c4f10b","changed references")
    fine=json.loads(gzip.decompress(f.BASE.read_bytes()))
    last=json.loads(gzip.decompress(base.read_bytes()))
    check(last["parent"]==d.digest(f.BASE) and last["mesh_pass"] and fine["mesh_pass"],"mesh controls")
    prior=w.read(case(40),"gpu")
    check(prior==controls["40"]["gpu"],"prior GPU")
    ids={old.clock(prior,40)}
    originals={40:d.CASES[40],**f.s.inputs(),52:f.case()}
    wide={40:old.lines(directory(40,"cpu"))}
    records={}
    for i in GRIDS:
        cpu=w.read(case(i),"cpu")
        folder=directory(i,"cpu")
        if i==44:
            check(cpu==controls["44"]["cpu"],"changed CPU baseline")
        else:
            check(cpu["free_mib"]["disk"]>=8192 and len(cpu["core"])==1,"CPU resources")
        c=originals[i]
        a=d.read(c,"cpu")
        check(a==(last if i==52 else fine["cases"][str(i)])["cpu"]
              and a["steps"]==cpu["steps"]==36*i and a["dt_fs"]==cpu["dt_fs"],"changed original")
        reference=old.lines(d.HOME/(c["name"]+"-cpu"))
        y=old.lines(folder)
        tests={str(k):{j:old.relative(x[j],y[j]) for j in y} for k,x in dict(wide,width=reference).items()}
        row=records[i]=dict(cpu=cpu,sha=d.digest(folder/"record.json"),tests=tests)
        check(all(len(m)==4 and all(v["passed"] for v in m.values()) for m in tests.values()),
              f"signed profiles failed {i}: {tests}")
        print("profiles",i,4*len(tests),flush=True)
        wide[i]=y
        if i==r and mode=="cpu":
            break
        if i==r and mode=="gpu":
            run(r,prior)
        prior=verify(i,prior,cpu)
        uid=old.clock(prior,i)
        check(uid not in ids,"duplicate GPU ID")
        ids.add(uid)
        row.update(gpu=prior,receipt=d.digest(directory(i,"gpu")/"record.json"))
        print("verified",i,uid,prior["wall_s"],prior["peak_kib"],prior["peak_board_mib"]-prior["baseline_mib"])
        if i==r:
            break
    return dict(plan=ID,reducer=d.digest(Path(__file__)),cases=records)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("cpu","gpu","review"))
    p.add_argument("resolution",type=int,choices=GRIDS)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    check((a.mode=="review")==bool(a.output),"review requires a new output file")
    result=review(a.resolution,a.mode)
    if a.output:
        with a.output.open("xb") as output:
            output.write(gzip.compress(json.dumps(result,separators=(",",":"),allow_nan=False).encode(),mtime=0))
