"""Native r40 Meep extension. Run sources first, then each straight, then each step."""
import os
import resource
import time
from unittest.mock import patch

from scripts import measure_weak30 as m

PLAN=m.DOC/"vector-eme-weakmesh30-protocol.json"
ROOT=m.ROOT/"r40"
SRC=ROOT/"sources"
GATE=ROOT/"admission.json"
REF=m.OLD/"recovered"/"w6.0-p0.75"


def identity():
    for p,h in m.read(PLAN)["pins"].items():
        if m.sha(p)!=h:
            raise ValueError(p)
    parent=m.identity(500)
    parent.pop("dx")
    return dict(parent=parent,mesh=40,protocol=m.sha(PLAN),worker=m.sha(__file__))


def adjacent():
    p=m.BASE/"THIRD-460-460"/"receipt.json"
    q=m.OLD/"source-factorial"/"w460-r32-span6.0"/"receipt.json"
    if (m.read(m.STEP)["meep"][1]["receipt_sha256"]!=m.sha(p)
          or m.read(p)["configuration"]["source_identities"]["460"]!=m.sha(q)):
        raise ValueError("Changed weak source")
    return q


def admitted(p):
    a=m.read(p)
    if m.sha(p.with_name("fields.npz"))!=a["fields_sha256"]:
        raise ValueError("Changed native fields")
    return [v["band"] for v in a["candidates"]
            if v["admitted"] and all(v["gates"].values()) and v["light_line_surplus"]>0]


def sources(create=False):
    import measure_third_meep_step as s
    import probe_weak_source_dispersion as probe
    record={}
    ok=admitted(adjacent())==[1]
    for w in (500,460):
        p=s.launch_file(SRC,w,40,6.,True)
        if create or p.exists():
            probe.run(SRC,[m.EME,REF],40,6.,w)
        record[str(w)]=m.sha(p)
        ok=ok and admitted(p)==[1]
    choices=[dict(mesh=40,span_um=6.)] if ok else []
    report=dict(key=identity(),sources=record,adjacent=m.sha(adjacent()),eligible_bilateral_settings=choices)
    if create and not GATE.exists():
        m.save(GATE,report)
    if m.read(GATE)!=report or not ok:
        raise ValueError("Source gates")


def purity(w):
    from analyze_third_meep_straight import analyze
    p=ROOT/f"vector-eme-third-meep-straight-{w}-r40.json"
    row=analyze(ROOT,SRC,m.EME,REF,w,refined=True)
    if not p.exists():
        m.save(p,row)
    if m.read(p)!=row or not row["physical_purity_gate"]:
        raise ValueError("Straight gate")
    return p


def target(a,b):
    return ROOT/f"THIRD-{a}-{b}"


def drive(a,b,mode):
    import meep as mp
    import measure_third_meep_step as s
    sources()
    folder=target(a,b)
    folder.mkdir(exist_ok=True)
    key=dict(identity(),ports=[a,b],gate=m.sha(GATE))
    if a!=b:
        key["references"]=[m.sha(purity(w)) for w in (a,b)]
    if mode!="verify":
        if (folder/"receipt.json").exists():
            raise FileExistsError(folder)
        restart=ROOT/f"restart-{a}-{b}"
        restart.mkdir(exist_ok=mode=="resume")
        m.save(restart/f"launch-{time.time_ns()}.json",dict(key=key,mode=mode))
        class Run(mp.Simulation):
            def run(self,**kw):
                if "until_after_sources" not in kw:
                    return super().run(**kw)
                if mode=="resume":
                    m.restore(mp,self,restart,key)
                start=self.timestep()
                def tick(sim):
                    if sim.timestep()>start and sim.timestep()%1024==0:
                        m.checkpoint(sim,restart,key)
                return super().run(tick,**kw)
        with patch.object(mp,"Simulation",Run):
            s.acquire(ROOT,SRC,(a,b),mesh=40,refined=True)
        m.save(folder/"run.json",dict(key=key,receipt=m.sha(folder/"receipt.json"),mode=mode,
                                      peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    data=s.verified(folder)
    row=m.read(folder/"run.json")
    if row["key"]!=key or row["receipt"]!=m.sha(folder/"receipt.json"):
        raise ValueError("Changed receipt")
    t,u=data["physical_meep_time_um_c"]
    if abs(u-96.828125)>.0125 or abs(u-t-30)>1e-10 or abs(80*u-data["actual_steps"])>1e-9:
        raise ValueError("Different clocks")
    if a==b:
        purity(a)
    print(a,b,t,u,row["peak"])


def run():
    import meep as mp
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=["sources","straight","step"])
    cli.add_argument("width",nargs="?",type=int,choices=[500,460])
    cli.add_argument("--mode",choices=["new","resume","verify"],default="new")
    args=cli.parse_args()
    if (len(os.sched_getaffinity(0))!=1 or os.environ.get("CUDA_VISIBLE_DEVICES")!="" or mp.is_single_precision()
        or mp.__version__!="1.35.0" or mp.count_processors()!=1
        or m.sha(mp._meep.__file__)!=identity()["parent"]["native"]):
        raise ValueError("Require native CPU")
    mp.verbosity(0)
    if args.action=="sources":
        sources(True)
    else:
        a=args.width
        if a is None:
            cli.error("Width required")
        drive(a,a if args.action=="straight" else 960-a,args.mode)


if __name__=="__main__":
    run()
