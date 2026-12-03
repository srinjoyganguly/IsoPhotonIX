"""Review or rerun the two original editable guide projects and the independent Meep source locally."""
import argparse
import gzip
import io
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
CAPSULE_SHA="a65fb197bb64b04db384b484150380af4b654490191e073bee267a0a1d30fdbc"
LOGICAL_SHA="616157e4a4a25ddffab722e82d6dcaf3e161e802cc66642d821ea2bb0ca57726"
NAMES=("open-r24","recovered-r20")
MODES={"backend/"+s+".py" for s in ("archive_io","eme_engine","vector_eme_geometry","vector_eme_results","open_vector_modes","vector_eme")}
PHYSICS={"scripts/"+s+".py" for s in ("check_third_meep_source","measure_third_meep_step","measure_continuous_step",
         "measure_vector_step_meep","measure_open_vector_step_meep","recalibrate_vector_step_prisms","check_vector_step_material",
         "compare_vector_step_meep","analyze_third_meep_straight")}
PHYSICS|={"docs/verification/"+s+".json" for s in ("vector-eme-meep-step-protocol","vector-eme-meep-open-protocol","vector-eme-third-meep-source-protocol")}


def digest(data):
    return sha256(data).hexdigest()


def sources():
    path=HERE/"numerical-sources.json.gz"
    if path.stat().st_size>64*1024:raise ValueError("Oversized source capsule.")
    buf=path.read_bytes()
    if digest(buf)!=CAPSULE_SHA:raise ValueError("The recorded numerical source capsule changed.")
    with gzip.GzipFile(fileobj=io.BytesIO(buf),mode="rb") as source:
        content=source.read(256*1024+1)
    if len(content)>256*1024 or digest(content)!=LOGICAL_SHA:
        raise ValueError("The decompressed numerical source changed or exceeded its bound.")
    raw=json.loads(content);blobs=raw["blobs"]
    if set(raw["studies"])!=set(NAMES) or set(raw["native_meep"])!=PHYSICS or len(blobs)>32:
        raise ValueError("Unexpected study or acquisition source.")
    sets=[raw["native_meep"]]
    for name,study in raw["studies"].items():
        if set(study["sources"])!=MODES or digest((HERE/(name+".json")).read_bytes())!=study["project_sha256"]:
            raise ValueError("An editable project or signed numerical module changed.")
        sets.append(study["sources"])
    if {v for mapping in sets for v in mapping.values()}!=set(blobs):
        raise ValueError("Unreferenced or missing original input.")
    for expected,src in blobs.items():
        if not isinstance(src,str) or len(src.encode())>64*1024 or digest(src.encode())!=expected:
            raise ValueError("Original source integrity check failed.")
    return raw


def review():
    raw=sources()
    return dict(projects={name:dict(native_versions=s["versions"],signed_arrays=len(s["arrays"]),
                    original_snapshot_sha256=s["original_snapshot_sha256"]) for name,s in raw["studies"].items()},
                source_fields={width:[dict(band=b["band"],admitted=b["admitted"],n=b["real_n"]) for b in rows]
                               for width,rows in raw["expected_native_sources"].items()},
                original_500_nm_purity_passed=raw["expected_straight"]["physical_purity_gate"],source_sha256=CAPSULE_SHA)


def materialize(directory,mapping,blobs):
    for name,sha in mapping.items():
        path=directory/name;path.parent.mkdir(parents=True,exist_ok=True)
        if path.is_symlink() or path.parent.is_symlink():raise ValueError("Choose a real local output folder.")
        if path.exists() and digest(path.read_bytes())!=sha:raise ValueError("A previously staged original source changed.")
        if not path.exists():path.write_bytes(blobs[sha].encode())


# Runs in the explicitly selected native SciPy environment.
PORT_RUNNER="""
import hashlib,json,sys
from pathlib import Path
import numpy as np
import scipy
from backend import vector_eme_results
if not Path(vector_eme_results.__file__).resolve().is_relative_to(Path.cwd()):raise RuntimeError("An unintended numerical source supplied the modal solver.")
acquire=vector_eme_results.acquire
project,expected,base=(Path(x) for x in sys.argv[1:])
study=json.loads(expected.read_bytes());p=json.loads(project.read_bytes())
cfg=dict(p['studies'][0]['settings'],geometry=p['geometry'])
if {'numpy':np.__version__,'scipy':scipy.__version__}!=study['versions']:
    raise ValueError('The native SciPy and NumPy versions must match the recorded solver environment.')
base.mkdir(parents=True,exist_ok=True)
marker=base/'config.json'
if marker.exists() and json.loads(marker.read_bytes())!=cfg:raise ValueError('The stored project configuration changed.')
marker.write_text(json.dumps(cfg))
archive=base/'arrays.npz'
if not archive.exists():
    result=acquire(cfg,base);(base/'physics.json').write_text(json.dumps(result,allow_nan=False))
with np.load(archive,allow_pickle=False) as z:
    if set(z.files)!=set(study['arrays']):raise ValueError('Missing original numerical output array.')
    comparisons={}
    for name,spec in study['arrays'].items():
        a=z[name]
        comparisons[name]=list(a.shape)==spec['shape'] and str(a.dtype)==spec['dtype'] and hashlib.sha256(a.tobytes()).hexdigest()==spec['sha256']
    signed=np.array(study['reference_S']['real'])+1j*np.array(study['reference_S']['imag'])
    beta=np.array(study['reference_beta']['real'])+1j*np.array(study['reference_beta']['imag'])
    checks=dict(arrays_bitwise=comparisons,maximum_signed_S_delta=float(np.max(abs(z['S'][0]-signed))),
               maximum_complex_beta_delta=float(np.max(abs(z['beta'][0]-beta))))
(base/'native-reproduction.json').write_text(json.dumps(checks,indent=2)+'\\n')
if not all(comparisons.values()):raise ValueError('Numerical arrays differ from the recorded source. See native-reproduction.json.')
"""


def run(stage,output,solver_python):
    raw=sources();out=Path(output).resolve();out.mkdir(exist_ok=True,parents=True)
    label=out/"capsule-sha256.txt"
    if label.exists() and label.read_text().strip()!=CAPSULE_SHA:raise ValueError("This folder belongs to a different numerical source.")
    if not label.exists() and any(out.iterdir()):raise ValueError("Use an empty local output folder.")
    label.write_text(CAPSULE_SHA+"\n")
    solver=str(Path(solver_python).resolve())
    if not Path(solver).is_file():raise ValueError("Select the Python interpreter with the recorded numerical packages.")
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",PYTHONNOUSERSITE="1")
    for name in NAMES:
        study=raw["studies"][name];runtime=out/"sealed"/name
        materialize(runtime,study["sources"],raw["blobs"])
        initial=runtime/"backend"/"__init__.py"
        if initial.exists() and initial.read_bytes():raise ValueError("The sealed numerical package initializer changed.")
        initial.touch(exist_ok=True)
        expected=runtime/"expected.json";expected.write_text(json.dumps(study))
        env["PYTHONPATH"]=str(runtime)
        subprocess.run([solver,"-c",PORT_RUNNER,str(HERE/(name+".json")),str(expected),str(out/name)],cwd=runtime,env=env,check=True)
    report=dict(projects={name:json.loads((out/name/"native-reproduction.json").read_bytes()) for name in NAMES})
    if stage=="ports":return report
    runtime=out/"sealed"/"native"
    materialize(runtime,raw["native_meep"],raw["blobs"])
    env["PYTHONPATH"]=os.pathsep.join([str(runtime/"scripts"),str(out/"sealed"/"recovered-r20")])
    def execute(script,*args):
        subprocess.run([solver,str(runtime/"scripts"/script),*map(str,args)],cwd=runtime,env=env,check=True)
    check=("import meep,numpy; assert [meep.__version__,numpy.__version__]=="
           +repr([raw["native_meep_versions"]["meep"],raw["native_meep_versions"]["numpy"]])+", 'Native Meep and NumPy versions differ.'")
    subprocess.run([solver,"-c",check],cwd=runtime,env=env,check=True)
    source=out/"meep-source";source.mkdir(exist_ok=True)
    launches={}
    for width in (460,500):
        destination=source/f"measured-{width}.json"
        execute("check_third_meep_source.py",out/NAMES[0],out/NAMES[1],source,destination,"--width",width/1000)
        actual=json.loads(destination.read_bytes())["candidates"];ref=raw["expected_native_sources"][str(width)]
        branch=next(c for c in actual if c["band"]==1);target=next(c for c in ref if c["band"]==1)
        match=(branch["admitted"]==target["admitted"] and abs(branch["real_n"]-target["real_n"])<=1e-5 and
               min(v[2] for v in branch["overlap"])>=.95)
        if not match:raise ValueError("The independent Meep benchmark source changed its physical mode or cutoff decision.")
        launches[str(width)]=dict(real_n=branch["real_n"],admitted=branch["admitted"],reference_n_error=abs(branch["real_n"]-target["real_n"]))
    report["independent_Meep_sources"]=launches
    if stage=="sources":return report
    destination=out/"straight-measured.json"
    execute("measure_third_meep_step.py",out/"meep-time",source,500,500)
    execute("analyze_third_meep_straight.py",out/"meep-time",source,out/NAMES[0],out/NAMES[1],destination,"--width",500)
    measured=json.loads(destination.read_bytes());reference=raw["expected_straight"]
    a,b=(q["measurements"][-1] for q in (measured,reference))
    if measured["physical_purity_gate"]!=reference["physical_purity_gate"] or max(
            abs(a["through_power"]-b["through_power"]),abs(a["native_mode_fraction"][-1]-b["native_mode_fraction"][-1]))>1e-5:
        raise ValueError("The independent straight differs from its signed-source physics or original admission decision.")
    report["straight_500_nm"]=measured
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=("review","ports","sources","straight"),default="review")
    p.add_argument("--output",type=Path,default=Path("weak-guide-run"))
    p.add_argument("--solver-python",type=Path,default=Path(sys.executable));a=p.parse_args()
    print(json.dumps(review() if a.stage=="review" else run(a.stage,a.output,a.solver_python),indent=2,allow_nan=False))
