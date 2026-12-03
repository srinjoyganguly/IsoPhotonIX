"""Execute both standard exports of a completed sheet-study worker and retain exact comparison reports."""
import argparse
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile


def prepare(measured, directory):
    from backend.reproduce import study_bundle
    config=json.loads((measured/"config.json").read_bytes())
    archive=study_bundle(config,measured)
    directory.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        for name in z.namelist():
            path=(directory/name).resolve()
            if not path.is_relative_to(directory.resolve()):
                raise ValueError("Unexpected export member.")
            contents=z.read(name)
            if path.exists() and path.read_bytes()!=contents:
                raise ValueError("A saved export member differs; use a new replay folder.")
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(contents)


def execute(directory,solver_python):
    import nbformat
    from nbclient import NotebookClient
    directory=directory.resolve()
    config=json.loads((directory/"config.json").read_bytes())
    if config["solver"]!="fdtdx":
        raise ValueError("This qualification expects a physical FDTDX sheet study.")
    envvar="FDTDX_PYTHON"
    os.environ[envvar]=str(Path(solver_python).resolve())
    os.environ.update(OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1",MPLBACKEND="Agg")
    python_run=directory/"executed-python"
    if not (python_run/"reproduction-check.json").exists():
        subprocess.run([sys.executable,"study.py","--output",str(python_run)],cwd=directory,env=os.environ,check=True)
    saved=directory/"executed-local.ipynb"
    if not saved.exists():
        notebook=nbformat.read(directory/"study.ipynb",4)
        cell_timeout=1200 if config.get("sheet_mode_count",1)==2 else 300
        NotebookClient(notebook,timeout=cell_timeout,kernel_name="python3",resources={"metadata":{"path":str(directory)}}).execute()
        nbformat.write(notebook,saved)
    matches=list((directory/"output").glob("*/reproduction-check.json"))
    if len(matches)!=1:
        raise ValueError("Expected one unambiguous notebook comparison.")
    outcomes={}
    for name,file in (("python",python_run/"reproduction-check.json"),("notebook",matches[0])):
        r=json.loads(file.read_bytes())
        outcomes[name]=dict(all_arrays_exact=r["all_arrays_exact"],passed=r["passed"],arrays=len(r["arrays"]["arrays.npz"]),
            physical_clock_preserved=all(v["exact"] for v in r["recorded_physical_times"].values()),
            actual_device=r["actual_device"],local_max_abs_difference={k:v["max_abs_error"] for k,v in r["arrays"]["arrays.npz"].items() if not v["exact"]})
    (directory/"replay-checks.json").write_text(json.dumps(outcomes,indent=2,allow_nan=False)+"\n")
    if not all(r["passed"] for r in outcomes.values()):
        raise RuntimeError("Physical standalone comparison failed; see the measured receipt.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=("prepare","execute"))
    p.add_argument("directory",type=Path);p.add_argument("--measured",type=Path);p.add_argument("--solver-python",type=Path)
    a=p.parse_args()
    if a.action=="prepare":
        prepare(a.measured,a.directory)
    else:
        execute(a.directory,a.solver_python)
