"""Measure one real, detached process tree at a time. Run from the checkout root."""
import argparse
import os,resource,subprocess,shutil,zipfile,time,json,stat,urllib.request
from pathlib import Path
from scripts.check_meep_cuda_slab import board_usage,digest
from backend import solver_environment as env
from scripts.review_dense_studio import memory


def main():
    if not __debug__:
        raise ValueError("Use a controller with assertion checks enabled")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role",choices=("studio","python","notebook"))
    parser.add_argument("home",type=Path,help="New local experiment directory for Studio and the two replays")
    parser.add_argument("--build",type=Path,help="Local build verification receipt, required for Studio")
    args=parser.parse_args()
    role=args.role
    root=Path(__file__).resolve().parents[1]
    stage=root/".isophotonix-scratch-v1"
    ctrl=root/".venv/bin/python"
    nb=root/".local/notebook-qa/bin/python"
    solver=root/".local/meep-cuda/bin/python"
    home=args.home.absolute()
    if not home.is_relative_to(root/"datasets") or home.resolve()!=home or home==root/"datasets":
        parser.error("Use a dedicated path below the local datasets directory")
    if (args.build is not None)!=(role=="studio"):
        parser.error("Supply --build only for the Studio acquisition")
    if not os.environ.get("PHOTONICS_GPU_LOCK") or not Path(os.environ["PHOTONICS_GPU_LOCK"]).is_absolute():
        parser.error("Use the shared absolute GPU lock path")
    replay=home/"replay"
    path=home if role=="studio" else home/role
    assert home.absolute()==home.resolve() and path.absolute()==path.resolve()
    path.mkdir(mode=0o700)
    assert (home/"studio.zip").exists()==(role!="studio")
    setting=dict(os.environ,MEEP_GPU_PYTHON=str(solver),MEEP_PYTHON=str(root/".local/meep-conda/bin/python"),
                UCX_TLS="self",PYTHONNOUSERSITE="1",PYTHONDONTWRITEBYTECODE="1")
    for key in ("PYTHONPATH","CUDA_VISIBLE_DEVICES","JAX_PLATFORMS","PYTHONSAFEPATH","MEEP_ALLOW_CPU_FALLBACK"):
        setting.pop(key,None)
    def check_bundle(extract):
        with zipfile.ZipFile(home/"studio.zip") as archive:
            assert len(set(archive.namelist()))==len(archive.namelist())
            assert sum(i.file_size for i in archive.infolist())<600*1024**2
            if extract:
                replay.mkdir(mode=0o700)
            for entry in archive.infolist():
                name=entry.filename
                dest=replay/name
                assert dest.absolute()==dest.resolve() and dest.is_relative_to(replay)
                assert not entry.is_dir() and not stat.S_ISLNK(entry.external_attr>>16)
                if extract:
                    dest.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
                    with archive.open(entry) as src,dest.open("xb") as out:
                        shutil.copyfileobj(src,out)
                with archive.open(entry) as src,dest.open("rb") as saved:
                    while True:
                        part=src.read(1024*1024)
                        assert part==saved.read(1024*1024)
                        if not part:
                            break
            assert digest(replay/"reference/arrays.npz")==digest(next((home/"state/runs").glob("*/arrays.npz")))
    def read_sample():
        return json.loads((home/"sample.json").read_bytes())["export_sha256"]


    def run_studio(log):
        port=18185
        url="http://127.0.0.1:"+str(port)
        settings=dict(setting,PYTHONPATH=str(stage/"installed"))
        with (home/"server.log").open("x") as stream:
            proc=subprocess.Popen([ctrl,"-B","-m","isophotonix","web","--data-dir",home/"state","--port",str(port)],
                 cwd=stage/"ui",env=settings,stdout=stream,stderr=subprocess.STDOUT)
            try:
                for _ in range(100):
                    assert proc.poll() is None
                    try:
                        with urllib.request.urlopen(url+"/api/health",timeout=2) as response:
                            assert response.status==200
                            break
                    except OSError:time.sleep(.25)
                else:raise TimeoutError("studio startup")
                return subprocess.run(["node",root/"frontend/browser-studio52.cjs",url,path],
                     cwd=stage/"ui",env=setting,stdout=log,stderr=subprocess.STDOUT,timeout=380).returncode
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=15)
    if role=="studio":
        build=args.build
        assert json.loads(build.read_bytes())["offline_source_to_wheel_byte_identical"] is True
        for name,desc in json.loads(build.read_bytes())["artifacts"].items():
            assert digest(stage/"pair"/name)==desc["sha256"]
        whl,=(stage/"pair").glob("*.whl")
        with zipfile.ZipFile(whl) as z:
            assert len(z.namelist())==json.loads(build.read_bytes())["wheel_members"]
            for name in z.namelist():
                p=stage/"installed"/name
                assert p.absolute()==p.resolve() and p.is_relative_to(stage/"installed")
                if not name.endswith(".dist-info/RECORD"):assert p.read_bytes()==z.read(name), name
        shutil.copyfile(build,home/"build.json")
    elif role=="python":
        memory(home)
        assert read_sample()==digest(home/"studio.zip")
        check_bundle(True)
        command=[ctrl,"-B","study.py"]
    else:
        memory(home/"python")
        assert read_sample()==digest(home/"studio.zip")
        check_bundle(False)
        setting.update(IPYTHONDIR=str(path/"ipython"),MPLCONFIGDIR=str(path/"plot"),
                        JUPYTER_RUNTIME_DIR=str(path/"kernel"),PATH=str(nb.parent)+":"+setting["PATH"])
        command=[nb,"-B","-c",'''
import nbclient,nbformat,sys
book=nbformat.read("study.ipynb",as_version=4)
nbclient.NotebookClient(book,timeout=300,kernel_name="python3",allow_errors=False).execute()
with open(sys.argv[1],"x") as stream:nbformat.write(book,stream)
print([(c.execution_count,[o.output_type for o in c.outputs]) for c in book.cells if c.cell_type=="code"])
''',path/"executed.ipynb"]
    free=env.check_cuda_capacity(home)
    assert env.capacity_ok(free,env.FINE_GRID)
    with (path/"trial.log").open("x") as log, board_usage(path,"gpu") as board:
        start=time.monotonic()
        if role=="studio":status=run_studio(log)
        else:
            status=subprocess.run(command,cwd=replay,env=setting,stdout=log,
                         stderr=subprocess.STDOUT,timeout=350).returncode
        elapsed=time.monotonic()-start
    report=dict(**board,wall_s=elapsed,rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                status=status,prior_free=free,driver_sha256=digest(Path(__file__)))
    if role=="studio" and not status:
        report["export_sha256"]=digest(home/"studio.zip")
        report["browser_sha256"]=digest(root/"frontend/browser-studio52.cjs")
    with (path/"sample.json").open("x") as out:json.dump(report,out,allow_nan=False)
    print(report,flush=True)
    if status:
        print((path/"trial.log").read_text()[-1100:])
        raise SystemExit(status)
    print(memory(path))


if __name__=="__main__":
    main()
