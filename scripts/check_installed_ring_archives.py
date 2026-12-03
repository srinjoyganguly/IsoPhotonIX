"""Audit offline sources in four ring exports obtained from an installed wheel through its normal HTTP API."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main(installation, wheel, output):
    root = (installation/"isophotonix/_app").resolve()
    sys.path.insert(0,str(root))
    from fastapi.testclient import TestClient
    from backend.calibration_replay import verify_source
    from backend.runtime import ROOT
    if ROOT != root:
        raise ValueError("This check must load the installed application tree.")
    with zipfile.ZipFile(wheel) as native:
        for file in ("backend/app.py","backend/calibrations.py","backend/calibration_replay.py",
                     "backend/ring_refinement_evidence.py","docs/verification/ring-plotted-spectra.json.gz"):
            if native.read("isophotonix/_app/"+file) != (root/file).read_bytes():
                raise ValueError("The executable installation differs from the supplied wheel.")
    records = []
    routes=(("lumerical","legacy",20),("tidy3d","legacy",20),("lumerical","reciprocal-wall",20),("lumerical","reciprocal-wall",24))
    with TemporaryDirectory() as tmp:
        os.environ["ISOPHOTONIX_DATA_DIR"]=tmp
        from backend.app import app
        client=TestClient(app)
        for geometry,interface,mesh in routes:
            cfg=dict(case="ring-3d",solver="fdtdx",device="gpu",geometry_3d=geometry,ring_interface=interface,resolution=mesh)
            resp=client.post("/api/reproduce/calibration",json=cfg)
            resp.raise_for_status()
            base=Path(tmp)/(geometry+"-"+interface+str(mesh))
            with zipfile.ZipFile(io.BytesIO(resp.content)) as bundle:
                if bundle.testzip() or any(not (base/n).resolve().is_relative_to(base.resolve()) for n in bundle.namelist()):
                    raise ValueError("Invalid archive member.")
                bundle.extractall(base)
            settings=json.loads((base/"config.json").read_bytes())
            if any(settings[k] != v for k,v in cfg.items()):
                raise ValueError("The exported optical geometry or device changed.")
            checked=verify_source(base)
            for name in checked["files"]:
                if name.endswith(".py"):
                    compile((base/name).read_bytes(),name,"exec")
            note_files=list(base.glob("*.ipynb"))
            if len(note_files)!=1:
                raise ValueError("Expected one offline simulation notebook.")
            note=json.loads(note_files[0].read_bytes())
            code=[c for c in note["cells"] if c["cell_type"]=="code"]
            for c in code:
                compile("".join(c["source"]),note_files[0].name,"exec")
            if not code or not (base/"docs/licenses/FDTDX-MIT.txt").is_file():
                raise ValueError("The numerical notebook or solver license is missing.")
            # --help does not dispatch a physical run or acquire the GPU.
            cli=subprocess.run([sys.executable,"-I",str(base/"run.py"),"--help"],cwd=base,
                               capture_output=True,text=True,timeout=20)
            if cli.returncode or "--output" not in cli.stdout:
                raise ValueError("Installed archived numerical runner failed to open.")
            specimen=next(k for k in checked["files"] if k.startswith("source/") and k.endswith(".py"))
            with (base/specimen).open("ab") as changed:changed.write(b"\n# modified local verification copy\n")
            try:
                verify_source(base)
            except ValueError:
                rejected=True
            else:
                raise ValueError("Modified numerical source passed its archived seal.")
            records.append(dict(geometry=geometry,interface=interface,resolution=mesh,http=resp.status_code,
                bytes=len(resp.content),zip_sha256=sha(resp.content),manifest_sha256=sha((base/"manifest.json").read_bytes()),
                members_verified=len(checked["files"]),compiled_notebook_cells=len(code),native_worker=checked["worker"],
                tampered_source_rejected=rejected,installed_runner_help_passed=True))
        unsupported=client.post("/api/reproduce/calibration",json=dict(case="ring-3d",solver="fdtdx",device="gpu",
            geometry_3d="tidy3d",ring_interface="reciprocal-wall",resolution=20))
        if unsupported.status_code!=422:
            raise ValueError("Unqualified reciprocal Tidy3D route was not refused.")
        counts={}
        for port in ("reflection","through","drop","add_side"):
            for observable in ("power","phase"):
                r=client.get("/api/calibrations/ring-refinement/spectrum",params=dict(port=port,observable=observable))
                r.raise_for_status()
                d=r.json()
                if len(d["wavelength_nm"])!=1003 or len(d["runs"])!=4:
                    raise ValueError("The installed signed spectra were incomplete.")
                counts[port+"_"+observable]={row["id"]:row["accepted"] for row in d["runs"]}
    output.write_text(json.dumps(dict(wheel_sha256=sha(wheel.read_bytes()),wheel_filename=wheel.name,
        archived_routes=records,unmeasured_reciprocal_tidy3d_status=unsupported.status_code,
        installed_spectrum_accepted_counts=counts,additional_native_steps=0,scope="Four complete design exports generated by the installed wheel; normal HTTP responses, numerical settings, every manifest member, Python runner help, notebook-cell compilation and tamper rejection verified. Full native NVIDIA finer-ring Python and notebook replay is independently recorded."),indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("installation","wheel","output"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    main(a.installation.resolve(),a.wheel.resolve(),a.output.resolve())
