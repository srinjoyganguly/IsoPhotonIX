"""Exercise the public local-download route and its original Python and Jupyter programs."""
import argparse
import ast
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

from fastapi.testclient import TestClient
from backend.app import app


def audit(kernel, scratch, resolution=16):
    endpoint="/api/hierarchy/example/fdtdx"
    with TestClient(app) as client:
        response=client.get(endpoint,params={"resolution":resolution})
        download=client.get(endpoint,params={"resolution":resolution,"archive":"true"})
        response.raise_for_status()
        download.raise_for_status()
    data=response.json()
    expected={"mask_sha256":data["mask"]["mask_sha256"],"counts":data["counts"],"samples":data["samples"]}
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        root=Path(tmp).resolve()
        with ZipFile(io.BytesIO(download.content)) as z:
            manifest=json.loads(z.read("manifest.json"))
            if set(z.namelist())!=set(manifest)|{"manifest.json"}:
                raise ValueError("Portable bundle members differ from its manifest.")
            for name,value in manifest.items():
                if Path(name).is_absolute() or ".." in Path(name).parts or hashlib.sha256(z.read(name)).hexdigest()!=value:
                    raise ValueError("Portable member differs from the download manifest.")
            z.extractall(root)
        env=os.environ.copy()
        env.update(PYTHONPATH=str(root),PYTHONDONTWRITEBYTECODE="1",PATH=str(kernel.absolute().parent)+os.pathsep+env["PATH"],
                   JUPYTER_RUNTIME_DIR=str(root/"jupyter"),IPYTHONDIR=str(root/"ipython"))
        result=subprocess.run([sys.executable,"replay.py","--field-csv","fields.csv"],cwd=root,env=env,capture_output=True,text=True,check=True,timeout=60)
        if json.loads(result.stdout)!=expected:
            raise ValueError("Portable Python differs from the API measurements.")
        cuts=data["field_cuts"]
        with (root/"fields.csv").open() as stream:
            csv_rows=list(csv.DictReader(stream))
        expected_fields=[(r["incoming"],r["outgoing"],wavelength,r["x_um"],y,r["z_um"],*v)
                         for r in cuts["rows"] for wavelength,values in zip(cuts["wavelength_um"],r["Ey_relative"])
                         for y,v in zip(r["y_um"],values)]
        actual_fields=[(v["input"],v["output"],*(float(v[k]) for k in ("wavelength_um","x_um","y_um","z_um","Ey_real_over_reference","Ey_imag_over_reference"))) for v in csv_rows]
        if actual_fields!=expected_fields:
            raise ValueError("Native field CSV differs from the measured E/H archive data.")
        program="""from pathlib import Path
import nbformat
from nbclient import NotebookClient
book=nbformat.read('replay.ipynb',as_version=4)
nbformat.validate(book)
NotebookClient(book,timeout=90,kernel_name='python3',resources={'metadata':{'path':str(Path.cwd())}}).execute()
nbformat.write(book,'executed.ipynb')
"""
        subprocess.run([str(kernel.absolute()),"-c",program],cwd=root,env=env,check=True,capture_output=True,timeout=150)
        book=json.loads((root/"executed.ipynb").read_bytes())
        review=next(c for c in book["cells"] if c["id"]=="review")["outputs"]
        if len(review)!=1 or review[0]["output_type"]!="execute_result":
            raise ValueError("Notebook did not display native signed coefficients.")
        target=[(r["channel"],r["fdtdx"],r["meep_serial"],r["reported_phase_difference_rad"],r["status"])
                for r in data["samples"] if abs(r["wavelength_um"]-1.55)<1e-10]
        if ast.literal_eval("".join(review[0]["data"]["text/plain"]))!=target:
            raise ValueError("Notebook complex values, phase eligibility or status differ from the public route.")
        printed=next(c for c in book["cells"] if c["id"]=="fields")["outputs"]
        actual_trace=[tuple(map(float,line.split())) for block in printed for line in "".join(block["text"]).splitlines()]
        wanted=next(r for r in cuts["rows"] if r["incoming"]=="left_lower" and r["outgoing"]=="right_lower")
        if actual_trace!=[(y,*field) for y,field in zip(wanted["y_um"],wanted["Ey_relative"][1])]:
            raise ValueError("Executed notebook changed the physical position or complex transverse field.")
        return dict(field_csv_samples=len(csv_rows),notebook_field_samples=len(actual_trace),endpoint=endpoint,acquisition_sources_checked=len(data["transported_source_sha256"]),
                    checksummed_archive_members=len(manifest),mask_sha256=expected["mask_sha256"],
                    native_nvidia_stage_count=len(data["stages"]),python_equal_rows=len(expected["samples"]),
                    notebook_equal_rows=len(target),counts=data["counts"],python_sha256=manifest["replay.py"],
                    notebook_sha256=manifest["replay.ipynb"],result_sha256=manifest["docs/verification/hierarchy-fdtdx-gpu.json" if resolution==16 else "docs/verification/hierarchy-fdtdx-refinement.json"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("kernel","scratch","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--resolution",type=int,choices=(16,20),default=16)
    args=p.parse_args()
    args.output.write_text(json.dumps(audit(args.kernel,args.scratch,args.resolution),indent=2,allow_nan=False)+"\n")
