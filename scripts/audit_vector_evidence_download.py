"""Execute the original unmodified evidence Python and notebook members against the local API response."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

from fastapi.testclient import TestClient
from backend.app import app


def audit(kernel_python, scratch):
    client = TestClient(app)
    endpoint = "/api/modes/vector-eme/benchmarks"
    source = client.get(endpoint)
    actual = client.get(endpoint + "?archive=true")
    source.raise_for_status()
    actual.raise_for_status()
    expected = source.json()
    with tempfile.TemporaryDirectory(dir=scratch) as temporary:
        folder = Path(temporary).resolve()
        with zipfile.ZipFile(io.BytesIO(actual.content)) as archive:
            archive.extractall(folder)
        result = subprocess.run([sys.executable,"-I",str(folder/"inspect_evidence.py")],
                                cwd=folder,capture_output=True,text=True,check=True,timeout=60)
        if json.loads(result.stdout) != expected:
            raise ValueError("Offline Python did not reproduce the original API response.")
        program = """from pathlib import Path
import nbformat
from nbclient import NotebookClient
book=nbformat.read('inspect.ipynb',as_version=4)
nbformat.validate(book)
NotebookClient(book,timeout=90,kernel_name='python3',resources={'metadata':{'path':str(Path.cwd())}}).execute()
nbformat.write(book,'executed.ipynb')
"""
        env = os.environ.copy()
        env.update(PATH=str(kernel_python.absolute().parent)+os.pathsep+env["PATH"],
                   JUPYTER_RUNTIME_DIR=str(folder/"jupyter"),IPYTHONDIR=str(folder/"ipython"),
                   PYTHONDONTWRITEBYTECODE="1")
        subprocess.run([str(kernel_python.absolute()),"-c",program],cwd=folder,env=env,
                       capture_output=True,check=True,timeout=150)
        book = json.loads((folder/"executed.ipynb").read_bytes())
        import ast
        cells={c["id"]:c for c in book["cells"]}
        def displayed(name):
            outputs=cells[name]["outputs"]
            if len(outputs)!=1 or outputs[0]["output_type"]!="execute_result":
                raise ValueError(f"Notebook {name} did not display the stored values.")
            return ast.literal_eval("".join(outputs[0]["data"]["text/plain"]))
        periodic=[(r["pol"],r["mesh"],r["widths_nm"],r["mpb_R"],r["eme_R"]) for r in expected["periodic"] if r["geometry"]=="Matched material"]
        guides=[(r["method"],r["mesh"],r["neff"],r["mode_assigned_alpha_per_um"],r["identity"],r["field_status"]) for r in expected["tidy"]]
        if displayed("review")!=periodic or displayed("modes")!=guides:
            raise ValueError("Executed notebook displays differ from the native measured rows.")
        if displayed("cluster") != expected["cluster_modes"]:
            raise ValueError("The basis-independent guide field limits changed in notebook replay.")
        weak=[(r["width_um"],r["window_um"],r["native_n"],r["tidy_n"],r["EH_overlap"],r["scattering_phase_status"]) for r in expected["weak_modes"]]
        if displayed("cutoff")!=weak:
            raise ValueError("The independent weak-mode fields or scattering status changed in notebook replay.")
        radiation=[(r["window_um"],r["auxiliary"],r["third_left"],r["third_right"],r["status"]) for r in expected["radiation"]]
        if displayed("radiation")!=radiation:
            raise ValueError("The original six-port radiation-basis rows changed in independent notebook replay.")
        launches=[(r["width_nm"],r["real_n"],r["overlap"],r["admitted"],r["straight_purity"],r["straight_through"]) for r in expected["third_launch"]]
        if displayed("launch")!=launches:
            raise ValueError("The source light-line and propagation checks changed in the independent notebook.")
        grid=[(r["width_nm"],r["mesh"],r["aperture_um"],r["light_line_surplus"],r["admitted"]) for r in expected["source_mesh"]]
        if displayed("source-mesh")!=grid:
            raise ValueError("The signed light-line surpluses changed in the independent source mesh notebook.")
        if displayed("fine-step")!=expected["refined_weak"]:
            raise ValueError("The bilateral junction and signed-plane controls changed in the notebook.")
        return dict(notebook_four_mode_bounds=len(expected["cluster_modes"]),notebook_refined_weak_counts={k:len(v) for k,v in expected["refined_weak"].items()},notebook_source_mesh_rows=len(grid),notebook_independent_launches=len(launches),notebook_radiation_rows=len(radiation),notebook_weak_mode_rows=len(weak),local_endpoint=endpoint, python_summary_equal=True, notebook_signed_step_rows=len(periodic),
            notebook_independent_mode_rows=len(guides),missing=expected["missing"],source_sha256=expected["source_sha256"],
            python_sha256=hashlib.sha256((folder/"inspect_evidence.py").read_bytes()).hexdigest(),
            notebook_sha256=hashlib.sha256((folder/"inspect.ipynb").read_bytes()).hexdigest())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("kernel_python","scratch","result"):
        parser.add_argument(key,type=Path)
    opts=parser.parse_args()
    opts.result.write_text(json.dumps(audit(opts.kernel_python,opts.scratch),indent=2,allow_nan=False)+"\n")
