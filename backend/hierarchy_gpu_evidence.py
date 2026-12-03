"""Portable, source-bound native replay and offline review of the measured two-coupler CUDA reference."""
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

RESULT="docs/verification/hierarchy-fdtdx-gpu.json"
PREFLIGHT="docs/verification/hierarchy-fdtdx-preflight.json"
NATIVE_FILES=(
    "scripts/qualify_fdtdx_hierarchy.py","scripts/calibrate_fdtdx_multiport.py","scripts/calibration_checkpoint.py",
    "scripts/phase_polygon_material.py","scripts/gpu_timing.py","backend/__init__.py","backend/calibrated_geometry.py",
    "backend/adapters/__init__.py","backend/adapters/fdtdx_ports_adapter.py","backend/adapters/fdtdx_ports3d_adapter.py",
    "backend/adapters/fdtdx3d_adapter.py","backend/adapters/fdtdx_adapter.py",
    "examples/hierarchical-coupler/design.gds","examples/hierarchical-coupler/direct-em.json","docs/verification/hierarchy-fdtdx-protocol.json",
    "requirements-fdtdx-cuda.txt","requirements-fdtdx.txt","environment-fdtdx-cuda12-linux-64.lock",
    "LICENSE","docs/licenses/FDTDX-MIT.txt","docs/licenses/GDSTK-BSL-1.0.txt","docs/licenses/KLAYOUT-GPL-3.0.txt",
)


def source_files(root):
    files={path:(root/path).read_bytes() for path in NATIVE_FILES}
    files["scripts/__init__.py"]=b""
    return files


def verified_result(root):
    result=json.loads((root/RESULT).read_bytes())
    if result["mask"]["mask_sha256"]!=sha256((root/"examples/hierarchical-coupler/design.gds").read_bytes()).hexdigest():
        raise ValueError("The independently simulated mask bytes have changed.")
    if result["protocol_sha256"]!=sha256((root/"docs/verification/hierarchy-fdtdx-protocol.json").read_bytes()).hexdigest():
        raise ValueError("The shipped preregistration differs from the original acquisition.")
    samples=result["samples"]
    if len(samples)!=48 or len(result["stages"])!=8:
        raise ValueError("The four-port three-wavelength study is incomplete.")
    identities={(s["wavelength_um"],s["incoming"],s["outgoing"]) for s in samples}
    if len(identities)!=48:
        raise ValueError("A four-port measurement was duplicated or missing.")
    for row in samples:
        measured,direct=complex(*row["fdtdx"]),complex(*row["meep_serial"])
        if not math.isclose(abs(measured-direct),row["complex_difference"],abs_tol=1e-12,rel_tol=1e-9):
            raise ValueError("Recorded signed amplitudes disagree with the reported complex difference.")
        if not row["strong"] and row["reported_phase_difference_rad"] is not None:
            raise ValueError("An unresolved weak signal was assigned a phase comparison.")
    for path,digest in result.get("transported_source_sha256",{}).items():
        data=b"" if path=="scripts/__init__.py" else (root/path).read_bytes()
        if sha256(data).hexdigest()!=digest:
            raise ValueError("The measured native source does not match this replay.")
    return result


REPLAY="""import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from review import verified_result

root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description='Inspect saved fields, or explicitly run the original two-coupler CUDA experiment.')
parser.add_argument('--target',choices=('review','gpu'),default='review')
parser.add_argument('--geometry-python',default=sys.executable,help='Interpreter with gdstk and KLayout')
parser.add_argument('--solver-python',default=sys.executable,help='Interpreter with the pinned FDTDX CUDA stack')
parser.add_argument('--output',type=Path,default=Path('new-hierarchy-measurement'))
args=parser.parse_args()
old=verified_result(root)
if args.target=='review':
    print(json.dumps({'mask_sha256':old['mask']['mask_sha256'],'counts':old['counts'],'samples':old['samples']},indent=2))
else:
    where=args.output.resolve()
    env=os.environ.copy()
    env.update(PYTHONPATH=os.pathsep.join([str(root),str(root/'scripts')]),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    for interpreter,stage in ((args.geometry_python,'mask'),(args.solver_python,'modes'),(args.solver_python,'cpu-through'),(args.solver_python,'gpu')):
        subprocess.run([interpreter,str(root/'scripts/qualify_fdtdx_hierarchy.py'),stage,str(where)],cwd=root,env=env,check=True)
    print(where/'gpu-r16/report.json')
"""


def replay_bundle(root):
    result=verified_result(root)
    files=source_files(root)
    for path in (RESULT,PREFLIGHT):
        files[path]=(root/path).read_bytes()
    files["review.py"]=Path(__file__).read_bytes()
    files["replay.py"]=REPLAY.encode()
    book=dict(nbformat=4,nbformat_minor=5,metadata={"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},
      cells=[dict(id="scope",cell_type="markdown",metadata={},source=["# Two-coupler four-port CUDA study\n","Review the eight measured native stages and their matched Meep comparisons. The final cell can rerun the local GPU study."]),
             dict(id="review",cell_type="code",metadata={},execution_count=None,outputs=[],source=["from pathlib import Path\n","from review import verified_result\n",
                 "study = verified_result(Path.cwd())\n","[(r['channel'], r['fdtdx'], r['meep_serial'], r['reported_phase_difference_rad'], r['status']) for r in study['samples'] if abs(r['wavelength_um']-1.55)<1e-10]"]),
             dict(id="gpu",cell_type="code",metadata={},execution_count=None,outputs=[],source=["import subprocess, sys\n","run_local_cuda = False\n",
                 "if run_local_cuda:\n","    subprocess.run([sys.executable, 'replay.py', '--target', 'gpu'], check=True)"])])
    files["replay.ipynb"]=json.dumps(book,indent=2).encode()
    files["README.txt"]=("Run python replay.py or open replay.ipynb from the extracted folder to inspect the original measurements.\n"
        "To repeat all native CPU gates and eight CUDA stages use python replay.py --target gpu --geometry-python /path/to/gds-python --solver-python /path/to/fdtdx-python. "
        "The geometry interpreter needs gdstk 1.0.0 and KLayout 0.30.2. The recorded CUDA dependency lock and the original source are included. "
        "The native GPU/CPU identity is verified in the acquisition. Measured archives remain under the explicit output folder.\n"
        "Each complex pair is [real, imaginary]. Phase comparisons for weak or unqualified samples are withheld.\n").encode()
    files["manifest.json"]=json.dumps({name:sha256(value).hexdigest() for name,value in files.items()},indent=2).encode()
    stream=BytesIO()
    with ZipFile(stream,"w",ZIP_DEFLATED) as archive:
        for name,data in files.items():
            archive.writestr(name,data)
    return stream.getvalue()
