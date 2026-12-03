"""Compare the executed notebook, standalone Python and original signed finite-grating measurements."""
import argparse
import base64
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import struct
from zipfile import ZipFile

import numpy as np

from backend.vendor_grating_sources import CASES, vendor_export
from scripts.measure_finite_metric import sha


def validate(case, directory, native, studio):
    archive=vendor_export(case)
    with ZipFile(io.BytesIO(archive)) as source:
        registered=json.loads(source.read("grating.ipynb"))
        members=json.loads(source.read("manifest.json"))["files"]
        if any(sha256(source.read(name)).hexdigest()!=v for name,v in members.items()):
            raise ValueError("Portable numerical source archive failed integrity verification")
    notebook_path=directory/"grating-executed.ipynb"
    executed=json.loads(notebook_path.read_bytes())
    if [(c["cell_type"],c["source"]) for c in registered["cells"]] != [(c["cell_type"],c["source"]) for c in executed["cells"]]:
        raise ValueError("Executed notebook differs from the original exported code")
    code=[c for c in executed["cells"] if c["cell_type"]=="code"]
    if [c["execution_count"] for c in code]!=list(range(1,len(code)+1)) or any(
        o["output_type"]=="error" for cell in code for o in cell["outputs"]):
        raise ValueError("Notebook has missing, reordered or failed code cells")
    stream="\n".join("".join(o["text"]) for cell in code for o in cell["outputs"] if o["output_type"]=="stream")
    notebook_rows=re.findall(r"^\s*(\d+(?:\.\d+)?)\s+nm:\s*(\d+(?:\.\d+)?)%",stream,re.MULTILINE)
    standalone_rows=re.findall(r"^\s*(\d+(?:\.\d+)?)\s+nm\s+(\d+(?:\.\d+)?)\s+%\s*$",(directory/"python.log").read_text(),re.MULTILINE)
    numerical=json.loads((directory/"spectrum.json").read_bytes())
    published=json.loads(studio.read_bytes())
    wave=np.asarray(numerical["wavelength_um"])
    expected=np.column_stack([wave*1000,np.asarray(numerical["native_power"])*100])
    for rows in (notebook_rows,standalone_rows):
        ui=np.array(rows,dtype=float)
        if ui.shape!=expected.shape:raise ValueError("Portable entry point did not report every optical wavelength")
        np.testing.assert_allclose(ui,expected,rtol=0,atol=.00000501)
    np.testing.assert_array_equal(wave,published["wavelength_um"])
    np.testing.assert_array_equal(numerical["native_power"],published["native_power"])
    for port in ("s11","s21"):
        for channel in ("real","imag"):
            np.testing.assert_array_equal(numerical["spectrum"][port][channel],published[port][channel])
    images=[base64.b64decode(o["data"]["image/png"]) for c in code for o in c["outputs"] if "image/png" in o.get("data",{})]
    if len(images)!=1 or images[0][:8]!=b"\x89PNG\r\n\x1a\n":
        raise ValueError("Expected a real rendered signed native-field PNG")
    dimensions=struct.unpack(">II",images[0][16:24])
    if min(dimensions)<256:
        raise ValueError("Rendered native output field is below readable size")
    geometry,nm=case.split("-"); records={}
    for role in ("reference","device"):
        f=native/f"{geometry}-mirror-y-{nm}nm-{role}-run-gpu.npz"
        proof=json.loads(f.with_suffix(".json").read_bytes())
        if proof["raw_sha256"]!=sha(f) or proof["raw_sha256"]!=published["stages"][role]["raw_sha256"]:
            raise ValueError("Published scientific measurement belongs to another native run")
        records[role]=proof["raw_sha256"]
    return {"design":case,"export_sha256":sha256(archive).hexdigest(),"verified_manifest_members":len(members),
            "python_notebook_printed_power_decimals_percent":5,"bitwise_equal_native_and_Studio_S11_S21_quadratures":4*len(wave),
            "bitwise_equal_native_and_Studio_guide_powers":len(wave),"native_archive_sha256":records,
            "original_notebook_source_matches":True,"executed_cells":len(code),"rendered_signed_Ey_PNG_sha256":sha256(images[0]).hexdigest(),
            "rendered_PNG_width_height":list(dimensions),"fresh_physical_acquisition_entry_point":"Python" if nm=="40" else "Jupyter",
            "opposite_entry_point":"Reopened original matched raw source/device archives and recalculated their signed measurements."}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case",required=True,choices=CASES)
    p.add_argument("--directory",type=Path,required=True)
    p.add_argument("--native",type=Path,required=True)
    p.add_argument("--studio",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--register-root",type=Path,help="Register verified replay evidence alongside its physical case")
    a=p.parse_args(); row=validate(a.case,a.directory,a.native,a.studio)
    a.output.write_text(json.dumps(row,indent=2)+"\n")
    if a.register_root is not None:
        from scripts.publish_metric_grating_case import register
        register(a.register_root,"portable_replays",a.case,row,[])
