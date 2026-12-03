"""Re-solve open-waveguide projects using the same five-file archive a Studio user downloads."""
import argparse
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from zipfile import ZipFile



def signed_checks(output):
    result={}
    for name in ("open-r24","recovered-r20"):
        data=json.loads((output/name/"native-reproduction.json").read_bytes())
        if (len(data["arrays_bitwise"])!=8 or not all(data["arrays_bitwise"].values()) or
                data["maximum_signed_S_delta"]!=0. or data["maximum_complex_beta_delta"]!=0.):
            raise ValueError("Replaying the original guide changed its signed modal data.")
        physics=json.loads((output/name/"physics.json").read_bytes())
        data["native"]={key:physics[key] for key in ("actual_device","device_name","versions","timings",
                                                     "grid_shape","reference_planes_x_um","qualified")}
        data["arrays_file_sha256"]=sha256((output/name/"arrays.npz").read_bytes()).hexdigest()
        result[name]=data
    return result


def fetch(destination):
    from fastapi.testclient import TestClient
    from backend.app import app
    from backend.vector_eme_evidence import PORTABLE_FILES, verify_archive
    response=TestClient(app).get("/api/modes/vector-eme/benchmarks?archive=true")
    response.raise_for_status()
    destination.mkdir(exist_ok=True,parents=True)
    with ZipFile(io.BytesIO(response.content)) as archive:
        archive.extractall(destination)
    verify_archive(destination)
    source=destination/"weak-guided-port"
    if set(p.name for p in source.iterdir())!=set(PORTABLE_FILES)|{"manifest.json"}:
        raise ValueError("The physical example is missing an original project, source or notebook.")
    return source


def checked_receipt(output,source,stage,elapsed,**kwargs):
    hashes=json.loads((source/"manifest.json").read_bytes())
    for name,digest in hashes.items():
        if sha256((source/name).read_bytes()).hexdigest()!=digest:
            raise ValueError("The downloaded numerical project changed during replay.")
    return dict(stage=stage,wall_seconds=elapsed,downloaded_source_sha256=hashes,projects=signed_checks(output),**kwargs)


def notebook(source,output,solver,kernel,stage):
    import nbformat
    from nbclient import NotebookClient
    doc=nbformat.read(source/"replay.ipynb",as_version=4)
    nbformat.validate(doc)
    cells={c.id:c for c in doc.cells}
    user_settings=cells["settings"].source
    if user_settings.count("STAGE = 'review'")!=1 or user_settings.count("OUTPUT = Path('weak-guide-run')")!=1:
        raise ValueError("Expected editable notebook settings changed.")
    cells["settings"].source=user_settings.replace("STAGE = 'review'",f"STAGE = {stage!r}").replace(
        "OUTPUT = Path('weak-guide-run')",f"OUTPUT = Path({str(output)!r})")
    # The kernel inherits the original downloaded source directory, as in JupyterLab.
    os.environ.update(PATH=str(kernel.parent)+os.pathsep+os.environ["PATH"],ISOPHOTONIX_WEAK_MODE_PYTHON=str(solver),
                      JUPYTER_RUNTIME_DIR=str(output.parent/"jupyter-runtime"),IPYTHONDIR=str(output.parent/"ipython"),
                      MPLCONFIGDIR=str(output.parent/"plot-settings"),PYTHONDONTWRITEBYTECODE="1")
    start=perf_counter()
    NotebookClient(doc,timeout=3600,kernel_name="python3",resources={"metadata":{"path":str(source)}}).execute()
    elapsed=perf_counter()-start
    executed=output.parent/(output.name+"-executed.ipynb")
    nbformat.write(doc,executed)
    images=[cell.data["image/png"] for cell in cells["field-plot"].outputs if "image/png" in cell.get("data",{})]
    if len(images)!=1:
        raise ValueError("The executed notebook did not display its calculated field and matrix.")
    import base64
    png=base64.b64decode(images[0],validate=True)
    if png[:8]!=b"\x89PNG\r\n\x1a\n":
        raise ValueError("The returned field view is not a valid PNG.")
    (output.parent/(output.name+"-field.png")).write_bytes(png)
    return checked_receipt(output,source,stage,elapsed,field_image_sha256=sha256(png).hexdigest(),
                           image_size_pixels=[int.from_bytes(png[i:i+4],"big") for i in (16,20)],
                           user_edited_cells=["settings"],executed_code_cells=sum(c.cell_type=="code" for c in doc.cells))


def compare_physical_replays(python_result,notebook_result,reference):
    python=json.loads(python_result.read_bytes())
    notebook=json.loads(notebook_result.read_bytes())
    if python["stage"]!="straight" or notebook["stage"]!="ports" or python["downloaded_source_sha256"]!=notebook["downloaded_source_sha256"]:
        raise ValueError("The independent physical Python and notebook runs must use the same original example.")
    projects={}
    for name,output in python["projects"].items():
        other=notebook["projects"][name]
        if output["arrays_file_sha256"]!=other["arrays_file_sha256"] or not all(
                all(r["arrays_bitwise"].values()) and r["maximum_signed_S_delta"]==r["maximum_complex_beta_delta"]==0
                for r in (output,other)):
            raise ValueError("Independent native re-solves have different original project arrays.")
        projects[name]=dict(arrays_sha256=output["arrays_file_sha256"],signed_arrays=sorted(output["arrays_bitwise"]),
            maximum_signed_S_delta=0.,maximum_complex_beta_delta=0.,native_versions=output["native"]["versions"],
            grid_shape=output["native"]["grid_shape"],reference_planes_x_um=output["native"]["reference_planes_x_um"],
            python_native_seconds=output["native"]["timings"]["total_s"],notebook_native_seconds=other["native"]["timings"]["total_s"])
    original=json.loads(reference.read_bytes());run=python["native_3D_straight"]
    last=original["measurements"][-1]
    return dict(downloaded_source_sha256=python["downloaded_source_sha256"],original_editable_projects=projects,
                actual_notebook=dict(executed_code_cells=notebook["executed_code_cells"],user_edited_cells=notebook["user_edited_cells"],
                   field_and_matrix_image_sha256=notebook["field_image_sha256"],image_pixels=notebook["image_size_pixels"],
                   independent_wall_seconds=notebook["wall_seconds"]),
                independent_Meep_launches=python["native_source_measurements"],independent_Meep_straight=run,
                original_straight_sha256=sha256(reference.read_bytes()).hexdigest(),
                straight_T_difference=run["T"]-last["through_power"],
                straight_native_purity_difference=run["native_purity"]-last["native_mode_fraction"][-1],
                same_physical_decision=run["reference_admitted"]==original["physical_purity_gate"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind",choices=("fetch","python","notebook"))
    for name in ("source","output","receipt"):
        p.add_argument(name,type=Path)
    p.add_argument("--stage",choices=("ports","sources","straight"),default="ports")
    p.add_argument("--solver",type=Path,required=True);p.add_argument("--kernel",type=Path)
    a=p.parse_args();source,output,receipt=(v.absolute() for v in (a.source,a.output,a.receipt))
    solver=a.solver.absolute()
    if a.kind=="fetch":
        print(fetch(source))
        return
    if a.kind=="notebook":
        answer=notebook(source,output,solver,a.kernel.absolute(),a.stage)
    else:
        start=perf_counter()
        log=output.parent/(output.name+"-"+a.stage+".log")
        with log.open("w") as f:
            subprocess.run([sys.executable,"-I",str(source/"replay.py"),"--stage",a.stage,
                            "--solver-python",str(solver),"--output",str(output)],
                           cwd=source,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=7200)
        answer=checked_receipt(output,source,a.stage,perf_counter()-start)
        if a.stage in ("sources","straight"):
            answer["native_source_measurements"]={}
            for width in (460,500):
                item=json.loads((output/"meep-source"/f"measured-{width}.json").read_bytes())
                mode=next(m for m in item["candidates"] if m["band"]==1)
                answer["native_source_measurements"][width]=dict(n_eff=mode["real_n"],admitted=mode["admitted"],
                                                                overlaps=[r[2] for r in mode["overlap"]])
        if a.stage=="straight":
            straight=json.loads((output/"straight-measured.json").read_bytes())
            fields=straight["measurements"][-1]
            answer["native_3D_straight"]=dict(actual_steps=straight["actual_steps"],grid=straight["full_grid"],
                    CPU_wall_seconds=straight["cpu_wall_s"],native_purity=fields["native_mode_fraction"][-1],
                    T=fields["through_power"],reference_admitted=straight["physical_purity_gate"])
    receipt.write_text(json.dumps(answer,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
