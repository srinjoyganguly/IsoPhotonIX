"""Audit a packaged original-job passport, archive and independently executed Python/Jupyter exports."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import numpy as np


def digest(data):
    return hashlib.sha256(data).hexdigest()


def archive_equal(reference, result):
    with np.load(reference,allow_pickle=False) as a,np.load(result,allow_pickle=False) as b:
        return set(a.files)==set(b.files) and all(a[k].shape==b[k].shape and a[k].dtype==b[k].dtype and
            a[k].tobytes()==b[k].tobytes() for k in a.files)


def recovered_ports(metadata):
    return [
        dict(wavelength_um=sample["wavelength_um"],section=side+1,mode=mode+1,**native["open_port_identity"])
        for sample in metadata["wavelengths"]
        for side,terminal in enumerate(sample["modes"])
        for mode,native in enumerate(terminal) if "open_port_identity" in native
    ]


def run(args):
    job=args.job.resolve();root=args.work.resolve()
    root.mkdir(parents=True,exist_ok=False)
    snapshot=root/"state"/"runs"/job.name;snapshot.mkdir(parents=True)
    for name in ("arrays.npz","config.json","metadata.json","implementation.zip","project.json","job.json","worker.log"):
        shutil.copyfile(job/name,snapshot/name)
    os.environ["ISOPHOTONIX_DATA_DIR"]=str(root/"state")
    sys.path.insert(0,str(args.install.resolve()))
    from isophotonix._resources import activate_backend
    app_root=activate_backend()
    if not app_root.is_relative_to(args.install.resolve()):raise ValueError("An unintended source checkout supplied the application.")
    from backend.app import app
    from fastapi.testclient import TestClient
    from importlib.metadata import version
    client=TestClient(app)
    def request(endpoint,params=None):
        r=client.get(f"/api/jobs/{job.name}/{endpoint}",params=params);r.raise_for_status();return r
    p=request("passport").json();num=p["numerical"]
    original=json.loads((job/"metadata.json").read_bytes());cfg=original["config"]
    for key in ("reference_planes_x_um","implementation_snapshot"):
        if num[key]!=original[key]:raise ValueError("Packaged passport changed original phase planes or source identity.")
    if cfg.get("mirror_sector") and (num.get("transverse_mirror_sector")!=cfg["mirror_sector"] or
            num["maximum_stored_EH_parity_residual"]>1e-7):
        raise ValueError("The packaged passport lost the selected mirror sector or its native full-grid identity.")
    identities=recovered_ports(original)
    if identities!=num.get("open_port_identities",[]):
        raise ValueError("The packaged passport lost the actual physical-port identities or rejected open poles.")
    source=digest((job/"implementation.zip").read_bytes())
    if source!=num["implementation_snapshot"]["sha256"]:raise ValueError("Unbound original implementation.")
    items=num["wavelength_status"][0]["inputs"];selected=items[args.channel]
    if selected["side"]!="right":raise ValueError("Choose a genuine right-input stored job for reverse-wave reconstruction.")
    gui=request("vector-eme",dict(section=args.section,channel=args.channel,fraction=args.fraction)).json()
    same=selected["mode_number"]-1
    def ascomplex(z):return complex(z["real"],z["imag"])
    assert ascomplex(selected["same_mode_t"])==complex(gui["S_re"][0][same][args.channel],gui["S_im"][0][same][args.channel])
    assert ascomplex(selected["same_mode_r"])==complex(gui["S_re"][0][args.channel][args.channel],gui["S_im"][0][args.channel][args.channel])
    with np.load(job/"arrays.npz",allow_pickle=False) as native:
        for name in native.files:
            spec=num["native_arrays"][name]
            assert list(native[name].shape)==spec["shape"] and str(native[name].dtype)==spec["dtype"]
    result=request("export").content
    with zipfile.ZipFile(io.BytesIO(result)) as archive:
        table=json.loads(archive.read("manifest.json"))["files"]
        for name,row in table.items():
            if row["sha256"]!=digest(archive.read(name)) or archive.read(name)!=(job/name).read_bytes():
                raise ValueError("Original-result archive differs from the observed Studio run.")
        readme=archive.read("README.txt").decode()
        if "E,H[section,mode,component,y,z]" not in readme or "2D arrays: field and epsilon" in readme:raise ValueError("Incorrect original-result array description.")
        if "wavelength_status" not in archive.read("passport.html").decode():raise ValueError("HTML omits per-input status.")
    bundle=request("reproduce").content;export=root/"bundle";export.mkdir()
    with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
        manifest=json.loads(archive.read("bundle-manifest.json"))
        assert manifest["snapshot_origin"]=="run_time" and manifest["implementation_snapshot"]["sha256"]==source
        assert all(digest(archive.read(k))==row["sha256"] for k,row in manifest["files"].items())
        assert archive.read("reference/arrays.npz")==(job/"arrays.npz").read_bytes()
        assert archive.read("project.json")==(job/"project.json").read_bytes()
        assert json.loads(archive.read("reference/config.json"))==cfg
        with zipfile.ZipFile(job/"implementation.zip") as captured:
            recorded=json.loads(captured.read("implementation-manifest.json"))["files"]
            if not all(archive.read(name)==captured.read(name) for name in recorded):raise ValueError("Exported numerical source changed.")
        archive.extractall(export)
    cfg_sub=dict(os.environ,ISOPHOTONIX_VECTOR_EME_PYTHON=str(args.native.absolute()),MPB_PYTHON=str(args.native.absolute()),
                 PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
                 MPLCONFIGDIR=str(root/"mpl"),IPYTHONDIR=str(root/"ipython"),JUPYTER_RUNTIME_DIR=str(root/"jupyter"))
    cfg_sub.pop("PYTHONPATH",None)
    with (root/"python.log").open("w") as log:
        subprocess.run([sys.executable,"study.py","--solver-python",str(args.native.absolute()),"--output",str(root/"python-results")],
                       cwd=export,env=cfg_sub,check=True,stdout=log,stderr=subprocess.STDOUT,timeout=600)
    notebook=json.loads((export/"study.ipynb").read_bytes());plot=next(c for c in notebook["cells"] if c["id"]=="plot-saved-data")
    start="SECTION, INPUT, FRACTION = 0, 0, 0.5";entered=f"SECTION, INPUT, FRACTION = {args.section}, {args.channel}, {args.fraction}"
    source_cell="".join(plot["source"])
    if start not in source_cell:raise ValueError("The packaged original-job notebook lacks editable physical-view controls.")
    plot["source"]=(source_cell.replace(start,entered)+"\nimport numpy as np\nnp.savez('audited-view.npz', intensity=VIEW['electric_intensity'], x_um=VIEW['x_um'], y_um=VIEW['y_um'], z_um=VIEW['z_um'], E=VIEW['E_native'], H=VIEW['H_native'], r=[v['r'] for v in VIEW['spectra']], t=[v['t'] for v in VIEW['spectra']])\n").splitlines(keepends=True)
    (export/"audited.ipynb").write_text(json.dumps(notebook))
    runner=("from pathlib import Path\nimport nbformat\nfrom nbclient import NotebookClient\n"
            "n=nbformat.read('audited.ipynb',as_version=4);nbformat.validate(n)\n"
            "NotebookClient(n,timeout=600,kernel_name='python3',resources={'metadata':{'path':str(Path.cwd())}}).execute()\n"
            "nbformat.write(n,'audited-executed.ipynb')\n")
    cfg_sub["PATH"]=str(args.notebook.absolute().parent)+os.pathsep+cfg_sub["PATH"]
    with (root/"notebook.log").open("w") as log:
        subprocess.run([str(args.notebook.absolute()),"-c",runner],cwd=export,env=cfg_sub,check=True,stdout=log,stderr=subprocess.STDOUT,timeout=750)
    info=json.loads((export/"audited-executed.ipynb").read_bytes());plot=next(c for c in info["cells"] if c["id"]=="plot-saved-data")
    images=[o for o in plot["outputs"] if "image/png" in o.get("data",{})]
    if not images:raise ValueError("The selected optical field did not render in Jupyter.")
    checks={}
    for name,path in (("python",root/"python-results"),("notebook",next((export/"output").iterdir()))):
        replay=json.loads((path/"reproduction-check.json").read_bytes())
        exact=archive_equal(job/"arrays.npz",path/"arrays.npz")
        if not (replay["passed"] and replay["recorded_implementation_preserved"] and replay["all_arrays_exact"] and exact):
            raise ValueError("Original signed complex arrays or source failed to reproduce.")
        solved=json.loads((path/"metadata.json").read_bytes())
        if recovered_ports(solved)!=identities:
            raise ValueError("The replay changed the physical port identities, numerical gauge or rejected open poles.")
        checks[name]=dict(all_arrays_bitwise=exact,source_bound=True,actual_device=solved["actual_device"],
                          identical_open_port_identities=len(identities))
    with np.load(export/"audited-view.npz",allow_pickle=False) as v:
        for key in ("x_um","y_um","z_um"):np.testing.assert_array_equal(v[key],gui[key])
        np.testing.assert_array_equal(v["intensity"],gui["electric_intensity"])
        np.testing.assert_array_equal(v["r"],[ascomplex(selected["same_mode_r"])])
        np.testing.assert_array_equal(v["t"],[ascomplex(selected["same_mode_t"])])
    # Alter only the isolated copy, and restore its exact bytes even if the check fails.
    saved=(snapshot/"metadata.json").read_bytes()
    altered=json.loads(saved);altered["reference_planes_x_um"][0]+=1.
    try:
        (snapshot/"metadata.json").write_text(json.dumps(altered))
        mismatches={endpoint:client.get(f"/api/jobs/{job.name}/{endpoint}").status_code for endpoint in ("passport","export","reproduce")}
        if any(code!=409 for code in mismatches.values()):raise ValueError("Altered phase reference was accepted.")
    finally:(snapshot/"metadata.json").write_bytes(saved)
    distribution_records=list(args.install.resolve().glob("isophotonix-*.dist-info/RECORD"))
    if len(distribution_records)!=1:raise ValueError("Isolated package distribution identity is ambiguous.")
    installed_files={name:digest((app_root/"backend"/name).read_bytes()) for name in
                     ("app.py","passport.py","reproduce.py","reproduction_runtime.py")}
    return dict(installed_version=version("isophotonix"),installed_RECORD_sha256=digest(distribution_records[0].read_bytes()),
        installed_resource_sha256=installed_files,job=job.name,implementation_sha256=source,original_arrays_sha256=p["array_sha256"],
        project_sha256=digest((job/"project.json").read_bytes()),original_source_files=len(recorded),native_arrays=num["native_arrays"],
        passport_inputs=items,open_port_identities=identities,reference_planes_x_um=num["reference_planes_x_um"],stored_phase=num["phase_convention"],passport_limitations=p["limitations"],
        view=dict(section=args.section,channel=args.channel,fraction=args.fraction,x_um=gui["x_um"],field_shape=np.shape(gui["electric_intensity"]),
                  matches_GUI_intensity_coordinates_and_signed_coefficients=True,rendered_notebook_images=len(images)),
        **({"transverse_mirror_sector":num["transverse_mirror_sector"],
            "mirror_controls":num["mirror_operator_controls"],"maximum_stored_EH_parity_residual":num["maximum_stored_EH_parity_residual"]}
            if cfg.get("mirror_sector") else {}),replay=checks,altered_plane_status=mismatches,archive_manifest_hashes_checked=len(manifest["files"]),result_archive_sha256=digest(result),code_archive_sha256=digest(bundle))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for q in ("job","install","work","native","notebook","receipt"):p.add_argument(q,type=Path)
    p.add_argument("--section",type=int,default=1);p.add_argument("--channel",type=int,default=2);p.add_argument("--fraction",type=float,default=.75)
    a=p.parse_args();a.receipt.write_text(json.dumps(run(a),indent=2,allow_nan=False)+"\n")
