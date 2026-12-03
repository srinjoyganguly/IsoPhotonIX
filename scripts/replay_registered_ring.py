"""Recreate and run registered 3D ring inputs from a full source checkout and the NVIDIA environment."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory

ROOT=Path(__file__).resolve().parents[1]
EVIDENCE=ROOT/"docs/verification"


def sha(file):
    with file.open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()


def put(path,payload):
    if path.exists():
        if path.read_bytes()!=payload:raise ValueError(f"Refusing to replace different file: {path.name}")
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    handle=NamedTemporaryFile(dir=path.parent,prefix=".ring-",delete=False)
    tmp=Path(handle.name)
    try:
        with handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(tmp,path)
        except FileExistsError:
            if path.read_bytes()!=payload:
                raise ValueError(f"Conflicting concurrent ring output: {path.name}")
    finally:
        tmp.unlink(missing_ok=True)


def certificate(mesh,wall):
    if wall=="matched":
        if mesh in (24,28):
            path=EVIDENCE/("ring-matched-wall-r24-material.json" if mesh==24 else "ring-r28-material.json")
            record=json.loads(path.read_bytes())
            obj=record["certificate"]
            if hashlib.sha256((json.dumps(obj,indent=2)+"\n").encode()).hexdigest()!=record["actual_native_certificate_sha256"]:
                raise ValueError("Registered revised wall certificate differs from the measured worker.")
            return obj
        if mesh!=20:raise ValueError("The revised wall covers 20, 24 and 28 cells per micrometre.")
        return json.loads((EVIDENCE/"ring-matched-wall-numerical-attempts.json").read_bytes())["r20_cpu_geometry_certificate"]
    if wall!="registered" or mesh not in (20,24):raise ValueError("The original material covers 20 and 24 cells per micrometre.")
    record=json.loads((EVIDENCE/"ring-registered-material-certificates.json").read_bytes())[str(mesh)]
    obj=record["certificate"]
    raw=(json.dumps(obj,indent=2)+"\n").encode()
    if hashlib.sha256(raw).hexdigest()!=record["actual_native_certificate_sha256"]:
        raise ValueError("Public native certificate encoding differs from its measured hash.")
    return obj


def bind_tree(data,cert):
    if sha(data/"frozen/vertical-manifest.json")!=cert["frozen_sources_sha256"]:
        raise ValueError("Numerical source differs from the measured material certificate.")
    manifest=json.loads((data/"frozen/vertical-manifest.json").read_bytes())
    if any(sha(data/"frozen"/name)!=h for name,h in manifest["files"].items()):
        raise ValueError("A frozen numerical source file was modified.")


def verified_material(data,mesh,wall):
    # Called inside the independently recovered numerical source tree.
    import numpy as np
    from scripts.calibrate_loaded_ring3d import disk_fractions,fingerprint,geometry,lateral_fraction,permittivity
    from scripts.ring_vertical_device import ROLES,cfg
    from scripts.ring_wall_tensor import wall_inverse
    cert=certificate(mesh,wall);bind_tree(data,cert)
    checked={}
    for role in ROLES:
        rows={}
        for shift,row in cert["cases"][role].items():
            g=cfg(role,float(shift))["geometry"]
            inv=wall_inverse(g,"reference" in role,disk_fractions,lateral_fraction,permittivity)
            eps=1/inv[[0,4,8],g["source_x"]]
            sampled=[(port[0]-g["shape"][0]/2)/mesh for port in g["ports"]]
            if (fingerprint(inv)!=row["material_sha256"] or fingerprint(eps)!=row["port_eps_sha256"] or
                not np.allclose(sampled,row["plane_x_um"],atol=1e-12,rtol=0)):
                raise ValueError(f"Rebuilt {role} does not agree with measured physical material or planes.")
            record=dict(material_sha256=fingerprint(inv),source_section_sha256=fingerprint(eps),native_planes_um=sampled)
            if wall=="matched" and role=="plus-half":
                from scripts.native_ring_matched_wall import store_links
                links,info=store_links(data/"wall",g,inv,disk_fractions,lateral_fraction,fingerprint)
                if (info["original_midplane_links_sha256"]!=row["operator"]["original_midplane_links_sha256"] or
                    fingerprint(links)!=row["new_links_sha256"] or info["source_and_port_max_change"]!=0):
                    raise ValueError("Fresh full 3D constitutive links differ from the registered device.")
                record["new_links_sha256"]=fingerprint(links);del links
            rows[shift]=record;del inv
        checked[role]=rows
    if wall=="matched":
        from scripts.native_ring_matched_wall import store_links
        g=geometry("lumerical",16 if mesh==20 else 20,.65,1.8,"reciprocal-wall")
        inv=wall_inverse(g,False,disk_fractions,lateral_fraction,permittivity)
        links,info=store_links(data/"wall",g,inv,disk_fractions,lateral_fraction,fingerprint)
        if fingerprint(links)!=cert["admission_device_operator_sha256"]:
            raise ValueError("Fresh admission device links differ from the measured preflight.")
    put(data/"certificate.json",(json.dumps(cert,indent=2,allow_nan=False)+"\n").encode())
    return dict(mesh=mesh,wall=wall,material_certified=True,port_and_material=checked,
        source_tree_sha256=cert["frozen_sources_sha256"],certificate_sha256=sha(data/"certificate.json"))


def interpreter():
    exe=Path(os.path.abspath(Path(os.environ.get("ISOPHOTONIX_RING_PYTHON",sys.executable)).expanduser()))
    if not exe.is_file():raise ValueError("Registered ring interpreter does not exist.")
    return exe


def validate_duration(mesh,wall,scale):
    if scale not in (1,2) or (scale==2 and (mesh,wall)!=(24,"matched")):
        raise ValueError("The doubled duration experiment is registered for the 24-cell revised circular wall.")


def prepare(data,mesh=20,wall="registered",duration_scale=1):
    validate_duration(mesh,wall,duration_scale)
    data=Path(data).resolve()
    worker=interpreter()
    if worker.parent.resolve()!=Path(sys.executable).parent.resolve() or not os.path.samefile(worker,sys.executable):
        subprocess.run([str(worker),"-m","scripts.replay_registered_ring","prepare",str(data),"--mesh",str(mesh),"--wall",wall,"--duration-scale",str(duration_scale)],
                       cwd=ROOT,check=True)
        return json.loads((data/"verified-material.json").read_bytes())
    from scripts.ring_vertical_device import prepare as vertical
    from scripts.prepare_vertical_ring_r20 import prepare as r20_tree
    from scripts.prepare_matched_ring_wall import prepare as matched_tree
    from scripts.recover_ring_baseline import recover
    data=Path(data).resolve();data.mkdir(parents=True,exist_ok=True)
    selected=certificate(mesh,wall)
    if duration_scale==2:
        from scripts.prepare_ring_duration_holdout import prepare as extended
        with TemporaryDirectory(prefix="physical-parent-",dir=data) as tmp:
            parent=Path(tmp)/"registered-r24"
            prepare(parent,24,"matched")
            proof=extended(parent,data)
        inventory=json.loads((EVIDENCE/"ring-r24-restart-inventory.json").read_bytes())
        if not proof["unchanged_field_solver"] or proof["new_certificate_sha256"]!=inventory["new_certificate_sha256"]:
            raise ValueError("Independent long-pulse preparation does not match the registered physical source.")
        actual=json.loads((data/"certificate.json").read_bytes())
        bind_tree(data,actual)
        report=dict(mesh=mesh,wall=wall,duration_scale=2,material_certified=True,source_tree_sha256=actual["frozen_sources_sha256"],
                    certificate_sha256=sha(data/"certificate.json"),port_and_material=actual["cases"])
        put(data/"verified-material.json",(json.dumps(report,indent=2)+"\n").encode())
        return report
    if mesh==28:
        from scripts.prepare_finer_ring_r28 import prepare as finer
        with TemporaryDirectory(prefix="physical-parent-",dir=data) as tmp:
            parent=Path(tmp)/"r24"
            prepare(parent,24,"matched")
            rebuilt=finer(parent,data)
        if rebuilt!=selected:
            raise ValueError("Rebuilt r28 field tensors / physical clocks differ from the public registration.")
        bind_tree(data,selected)
        report=dict(mesh=mesh,wall=wall,material_certified=True,source_tree_sha256=selected["frozen_sources_sha256"],
                    certificate_sha256=sha(data/"certificate.json"),port_and_material=selected["cases"])
        put(data/"verified-material.json",(json.dumps(report,indent=2)+"\n").encode())
        return report
    if mesh not in (20,24):raise ValueError("The recorded meshes are 20, 24 and 28 cells per micrometre.")
    with TemporaryDirectory(prefix="source-",dir=data) as tmp:
        stage=Path(tmp);archive=stage/"baseline.zip";archive.write_bytes(recover())
        at24=data if mesh==24 and wall=="registered" else stage/"r24"
        vertical(archive,at24/"frozen")
        c24=certificate(24,"registered")
        bind_tree(at24,c24)
        put(at24/"certificate.json",(json.dumps(c24,indent=2)+"\n").encode())
        parent=at24
        if mesh==20:
            at20=data if wall=="registered" else stage/"r20"
            r20_tree(at24,at20)
            c20=certificate(20,"registered")
            bind_tree(at20,c20)
            put(at20/"certificate.json",(json.dumps(c20,indent=2)+"\n").encode())
            parent=at20
        if wall=="matched":
            matched_tree(parent,data,mesh)
    bind_tree(data,selected)
    env=dict(os.environ,PYTHONPATH=str(data/"frozen"),PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
    subprocess.run([str(interpreter()),str(Path(__file__).resolve()),"_verify",str(data),"--mesh",str(mesh),"--wall",wall],
                   cwd=data/"frozen",env=env,check=True)
    return json.loads((data/"verified-material.json").read_bytes())


def native_results(data):
    import numpy as np
    from scripts.loaded_ring_x_spectra import CHANNELS,WAVES,extract,native,peaks,straight
    data=Path(data).resolve();c=json.loads((data/"certificate.json").read_bytes());mesh=c.get("mesh",24)
    refs=[native(data,mesh,r) for r in ("bottom-reference","top-reference")];device=native(data,mesh,"plus-half",c.get("duration_scale",1))
    row=extract(device,*[straight(ref) for ref in refs])
    record=data/"native-fields-and-ports.npz"
    payload=io.BytesIO()
    np.savez_compressed(payload,wavelength_um=WAVES,channel_order=CHANNELS,common_s=row["s_shared"],
        native_s=row["s_native"],power=row["power"],power_valid=row["power_valid"],
        phase_valid=row["phase_valid"],amplitude_floor=row["floor"],ring_Hz=device["probe"])
    put(record,payload.getvalue())
    result=dict(mesh=mesh,spectra_and_fields_sha256=sha(record),native_peaks=peaks(row),
        channels=CHANNELS,native_planes_x_um=device["receipt"]["native_port_planes_x_um"],
        common_planes_x_um=[-3.85,3.85,-3.85,3.85],hardware_and_timing={
            r["receipt"]["config"]["role"]:r["receipt"]["native"]["performance"] for r in [*refs,device]})
    put(data/"native-result.json",(json.dumps(result,indent=2,allow_nan=False)+"\n").encode())
    return result


def acquire(data,*,target):
    if target!="nvidia":raise ValueError("The registered 3D campaign requires explicit native NVIDIA execution.")
    data=Path(data).resolve()
    worker=interpreter()
    if worker.parent.resolve()!=Path(sys.executable).parent.resolve() or not os.path.samefile(worker,sys.executable):
        subprocess.run([str(worker),"-m","scripts.replay_registered_ring","run",str(data),"--target",target],cwd=ROOT,check=True)
        return json.loads((data/"native-result.json").read_bytes())
    from scripts.run_vertical_ring_campaign import run
    env=json.loads((data/"verified-material.json").read_bytes())
    if env["certificate_sha256"]!=sha(data/"certificate.json"):raise ValueError("Physical preflight differs.")
    from scripts.loaded_ring_x_registration import key,read
    mesh=env["mesh"];roles=("bottom-reference","top-reference","plus-half")
    def tag(role):return key(mesh,role,env.get("duration_scale",1) if role=="plus-half" else 1)
    if all((data/(tag(role)+".json")).is_file() for role in roles):
        ids=set()
        for role in roles:
            receipt,_=read(data,tag(role))
            perf=receipt["native"]["performance"]
            if (receipt["certificate_sha256"]!=env["certificate_sha256"] or perf["platform"]!="gpu" or
                perf["cuda_event_elapsed_seconds"]<=0 or perf["acquisition_id"] in ids):
                raise ValueError("Cached native GPU receipt has different material or provenance.")
            ids.add(perf["acquisition_id"])
    else:
        run(data)
    return native_results(data)


def export(data,mesh,wall,duration_scale=1):
    validate_duration(mesh,wall,duration_scale)
    certificate(mesh,wall);data=Path(data)
    duration_option=", duration_scale=2" if duration_scale==2 else ""
    lines=["import os","import sys","from pathlib import Path","",
        'places = [Path(os.environ.get("ISOPHOTONIX_SOURCE", ".")), Path.cwd()]',
        'if "__file__" in globals():', '    places.append(Path(__file__).resolve().parent)',
        'roots = [p for d in places for p in (d.resolve(), *d.resolve().parents)]',
        'source = next((p for p in roots if (p / "scripts/replay_registered_ring.py").is_file()), None)',
        'if source is None:', '    raise RuntimeError("Set ISOPHOTONIX_SOURCE to a full IsoPhotonIX source checkout.")',
        'sys.path.insert(0, str(source))',"from scripts.replay_registered_ring import acquire, prepare","",
        'output = Path(os.environ.get("ISOPHOTONIX_RING_OUTPUT", "ring-export-run"))',f'prepare(output, mesh={mesh}, wall="{wall}"{duration_option})',
        'result = acquire(output, target="nvidia")','print(result["native_peaks"])']
    put(data/"ring.py",("\n".join(lines)+"\n").encode())
    note={"cell_type":"markdown","metadata":{},"source":["# Finite-height four-port ring\n",
        "Run this notebook from a full IsoPhotonIX checkout with its NVIDIA FDTDX/JAX kernel. The following cell prepares the exact material and runs two fresh straight references and a full 3D ring on the explicitly selected NVIDIA GPU. Reopening the same directory verifies and reuses completed acquisitions."]}
    def code(rows):return dict(cell_type="code",metadata={},execution_count=None,outputs=[],source=[s+"\n" for s in rows])
    plot=['from io import BytesIO', 'from IPython.display import Image, display',
        'import matplotlib.pyplot as plt','import numpy as np', 'figure, axis = plt.subplots()',
        'with np.load(output / "native-fields-and-ports.npz", allow_pickle=False) as fields:',
        '    wavelength = fields["wavelength_um"] * 1000','    valid = fields["power_valid"][:, 2]',
        '    axis.plot(wavelength, np.where(valid, fields["power"][-1, :, 2], np.nan))',
        'axis.set_xlabel("Vacuum wavelength (nm)")','axis.set_ylabel("Measured drop power")',
        'with BytesIO() as image:', '    figure.savefig(image, format="png", dpi=140, bbox_inches="tight")',
        '    display(Image(data=image.getvalue(), format="png"))', 'plt.close(figure)']
    cells=[note,code(lines),code(plot)]
    for i,cell in enumerate(cells):cell["id"]=f"ring-{i+1}"
    book=dict(cells=cells,metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}},
        nbformat=4,nbformat_minor=5)
    put(data/"ring.ipynb",(json.dumps(book,indent=2)+"\n").encode())


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="action",required=True)
    for name in ("prepare","export","_verify"):
        c=sub.add_parser(name);c.add_argument("data",type=Path);c.add_argument("--mesh",choices=(20,24,28),type=int,default=20)
        c.add_argument("--wall",choices=("registered","matched"),default="registered")
        c.add_argument("--duration-scale",type=int,choices=(1,2),default=1)
    c=sub.add_parser("run");c.add_argument("data",type=Path);c.add_argument("--target",choices=("nvidia",),required=True)
    c=sub.add_parser("read");c.add_argument("data",type=Path)
    a=p.parse_args()
    if a.action=="prepare":print(prepare(a.data,a.mesh,a.wall,a.duration_scale))
    elif a.action=="export":export(a.data,a.mesh,a.wall,a.duration_scale)
    elif a.action=="run":print(acquire(a.data,target=a.target)["native_peaks"])
    elif a.action=="read":print(native_results(a.data)["native_peaks"])
    else:
        result=verified_material(a.data,a.mesh,a.wall)
        put(a.data/"verified-material.json",(json.dumps(result,indent=2)+"\n").encode())


if __name__=="__main__":main()
