"""Portable, source-bound native replay and offline review of the measured two-coupler CUDA reference."""
from collections import Counter
from hashlib import sha256
from io import BytesIO
import gzip
import zlib
import json
import math
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

RESULT="docs/verification/hierarchy-fdtdx-gpu.json"
PREFLIGHT="docs/verification/hierarchy-fdtdx-preflight.json"
CAPSULE="examples/hierarchical-coupler/gpu-acquisition-sources.json.gz"
CUT16="docs/verification/hierarchy-fdtdx-ports-r16.json"
CUT20="docs/verification/hierarchy-fdtdx-ports-r20.json"
FINE="docs/verification/hierarchy-fdtdx-refinement.json"
RELATIVE_PROTOCOL="docs/verification/hierarchy-relative-port-phase-protocol.json"
FLUX_PROTOCOL="docs/verification/hierarchy-port-flux-protocol.json"
FLUX={res:f"docs/verification/hierarchy-port-flux-r{res}.json" for res in (16,20)}
NATIVE_FILES=(
    "scripts/qualify_fdtdx_hierarchy.py","scripts/calibrate_fdtdx_multiport.py","scripts/calibration_checkpoint.py",
    "scripts/phase_polygon_material.py","scripts/gpu_timing.py","backend/__init__.py","backend/calibrated_geometry.py",
    "backend/adapters/fdtdx_ports_adapter.py","backend/adapters/fdtdx_ports3d_adapter.py",
    "backend/adapters/fdtdx3d_adapter.py","backend/adapters/fdtdx_adapter.py",
    "examples/hierarchical-coupler/design.gds","examples/hierarchical-coupler/direct-em.json","docs/verification/hierarchy-fdtdx-protocol.json",
    "requirements-fdtdx-cuda.txt","requirements-fdtdx.txt","environment-fdtdx-cuda12-linux-64.lock",
    "LICENSE","docs/licenses/FDTDX-MIT.txt","docs/licenses/GDSTK-BSL-1.0.txt","docs/licenses/KLAYOUT-GPL-3.0.txt",
)


FINE_NATIVE=("scripts/refine_fdtdx_hierarchy.py","docs/verification/hierarchy-fdtdx-refinement-protocol.json")


def source_files(root, refined=False):
    names={*NATIVE_FILES,"scripts/__init__.py"}
    allowed=names|set(FINE_NATIVE)
    if refined:
        names=allowed
    capsule=root/CAPSULE
    if capsule.is_file():
        if capsule.stat().st_size>320*1024:
            raise ValueError("Frozen acquisition sources exceed their registered size.")
        with gzip.open(capsule, "rb") as stream:
            body=stream.read(320*1024 + 1)
        if len(body)>320*1024:
            raise ValueError("Expanded frozen acquisition sources exceed their registered size.")
        contents=json.loads(body)
        entries=contents["members"]
        if contents["schema"]!=1 or set(entries)!=allowed:
            raise ValueError("Frozen native acquisition inputs differ from the declared allowlist.")
        files={}
        for name in sorted(names):
            entry=entries[name]
            if not isinstance(entry["bytes"],int) or not 0<=entry["bytes"]<=64*1024:
                raise ValueError("An acquisition member has an invalid size.")
            if name=="examples/hierarchical-coupler/design.gds":
                path=root/name
                if path.stat().st_size!=entry["bytes"]:
                    raise ValueError("The native GDS size differs from its acquisition.")
                data=path.read_bytes()
            else:
                data=entry["text"].encode("utf-8")
            if len(data)!=entry["bytes"] or sha256(data).hexdigest()!=entry["sha256"]:
                raise ValueError("An immutable acquisition source member changed.")
            files[name]=data
        if sum(map(len,files.values()))>256*1024:
            raise ValueError("Complete acquisition source exceeds its registered size.")
        return files
    # The standalone download unpacks these exact members at their native paths.
    return {path:(root/path).read_bytes() for path in names}


CUTS = {
    RESULT: (63553, 'b28b5c95b60cd275c391bbcace2642fa7d224bbf9b1d3c345d4f57bfe3ad2d93'),
    FINE: (107481, '3dc0ae69abe48481fabfc7bc088546ad4d22a85d51f010b81d456c4f6910dfbb'),
    CUT16: (76158, "e55778f713f1575c441b988f198038952c38b720d22f131e80e4b6ab44eef0b0"),
    CUT20: (93570, "226502ecb06d0bc1ecbfebe1d6903e397b803bdca941836f3db34f2b01081f1b"),
}


def cut_bytes(root, name):
    """Read the same original field table in a distribution or a plain export."""
    size, digest = CUTS[name]
    path = root/name
    packed = root/(name+".gz")
    if packed.is_file():
        if packed.stat().st_size > size+1024:
            raise ValueError("Unexpected packed field table size.")
        try:
            with gzip.open(packed, "rb") as stream:
                data = stream.read(size+1)
        except (OSError, EOFError, zlib.error) as exc:
            raise ValueError("Invalid compressed field table.") from exc
        if path.exists() and (path.stat().st_size != size or path.read_bytes() != data):
            raise ValueError("Conflicting plain and compressed field tables.")
    else:
        with path.open("rb") as stream:
            data = stream.read(size+1)
    if len(data) != size or sha256(data).hexdigest() != digest:
        raise ValueError("Changed transverse field measurements.")
    return data


def read_field_cuts(root, file, stages, mask, ports, wavelengths, resolution):
    cuts=json.loads(cut_bytes(root, file))
    archive={s["name"]:s["archive_sha256"] for s in stages}
    if (cuts["mask_sha256"]!=mask or cuts["resolution"]!=resolution or cuts["ports"]!=ports or cuts["wavelength_um"]!=wavelengths
            or cuts["component"]!="Ey" or cuts["reference_sha256"]!={p:archive[p+"-reference"] for p in ports}):
        raise ValueError("The plotted GPU field data do not identify the measured source, mask or wavelengths.")
    if {(r["incoming"],r["outgoing"]) for r in cuts["rows"]}!={(a,b) for a in ports for b in ports} or len(cuts["rows"])!=16:
        raise ValueError("The physical field cut is missing a launched or receiving port.")
    if len(cuts["common_reference_peak"])!=3 or not all(math.isfinite(q) and q>0 for q in cuts["common_reference_peak"]):
        raise ValueError("The shared straight-reference field normalization is missing.")
    for row in cuts["rows"]:
        if (row["archive_sha256"]!=archive[row["incoming"]+"-device"] or len(row["y_um"])!=2*resolution
                or len(row["Ey_relative"])!=3 or not math.isclose(row["z_um"],.5/resolution)
                or any(len(f)!=len(row["y_um"]) for f in row["Ey_relative"])
                or any(len(pair)!=2 or not all(math.isfinite(v) for v in pair) for f in row["Ey_relative"] for pair in f)):
            raise ValueError("A signed native field cut has a mismatched scale, grid or source.")
    return cuts


def read_flux(root, resolution, data, ports, waves, mask):
    flux=json.loads((root/FLUX[resolution]).read_bytes())
    source={s["name"]:s["archive_sha256"] for s in data["stages"]}
    if (flux["mask_sha256"]!=mask or flux["resolution"]!=resolution or flux["port_order"]!=ports
            or flux["protocol_sha256"]!=sha256((root/FLUX_PROTOCOL).read_bytes()).hexdigest()
            or {(r["input"],r["wavelength_um"]) for r in flux["rows"]}!={(p,w) for p in ports for w in waves} or len(flux["rows"])!=12):
        raise ValueError("The independently integrated physical port power lacks its original mesh, source or aperture.")
    rows={(s["incoming"],s["outgoing"],s["wavelength_um"]):s for s in data["samples"]}
    for r in flux["rows"]:
        for kind in ("reference","device"):
            if r["native_field_sha256"][kind]!=source[r["input"]+"-"+kind]:
                raise ValueError("The finite-aperture flux originates from a different native field archive.")
        guided=[rows[r["input"],p,r["wavelength_um"]]["power_fdtdx"] for p in ports]
        if any(not math.isclose(v,w,abs_tol=1e-10) for v,w in zip(guided,r["fundamental_power"],strict=True)):
            raise ValueError("The four-port power balance differs from the signed matrix.")
        if (not math.isclose(sum(r["aperture_power_over_modal_incident"]),r["sum_net_aperture_over_modal"],abs_tol=1e-10)
                or not math.isclose(sum(guided),r["sum_guided"],abs_tol=1e-10)
                or r["passed_entrance"]!=(abs(r["straight_net_over_incident"]-1)<=.02)
                or r["passed_through"]!=(abs(r["straight_far_over_near"]-1)<=.02)):
            raise ValueError("Net port-power normalization or control status changed.")
    return flux


def _verified_coarse(root):
    result=json.loads(cut_bytes(root,RESULT))
    if result["mask"]["mask_sha256"]!=sha256((root/"examples/hierarchical-coupler/design.gds").read_bytes()).hexdigest():
        raise ValueError("The independently simulated mask bytes have changed.")
    if result["protocol_sha256"]!=sha256((root/"docs/verification/hierarchy-fdtdx-protocol.json").read_bytes()).hexdigest():
        raise ValueError("The shipped preregistration differs from the original acquisition.")
    fixture=json.loads((root/"examples/hierarchical-coupler/direct-em.json").read_bytes())["reference"]
    ports=fixture["ports"]
    waves=fixture["wavelength_um"]
    samples=result["samples"]
    expected={(wave,output,input_) for wave in waves for output in ports for input_ in ports}
    actual={(r["wavelength_um"],r["outgoing"],r["incoming"]) for r in samples}
    if len(samples)!=48 or actual!=expected or [r["name"] for r in result["ports"]]!=ports:
        raise ValueError("The three-wavelength signed four-port measurement is incomplete.")
    stages=result["stages"]
    expected_stages={f"{port}-{kind}" for port in ports for kind in ("reference","device")}
    if len(stages)!=8 or {r["name"] for r in stages}!=expected_stages:
        raise ValueError("A native reference or device measurement is missing.")
    if not all(r["settled"] and r["performance"]["platform"]=="gpu" and r["performance"]["steps"]>0 for r in stages):
        raise ValueError("The recorded native stages did not settle on the GPU.")
    for row in samples:
        i=waves.index(row["wavelength_um"])
        out,inc=ports.index(row["outgoing"]),ports.index(row["incoming"])
        if (row["channel"]!=f"S{out+1}{inc+1}" or row["meep_serial"]!=fixture["serial_projection"]["s"][i][out][inc]
                or row["meep_inline"]!=fixture["s"][i][out][inc]):
            raise ValueError("The stored Meep reference or the signed port index changed.")
        measured,direct=complex(*row["fdtdx"]),complex(*row["meep_serial"])
        px,py=abs(measured)**2,abs(direct)**2
        for value,recorded in ((px,row["power_fdtdx"]),(py,row["power_meep"]),(px-py,row["signed_power_difference"]),
                               (abs(measured-direct),row["complex_difference"])):
            if not math.isclose(value,recorded,abs_tol=1e-12,rel_tol=1e-9):
                raise ValueError("Recorded signed amplitudes disagree with the measured powers or complex difference.")
        strong=min(px,py)>result["thresholds"]["weak_power_threshold"]
        phase=row["reported_phase_difference_rad"]
        if row["strong"]!=strong or ((not strong or row["meep_mesh_status"]!="pass") and phase is not None):
            raise ValueError("An unqualified modal phase was reported.")
        if phase is not None:
            cross=measured*direct.conjugate()
            if row["phase_withheld_reason"] is not None or abs(math.remainder(phase-math.atan2(cross.imag,cross.real),2*math.pi))>1e-10:
                raise ValueError("Signed modal phase differs from its native fields.")
        elif not row["phase_withheld_reason"]:
            raise ValueError("Missing phase must carry its measured limitation.")
    if dict(Counter(row["status"] for row in samples))!=result["counts"]:
        raise ValueError("The published qualification counts differ from the individual rows.")
    sources=source_files(root)
    if set(sources)!=set(result["transported_source_sha256"]):
        raise ValueError("The acquisition source manifest is incomplete.")
    for path,digest in result["transported_source_sha256"].items():
        if sha256(sources[path]).hexdigest()!=digest:
            raise ValueError("The measured native source does not match this replay.")
    result["field_cuts"]=read_field_cuts(root,CUT16,stages,result["mask"]["mask_sha256"],ports,waves,16)
    result["net_flux"]=read_flux(root,16,result,ports,waves,result["mask"]["mask_sha256"])
    return result


def verified_result(root, resolution=16):
    original=_verified_coarse(root)
    if resolution==16:
        original["available_meshes"]=[16,20] if ((root/FINE).is_file() or (root/(FINE+".gz")).is_file()) and ((root/CUT20).is_file() or (root/(CUT20+".gz")).is_file()) else [16]
        return original
    if resolution!=20:
        raise ValueError("Supported measured GPU grids are 16 and 20 cells per micrometre.")
    fine=json.loads(cut_bytes(root,FINE))
    sources=source_files(root,refined=True)
    if (fine["coarse_sha256"]!=sha256(cut_bytes(root,RESULT)).hexdigest() or fine["mask_sha256"]!=original["mask"]["mask_sha256"]
            or {p:sha256(b).hexdigest() for p,b in sources.items()}!=fine["transported_source_sha256"]
            or fine["source"]["transported_source_sha256"]!=fine["transported_source_sha256"]):
        raise ValueError("The refined GPU evidence refers to a different source or coarser measurement.")
    if not isinstance(fine["native_gates"],bool) or not all(isinstance(v,bool) for v in fine["native_checks"].values()):
        raise ValueError("The finer native controls must retain explicit measured outcomes.")
    ports=[p["name"] for p in original["ports"]]; waves=original["wavelength_um"]
    old={(r["wavelength_um"],r["outgoing"],r["incoming"]):r for r in original["samples"]}
    rows=fine["samples"]
    if (len(rows)!=48 or {(r["wavelength_um"],r["outgoing"],r["incoming"]) for r in rows}!=set(old)
            or len(fine["stages"])!=8 or any(s["performance"]["grid_shape"]!=[470,140,80] for s in fine["stages"])):
        raise ValueError("The finer physical ports or native stages are incomplete.")
    for r in rows:
        orig=old[r["wavelength_um"],r["outgoing"],r["incoming"]]
        if orig["fdtdx"]!=r["fdtdx_r16"] or orig["meep_serial"]!=r["meep_serial_r16"] or orig["channel"]!=r["channel"]:
            raise ValueError("The finer comparison altered an original signed coefficient.")
        for key,a,b in (("gpu_mesh","fdtdx","fdtdx_r16"),("meep_mesh","meep_serial","meep_serial_r16"),("cross_engine","fdtdx","meep_serial")):
            comparison=r[key]
            x,y=complex(*r[a]),complex(*r[b])
            if (not math.isclose(abs(x-y),comparison["complex_difference"],abs_tol=1e-10)
                    or not math.isclose(abs(x)**2,comparison["power_a"],abs_tol=1e-10)
                    or not math.isclose(abs(y)**2,comparison["power_b"],abs_tol=1e-10)):
                raise ValueError("A reported finer power or complex comparison differs from its original signed fields.")
        cross=r["cross_engine"]
        phase=r["reported_phase_difference_rad"]
        if phase!=cross["phase_difference_rad"] or (phase is not None and not(fine["native_gates"] and cross["strong"] and r["gpu_mesh"]["strong"] and r["meep_mesh"]["strong"] and r["gpu_mesh"]["status"]==r["meep_mesh"]["status"]=="pass")):
            raise ValueError("A mesh-sensitive or weak channel has an unqualified phase.")
        r.update(power_fdtdx=cross["power_a"],power_meep=cross["power_b"],signed_power_difference=cross["signed_power_difference"],
                 status=cross["status"],tests=cross["tests"],strong=cross["strong"])
    if any(dict(Counter(r[key]["status"] for r in rows))!=fine["results"][key] for key in ("gpu_mesh","meep_mesh","cross_engine")):
        raise ValueError("The finer mesh outcome counts disagree with their individual channels.")
    rel=fine["relative_outputs"]
    if rel["protocol_sha256"]!=sha256((root/RELATIVE_PROTOCOL).read_bytes()).hexdigest() or len(rel["rows"])!=12:
        raise ValueError("The separately registered phase between physical outputs is incomplete.")
    if {(r["wavelength_um"],r["incoming"]) for r in rel["rows"]}!={(w,p) for w in waves for p in ports}:
        raise ValueError("A physical launch or band is missing from the differential output phase.")
    index={(r["wavelength_um"],r["incoming"],r["outgoing"]):r for r in rows}
    for row in rel["rows"]:
        a=index[row["wavelength_um"],row["incoming"],row["bar"]]; b=index[row["wavelength_um"],row["incoming"],row["cross"]]
        for key,value in row["normalized_cross_bar"].items():
            product=complex(*b[key])*complex(*a[key]).conjugate()
            if value is not None and (abs(product)==0 or abs(product/abs(product)-complex(*value))>1e-10):
                raise ValueError("The reported relative phase differs from its retained signed output amplitudes.")
    fine.update(available_meshes=[16,20],gpu_mesh_count=2,counts=fine["results"]["cross_engine"],mask=original["mask"],
                wavelength_um=waves,solver={"device_name":fine["device"],"versions":fine["version"]},
                synchronized_gpu_seconds=fine["resources"]["synchronized_gpu_seconds"],gpu_compile_seconds=fine["resources"]["compile_seconds"],
                field_cuts=read_field_cuts(root,CUT20,fine["stages"],fine["mask_sha256"],ports,waves,20))
    fine["net_flux"]=read_flux(root,20,fine,ports,waves,fine["mask_sha256"])
    return fine


REPLAY="""import argparse
from hashlib import sha256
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
parser.add_argument('--field-csv',type=Path,help='Save all native transverse Ey cuts as a CSV file')
parser.add_argument('--output',type=Path,help='Per-resolution directory for local native arrays and checkpoints')
args=parser.parse_args()
resolution=ARCHIVE_RESOLUTION
old=verified_result(root,resolution)
if args.field_csv:
    import csv
    with args.field_csv.open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['input','output','wavelength_um','x_um','y_um','z_um','Ey_real_over_reference','Ey_imag_over_reference'])
        cuts=old['field_cuts']
        for r in cuts['rows']:
            for wavelength,values in zip(cuts['wavelength_um'],r['Ey_relative']):
                writer.writerows([r['incoming'],r['outgoing'],wavelength,r['x_um'],y,r['z_um'],*value] for y,value in zip(r['y_um'],values))
if args.target=='review':
    print(json.dumps({'mask_sha256':old['mask']['mask_sha256'],'counts':old['counts'],'samples':old['samples']},indent=2))
else:
    def check_versions(interpreter, expected):
        cmd="import json,sys;from importlib.metadata import version;print(json.dumps({n:version(n) for n in sys.argv[1:]}))"
        found=json.loads(subprocess.check_output([interpreter,'-I','-c',cmd,*expected],text=True))
        mismatches={k:(found[k],v) for k,v in expected.items() if found[k]!=v}
        if mismatches:
            raise ValueError(f'The saved acquisition requires its recorded package versions (installed, required): {mismatches}')
    check_versions(args.solver_python,old['solver']['versions'])
    check_versions(args.geometry_python,{'gdstk':'1.0.0','klayout':'0.30.2'})
    where=(args.output or Path(f'new-hierarchy-r{resolution}')).resolve()
    other=20 if resolution==16 else 16
    if (where/f'gpu-r{other}/run.json').is_file():
        raise ValueError('Use a separate output folder for each resolution so the original CPU and source evidence remains bound.')
    env=os.environ.copy()
    native=root
    worker='scripts/qualify_fdtdx_hierarchy.py'
    fine='scripts/refine_fdtdx_hierarchy.py'
    if resolution==20:
        native=where/'transported-source'
        expected=old['transported_source_sha256']
        for name,h in expected.items():
            data=(root/name).read_bytes()
            if sha256(data).hexdigest()!=h:
                raise ValueError('Refined acquisition source changed.')
            target=native/name
            target.parent.mkdir(exist_ok=True,parents=True)
            if target.exists() and target.read_bytes()!=data:
                raise ValueError('Refined resumption source changed.')
            target.write_bytes(data)
        (native/'native-source-sha256.json').write_text(json.dumps(expected,indent=2)+chr(10))
    env.update(PYTHONPATH=os.pathsep.join([str(native),str(native/'scripts')]),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    prereqs=((args.geometry_python,worker,'mask'),(args.solver_python,worker,'modes'),(args.solver_python,worker,'cpu-through'))
    if resolution==20:
        prereqs=((args.geometry_python,worker,'mask'),(args.solver_python,fine,'cpu'))
    previous=where/f'gpu-r{resolution}/run.json'
    if previous.is_file():
        plan=json.loads(previous.read_bytes())
        binding=plan['model']['physical_provenance']
        digests={'mask.json':'geometry_audit_sha256','cpu-modes.json':'native_basis_sha256','cpu-through.json':'cpu_through_sha256'}
        for name,key in digests.items():
            if sha256((where/name).read_bytes()).hexdigest()!=binding[key]:
                raise ValueError(f'Resumption requires the CPU evidence used for the saved GPU plan: {name}')
        prereqs=()
    gpu_worker=worker if resolution==16 else fine
    for interpreter,script,stage in (*prereqs,(args.solver_python,gpu_worker,'gpu')):
        subprocess.run([interpreter,str(native/script),stage,str(where)],cwd=native,env=env,check=True)
    print(where/f'gpu-r{resolution}/report.json')
"""


def replay_bundle(root,resolution=16):
    verified_result(root,resolution)
    files=source_files(root,refined=resolution==20)
    resources=(RESULT,PREFLIGHT,CUT16,FLUX_PROTOCOL,FLUX[16])
    if resolution==20:
        resources+=(FINE,CUT20,RELATIVE_PROTOCOL,FLUX[20])
    for path in resources:
        files[path]=cut_bytes(root,path) if path in CUTS else (root/path).read_bytes()
    files["review.py"]=Path(__file__).read_bytes()
    files["replay.py"]=REPLAY.replace("ARCHIVE_RESOLUTION",str(resolution)).encode()
    book=dict(nbformat=4,nbformat_minor=5,metadata={"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},
      cells=[dict(id="scope",cell_type="markdown",metadata={},source=["# Two-coupler four-port CUDA study\n","Review the eight measured native stages and their matched Meep comparisons. The final cell can rerun the local GPU study."]),
             dict(id="review",cell_type="code",metadata={},execution_count=None,outputs=[],source=["from pathlib import Path\n","from review import verified_result\n",
                 f"study = verified_result(Path.cwd(), {resolution})\n","[(r['channel'], r['fdtdx'], r['meep_serial'], r['reported_phase_difference_rad'], r['status']) for r in study['samples'] if abs(r['wavelength_um']-1.55)<1e-10]"]),
             dict(id="fields",cell_type="code",metadata={},execution_count=None,outputs=[],source=[
                 "cuts = study['field_cuts']\n","trace = next(r for r in cuts['rows'] if r['incoming']=='left_lower' and r['outgoing']=='right_lower')\n",
                 "for y, (real, imag) in zip(trace['y_um'], trace['Ey_relative'][1]):\n","    print(y, real, imag)"]),
             dict(id="gpu",cell_type="code",metadata={},execution_count=None,outputs=[],source=["import subprocess, sys\n","run_local_cuda = False\n",
                 "if run_local_cuda:\n","    subprocess.run([sys.executable, 'replay.py', '--target', 'gpu'], check=True)"])])
    files["replay.ipynb"]=json.dumps(book,indent=2).encode()
    files["README.txt"]=("Run python replay.py or open replay.ipynb from the extracted folder to inspect the original measurements.\n"
        "To repeat all native CPU gates and eight CUDA stages use python replay.py --target gpu --geometry-python /path/to/gds-python --solver-python /path/to/fdtdx-python. "
        "The geometry interpreter needs gdstk 1.0.0 and KLayout 0.30.2. The recorded CUDA dependency lock and the original source are included. "
        "The native GPU/CPU identity is verified in the acquisition. Measured archives remain under the explicit output folder. Reusing that folder resumes completed stages after rechecking the original CPU controls.\n"
        "Use python replay.py --field-csv ey.csv to save all measured native transverse field cuts. Each complex pair is [real, imaginary]. Phase comparisons for weak or unqualified samples are withheld.\n").encode()
    files["manifest.json"]=json.dumps({name:sha256(value).hexdigest() for name,value in files.items()},indent=2).encode()
    stream=BytesIO()
    with ZipFile(stream,"w",ZIP_DEFLATED) as archive:
        for name,data in files.items():
            archive.writestr(name,data)
    return stream.getvalue()
