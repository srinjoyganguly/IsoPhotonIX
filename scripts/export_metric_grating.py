"""Write the native rectilinear grating's portable Python and notebook replay source."""
import argparse
import ast
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
WHEEL_NAME = "fdtdx-0.6.3-py3-none-any.whl"
WHEEL_DIGEST = "477082a19fc447d50812c69dbe5c7597daafbc68dc4d1001976b5d8d96feb2ae"
WORKERS = ["measure_finite_metric", "profile_finite_metric", "reduce_finite_metric_device", "summarize_metric_settling"]


def project_sources(root):
    pending = ["scripts." + module for module in WORKERS]
    files = {"backend/__init__.py"}
    while pending:
        module = pending.pop()
        path = Path(*module.split(".")).with_suffix(".py")
        name = path.as_posix()
        if name in files or not (root / path).is_file():
            continue
        files.add(name)
        tree = ast.parse((root / path).read_bytes())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                target = node.module or ""
                if node.level:
                    target = importlib.util.resolve_name("." * node.level + target, module.rpartition(".")[0])
                imports = [target, *(target + "." + item.name for item in node.names)]
            elif isinstance(node, ast.Import):
                imports = [item.name for item in node.names]
            else:
                continue
            pending.extend(item for item in imports if item.startswith(("backend.", "scripts.")))
    return sorted(files)


def notebook():
    def cell(kind, name, source):
        row = dict(cell_type=kind, id=name, metadata={}, source=source.splitlines(keepends=True))
        if kind == "code":
            row.update(execution_count=None, outputs=[])
        return row
    return dict(nbformat=4, nbformat_minor=5, metadata={"kernelspec":{"display_name":"Python 3", "name":"python3", "language":"python"}},
      cells=[cell("markdown", "title", "# Finite-width grating\nRun the local Maxwell reference and device, then inspect their independent guided-mode projection."),
             cell("code", "run", """from pathlib import Path
from run import run
output = Path("notebook-results")
report = run(output)
power = report.get("guide_power", report.get("native_power"))
for wave, value in zip(report["wavelength_um"], power, strict=True):
    print(f"{1000*wave:.0f} nm: {100*value:.5f}%")
"""),
             cell("code", "field", """import numpy as np
import matplotlib.pyplot as plt
selected_mesh = report.get("mesh_nm", 40)
archive, = (output / "native").glob(f"*-{selected_mesh}nm-device-*.npz")
with np.load(archive, allow_pickle=False) as fields:
    i = np.argmin(abs(fields["wavelength_um"] - 1.55))
    y = fields["port_y_edges_um"][:-1]
    z_edges = fields["port_z_edges_um"]
    z = (z_edges[1:] + z_edges[:-1]) / 2
    ey = fields["output"][-1, i, 1, 0].real
lim = np.max(abs(ey))
fig, ax = plt.subplots()
mesh = ax.pcolormesh(y, z, ey.T, shading="nearest", cmap="RdBu_r", vmin=-lim, vmax=lim)
ax.set(xlabel="y (µm)", ylabel="z (µm)", title="Real output-plane Ey at 1550 nm", aspect="equal")
fig.colorbar(mesh, ax=ax, label="Native phasor amplitude")
from IPython.display import Image, display
from io import BytesIO
picture = BytesIO()
fig.savefig(picture, format="png", dpi=125, bbox_inches="tight")
display(Image(data=picture.getvalue()))
plt.close(fig)
""")])


def create(geometry, mesh, wheel=None, *, source=None, acquired=None):
    if (geometry, mesh) not in (("compact", 40), ("tidy3d", 40), ("tidy3d", 20), ("lumerical",40), ("lumerical",20)):
        raise ValueError("Unsupported physical grating and interface mesh.")
    target = "cpu" if geometry == "compact" else "gpu"
    source = ROOT if source is None else Path(source)
    if acquired is None:
        files = {"source/" + path:(source / path).read_bytes() for path in project_sources(source)}
        evidence=["finite-fiber-rectilinear-device-protocol.json","v012-grating-commercial-references.json"]
        if geometry=="lumerical":
            evidence+=["finite-fiber-ansys-metric-protocol.json","finite-fiber-filed-phase.json"]
        for name in evidence:
            local = "docs/verification/" + name
            files["source/" + local] = (ROOT / local).read_bytes()
    else:
        files = {"source/" + name:data for name,data in acquired.items()}
    files["run.py"] = (ROOT / "scripts/rectilinear_grating_replay.py").read_bytes()
    files["LICENSE"] = (ROOT / "LICENSE").read_bytes()
    files["CREDITS.md"] = (ROOT / "CREDITS.md").read_bytes()
    files["licenses/FDTDX-MIT.txt"] = (ROOT / "docs/licenses/FDTDX-MIT.txt").read_bytes()
    if wheel is not None:
        raw = wheel.read_bytes()
        if wheel.name != WHEEL_NAME or hashlib.sha256(raw).hexdigest() != WHEEL_DIGEST:
            raise ValueError("The supplied FDTDX wheel differs from the checked official release.")
        files["dependencies/" + WHEEL_NAME] = raw
    deps = ["fdtdx==0.6.3", "jax" + ("[cuda12]" if target == "gpu" else "") + "==0.10.2", "jaxlib==0.10.2",
            "numpy==2.4.6", "scipy==1.17.1", "tidy3d==2.11.2", "pydantic==2.13.4"]
    files["requirements.txt"] = ("\n".join(deps) + "\n").encode()
    files["README.md"] = ("""# FDTDX rectilinear grating

Extract this entire archive on Linux or WSL2. In a separate Python 3.11 environment install `python -m pip install -r requirements.txt`. Alternatively set the FDTDX_WHEEL environment variable to a locally downloaded official 0.6.3 wheel to use an existing FDTDX environment without replacing its installation. The checked wheel takes precedence in the replay directory. The tested wheel SHA-256 is `""" + WHEEL_DIGEST + """`. GPU designs require an accessible NVIDIA CUDA 12 device. Each machine measures its own resource admission before propagation.

Run `python run.py` or open `grating.ipynb` from the extracted directory. Set `FDTDX_PYTHON` if the notebook and solver use different Python environments. The solver produces separate, SHA-256-identified incident and device fields, Yee coordinates, lockstep snapshots and measured propagation timings. Reusing an output directory continues the captured design. Choose a new `--output` directory to repeat the physical acquisitions. A 20 nm design also acquires the full 40 nm source and device, then compares both complex spectra with the same physical ports.

The compact eight-tooth, 3 µm-taper design is a local self-check. The full twenty-tooth, 50 µm-taper design reproduces the straight Tidy3D example. Its commercial reference is published guided power at five wavelengths. The Ansys comparison concerns a different focusing grating with a physical fiber and independent four-coefficient reference data.
""").encode()
    files["design.json"] = (json.dumps({"geometry":geometry, "local_tooth_nm":mesh, "target":target},indent=2) + "\n").encode()
    files["grating.ipynb"] = (json.dumps(notebook(),indent=2,ensure_ascii=False) + "\n").encode()
    return archive(files)


def archive(files):
    files=dict(files)
    manifest=dict(format="IsoPhotonIX-native-metric-grating-v1", files={k:hashlib.sha256(v).hexdigest() for k,v in sorted(files.items())})
    files["manifest.json"]=(json.dumps(manifest,indent=2) + "\n").encode()
    stream=io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, value in sorted(files.items()):
            entry=zipfile.ZipInfo(name, date_time=(2026,1,1,0,0,0))
            archive.writestr(entry,value,compress_type=zipfile.ZIP_DEFLATED)
    return stream.getvalue()


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry",required=True,choices=("compact","tidy3d","lumerical"))
    parser.add_argument("--mesh-nm",required=True,type=int)
    parser.add_argument("--wheel",type=Path)
    parser.add_argument("--captured-source",type=Path,help="Repackage original local acquisition sources after a worker revision.")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    with args.output.open("xb") as fp:
        fp.write(create(args.geometry,args.mesh_nm,args.wheel,source=args.captured_source))
