"""Evolve a fresh, memory-qualified finite-grating variant with matched native GPU fields."""
import json
from pathlib import Path
import subprocess
import sys
import time
from tempfile import TemporaryDirectory

from scripts.measure_finite_metric import sha
from scripts.metric_native_checkpoint import durable_json
from scripts import metric_physical_study as studies
from scripts.profile_finite_metric import main as memory_profile


def acquire(parent, study):
    mesh=20 if study==studies.TAPER or study in studies.ETCH else 40
    folder = parent / study
    native, memory = folder / "native", folder / "memory"
    for location in (native,memory):
        location.mkdir(parents=True,exist_ok=True)
    ladder=[(("compact",40),("compact",20)), (("compact",20),("tidy3d",40))]
    if mesh==20:
        ladder.append((("tidy3d",40),("tidy3d",20)))
    started = time.perf_counter()
    for first,follow in ladder:
        if not memory_profile(memory,first,follow,study):
            raise RuntimeError("The measured CUDA card did not admit this physical shape")
    admitted = time.perf_counter()
    fresh_roles = []
    worker = Path(__file__).with_name("measure_finite_metric.py")
    for role in ("reference","device"):
        receipt = native/f"tidy3d-mirror-y-{mesh}nm-{role}-run-gpu.json"
        if receipt.exists():
            row = json.loads(receipt.read_bytes())
            if (row.get("physical_study")!=study or row["protocol_sha256"]!=sha(studies.module(study).PROTOCOL)
                    or row["worker_sha256"]!=sha(worker) or row["raw_sha256"]!=sha(receipt.with_suffix(".npz"))):
                raise ValueError("Existing native terminal control differs from this registered source")
            continue
        began = time.perf_counter()
        subprocess.run([sys.executable,"-m","scripts.measure_finite_metric","--geometry","tidy3d","--mesh-nm",str(mesh),
            "--role",role,"--stage","run","--device","gpu","--output",str(native),*studies.arguments(study),
            "--admission",str(memory/f"tidy3d-{mesh}nm-{role}-admission.json")],check=True)
        elapsed = time.perf_counter() - began
        if study == studies.TAPER or study in studies.ETCH:
            row = json.loads(receipt.read_bytes())
            resumed = row["performance"]["resumed_after_step"]
            durable_json(folder / (role + "-wall.json"), {
                "receipt_sha256": sha(receipt), "wall_seconds": elapsed, "resumed_after_step": resumed})
            if not resumed:
                fresh_roles.append(role)
    reduction = time.perf_counter()
    # Each spectrum is recomputed from the actual registered matched native E/H archive.
    destination=folder/"spectrum.json"
    with TemporaryDirectory(dir=folder) as tmp:
        fresh=Path(tmp)/"spectrum.json"
        subprocess.run([sys.executable,"-m","scripts.reduce_finite_metric_device","--geometry","tidy3d","--data",
                        str(native),"--mesh-nm",str(mesh),"--output",str(fresh)],check=True)
        if destination.exists():
            if json.loads(destination.read_bytes())!=json.loads(fresh.read_bytes()):
                raise ValueError("Stored terminal spectrum differs from its measured native fields")
        else:
            fresh.replace(destination)
    if len(fresh_roles) == 2:
        finished = time.perf_counter()
        durable_json(folder / "acquisition-wall.json", {
            "spectrum_sha256": sha(destination), "admission_seconds": admitted - started,
            "reduction_seconds": finished - reduction, "acquisition_wall_seconds": finished - started})
