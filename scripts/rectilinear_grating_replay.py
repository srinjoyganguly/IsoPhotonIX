"""Run one exported local grating design with its signed fields, convergence tests and matched reference."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(root):
    manifest = json.loads((root / "manifest.json").read_bytes())
    for name, expected in manifest["files"].items():
        path = root / name
        if Path(name).is_absolute() or ".." in Path(name).parts or path.resolve() != root.resolve() / name or digest(path) != expected:
            raise ValueError("An exported source or design file changed: " + name)
    return manifest


def environment(root, output, target):
    env = os.environ.copy()
    env.update(JAX_PLATFORMS="cpu" if target == "cpu" else "cuda,cpu", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_ALLOCATOR="platform")
    python = os.environ.get("FDTDX_PYTHON", sys.executable)
    paths = [str(root / "source")]
    wheel = root / "dependencies" / "fdtdx-0.6.3-py3-none-any.whl"
    if os.environ.get("FDTDX_WHEEL"):
        wheel = Path(os.environ["FDTDX_WHEEL"]).expanduser().resolve(strict=True)
    if wheel.is_file():
        if digest(wheel) != "477082a19fc447d50812c69dbe5c7597daafbc68dc4d1001976b5d8d96feb2ae":
            raise ValueError("The provided local FDTDX wheel differs from the official 0.6.3 release.")
        helper = output / "solver"
        helper.mkdir(exist_ok=True)
        # The original PyPI wheel is pure Python. Its hash and every installed member are checked at each invocation.
        with zipfile.ZipFile(wheel) as zf:
            for member in zf.infolist():
                rel = Path(member.filename)
                if rel.is_absolute() or ".." in rel.parts:
                    raise ValueError("Unexpected wheel member.")
                destination = helper / rel
                if member.is_dir():
                    destination.mkdir(parents=True, exist_ok=True)
                    continue
                content = zf.read(member)
                if destination.is_file():
                    if hashlib.sha256(content).hexdigest() != digest(destination):
                        raise ValueError("The replay's isolated solver files changed.")
                else:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with destination.open("xb") as fp:
                        fp.write(content)
        paths.insert(0, str(helper))
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return python, env


def run(output):
    root = Path(__file__).resolve().parent
    verify(root)
    cfg = json.loads((root / "design.json").read_bytes())
    output = Path(output).resolve()
    output.mkdir(exist_ok=True, parents=True)
    python, env = environment(root, output, cfg["target"])
    def execute(module, *args):
        subprocess.run([python, "-m", "scripts." + module, *map(str, args)], cwd=root / "source", env=env, check=True)
    mesh = cfg["local_tooth_nm"]
    target = cfg["target"]
    geometry = cfg["geometry"]
    stage = "settling" if geometry == "compact" else "run"
    results, profiles = output / "native", output / "memory"
    if target == "gpu":
        base = "ansys-compact" if geometry=="lumerical" else "compact"
        ladder = [(base, 40, base, 20), (base, 20, geometry, 40)]
        if mesh == 20:
            ladder.append((geometry, 40, geometry, 20))
        for g0, n0, g1, n1 in ladder:
            execute("profile_finite_metric", "--data", profiles, "--base", g0, n0, "--candidate", g1, n1)
    import tempfile
    previous=None
    for current in ([40,20] if mesh==20 else [mesh]):
        for role in ("reference", "device"):
            stem = f"{geometry}-mirror-y-{current}nm-{role}-{stage}-{target}"
            report, data = results / (stem + ".json"), results / (stem + ".npz")
            if report.exists():
                record = json.loads(report.read_bytes())
                if record["raw_sha256"] != digest(data) or record["worker_sha256"] != digest(root / "source/scripts/measure_finite_metric.py"):
                    raise ValueError("Existing native checkpoint differs from the selected export.")
                continue
            args = ["--geometry", geometry, "--mesh-nm", current, "--role", role, "--stage", stage, "--device", target, "--output", results]
            if target == "gpu":
                args += ["--admission", profiles / f"{geometry}-{current}nm-{role}-admission.json"]
            execute("measure_finite_metric", *args)
        summary = output / ("spectrum.json" if current==mesh else f"spectrum-{current}nm.json")
        with tempfile.TemporaryDirectory(dir=output) as temp:
            checked = Path(temp) / "spectrum.json"
            if geometry == "compact":
                execute("summarize_metric_settling", "--data", results, "--output", checked)
            else:
                args=["--geometry",geometry,"--data",results,"--mesh-nm",current,"--output",checked]
                if previous is not None:
                    args+=["--previous",previous]
                execute("reduce_finite_metric_device",*args)
            if summary.exists() and json.loads(summary.read_bytes()) != json.loads(checked.read_bytes()):
                raise ValueError("The stored spectrum differs from the independently reduced native fields.")
            if not summary.exists():
                checked.replace(summary)
        previous=summary
    return json.loads(summary.read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("python-results"))
    args = parser.parse_args()
    result = run(args.output)
    for wave, power in zip(result["wavelength_um"], result.get("guide_power", result.get("native_power")), strict=True):
        print(f"{1000*wave:7.1f} nm  {100*power:9.5f} %")
