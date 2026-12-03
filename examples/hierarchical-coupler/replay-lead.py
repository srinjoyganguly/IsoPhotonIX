"""Re-acquire native Meep fields for one measured circuit lead and verify the physical result."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

BASE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(mesh, launch, output):
    hashes = json.loads((BASE / "source-sha256.json").read_bytes())
    for name, expected in hashes.items():
        if digest(BASE / name) != expected:
            raise ValueError(f"Input changed: {name}")
    report = json.loads((BASE / "reference.json").read_bytes())
    stage = next((row for row in report["stages"] if (row["mesh"],row["launch"]) == (mesh,launch)), None)
    if stage is None:
        raise ValueError("Choose one of the measured meshes and registered launch directions.")
    if digest(BASE / "model.json") != stage["model_sha256"]:
        raise ValueError("The recorded structure differs from the measured circuit.")
    output = Path(output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    target = output / f"r{mesh}-{launch}"
    if target.with_suffix(".json").exists() or target.with_suffix(".npz").exists():
        raise FileExistsError("Choose a fresh output directory to preserve the earlier acquisition.")
    native = os.environ.get("MEEP_PYTHON", sys.executable)
    # A notebook kernel may select an interactive renderer missing from the independent Meep environment.
    native_environment = {**os.environ, "MPLBACKEND":"Agg"}
    subprocess.run([native,"-m","scripts.measure_circuit_lead_phase",str(BASE/"model.json"),str(output),str(mesh),launch],
                   cwd=BASE, env=native_environment, check=True)
    # The reduction requires NumPy from the same local Meep interpreter.
    subprocess.run([native, str(BASE/"compare.py"), str(target), str(mesh), launch], cwd=BASE, env=native_environment, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh",type=int,choices=(16,20,28),default=16)
    parser.add_argument("--launch",choices=("left_upper","right_upper"),default="left_upper")
    parser.add_argument("--output",type=Path,default=BASE/"measured")
    args = parser.parse_args()
    run(args.mesh,args.launch,args.output)
