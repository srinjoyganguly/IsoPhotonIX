"""Reacquire a signed three-dimensional Bloch field and compare to the measured record."""
import argparse
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PROOF = ROOT / "docs" / "verification"


def run(mesh, k, role, output, cpu=None):
    sealed = json.loads((ROOT/"source-sha256.json").read_bytes())
    for name, checksum in sealed.items():
        if sha256((ROOT/name).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"The exported input changed: {name}")
    archive = "circuit-bloch-vertical-native.json.gz" if role.startswith("vertical-") else "circuit-bloch-native-frequencies.json.gz"
    records = json.loads(gzip.decompress((PROOF/archive).read_bytes()))
    reference = next(row for row in records if row["role"] == role and row["mesh"] == mesh
                     and row["periods"] == 1 and row["k_cycles_per_um"] == k and row.get("campaign","original") == "original")
    output = output.resolve()
    if output.exists():
        raise FileExistsError("Use a fresh directory to preserve the earlier measurement.")
    interp = os.environ.get("MEEP_PYTHON") or sys.executable
    env = {**os.environ, "OMP_NUM_THREADS":"1", "MKL_NUM_THREADS":"1", "OPENBLAS_NUM_THREADS":"1",
           "PYTHONDONTWRITEBYTECODE":"1", "MPLBACKEND":"Agg"}
    command = [interp, "-m", "scripts.measure_circuit_bloch", str(output), str(mesh), "1", str(k), role,
               "--model", str(ROOT/"model.json"), "--protocol", str(PROOF/"circuit-bloch-cell-protocol.json")]
    if cpu is not None:
        command += ["--cpu", str(cpu)]
    subprocess.run(command, cwd=ROOT, env=env, check=True)
    actual = json.loads(next(output.glob("*.json")).read_text())
    error = abs(reference["late_frequency_per_um"] - actual["late_frequency_per_um"])
    tolerance = json.loads((PROOF/"circuit-bloch-cell-protocol.json").read_text())["gates"]["late_frequency_window_difference_per_um"]
    if actual["model_sha256"] != reference["model_sha256"] or actual["protocol_sha256"] != reference["protocol_sha256"]:
        raise ValueError("The measured controls and replay used different inputs.")
    result = dict(mesh=mesh,k_cycles_per_um=k,role=role,native_steps=actual["steps"],solver=actual["solver"],
                  actual_cpu=actual["target"],elapsed_seconds=actual["wall_seconds"],frequency=actual["late_frequency_per_um"],
                  reference_frequency=reference["late_frequency_per_um"],error=error,tolerance=tolerance,gates=actual["gates"],
                  raw_bitwise_equal=actual["raw_sha256"]==reference["raw_sha256"],
                  qualified=all(actual["gates"].values()) and error<=tolerance)
    (output/"comparison.json").write_text(json.dumps(result,indent=2)+"\n")
    if not result["qualified"]:
        raise ValueError("The replay failed its registered frequency or field checks.")
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh",type=int,choices=(16,20,28),default=16)
    parser.add_argument("--k",type=float,choices=(1.64,1.675,1.71),default=1.675)
    parser.add_argument("--role",choices=("nominal","shifted","vertical-baseline","vertical-shifted"),default="nominal")
    parser.add_argument("--output",type=Path,default=Path("bloch-measurement"))
    parser.add_argument("--cpu",type=int,default=None,help="Optional logical CPU affinity for replays")
    args=parser.parse_args()
    print(json.dumps(run(args.mesh,args.k,args.role,args.output,args.cpu),indent=2))
