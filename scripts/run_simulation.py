"""Reproduce a configuration in an isolated, explicitly selected solver worker."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.study3d import parse_study
from backend.runtime import ROOT, interpreter, worker_env

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("config", type=Path)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--study", help="study ID for a multi-study project")
args = parser.parse_args()
# Bound the local CLI reader as well as the HTTP project import. Legacy standalone
# study files have a larger allowance than the portable project format.
from backend.project import MAX_PROJECT_BYTES, normalize_project, parse_json, snapshot

with args.config.open('rb') as source:
    raw = source.read(64 * 1024 * 1024 + 1)
if len(raw) > 64 * 1024 * 1024:
    parser.error('Study configuration exceeds 64 MiB.')
try:
    settings = parse_json(raw) if len(raw) <= MAX_PROJECT_BYTES else json.loads(raw)
except (ValueError, RecursionError) as exc:
    parser.error(str(exc))

project_source = None
if isinstance(settings, dict) and settings.get('schema') == 'isophotonix-project':
    try:
        if len(raw) > MAX_PROJECT_BYTES:
            raise ValueError('Project JSON exceeds 4 MiB.')
        project = normalize_project(settings)
        settings = project.compile(args.study).model_dump()
        study_id = args.study if args.study is not None else project.studies[0].id
        project_source = snapshot(project, study_id)
    except (ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
elif args.study is not None:
    parser.error('--study requires a versioned IsoPhotonIX project')

if isinstance(settings, dict) and settings.get('study_type') == 'calibrated-component':
    from backend.calibrations import Calibration, run_config
    calibration = Calibration.model_validate(settings)
    raise SystemExit(run_config(calibration.model_dump(), args.output))
config = settings if project_source is not None else parse_study(settings).model_dump()
args.output.mkdir(parents=True, exist_ok=False)
output = args.output.resolve()
if project_source is not None:
    payload, origin = project_source
    (output/'project.json').write_bytes(payload)
    (output/'project-origin.json').write_text(json.dumps(origin, indent=2))

(output/"config.json").write_text(json.dumps(config, indent=2))
run = subprocess.run([interpreter(config["solver"], config["device"]), "-m", "backend.worker", str(output/"config.json"), str(output)],
                     cwd=ROOT, env=worker_env(config["solver"], config["device"]))
raise SystemExit(run.returncode)
