"""Exclusive dispatcher for the split-taper process tree.

Place scripts/split_taper first on PYTHONPATH with PYTHONSAFEPATH=1.
This leaves the historical registry and its measured digests unchanged.
The native worker binds this file and the split operator separately.
"""
from pathlib import Path

from scripts import metric_sheet, metric_split, metric_taper_refinement, metric_transverse

ETCH = COLLECTIONS = (metric_split.STUDY,)
TERMINALS = ()
TAPER, TRANSVERSE = metric_taper_refinement.STUDY, metric_transverse.STUDY


def module(study):
    if study != metric_split.STUDY:
        raise ValueError("Only the split taper is registered in this process")
    return metric_split


def cli(parser):
    parser.add_argument("--etch-z", dest="physical_study", choices=ETCH, required=True)


def arguments(study):
    return ["--etch-z", module(study).STUDY]


def mesh_x(x, model, nm, study):
    operator = module(study)
    if nm not in (20, 40):
        raise ValueError("Unregistered profile grid")
    return operator.taper_grid(x) if nm == 20 else x


def provenance(study, base_protocol, sha):
    engine = module(study)
    return dict(physical_study=study, study_implementation_sha256=sha(Path(engine.__file__)),
                study_dispatch_sha256=sha(Path(__file__)), base_grating_protocol_sha256=sha(base_protocol),
                protocol_sha256=sha(engine.PROTOCOL))
