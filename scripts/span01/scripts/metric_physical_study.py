"""Exclusive variants for the two-radii runs, loaded via scripts/span01."""
from pathlib import Path

from scripts import span01 as fixed, span01_wide as metric_sheet
from scripts import metric_taper_refinement

TRANSVERSE=fixed.STUDY
TAPER=metric_taper_refinement.STUDY
TERMINALS=()
ETCH=COLLECTIONS=(TRANSVERSE,metric_sheet.STUDY)


def module(study):
    if study not in ETCH:
        raise ValueError("Unregistered span")
    return fixed if study==TRANSVERSE else metric_sheet


def cli(parser):
    parser.add_argument("--etch-z",dest="physical_study",choices=ETCH,required=True)


def arguments(study):
    return ["--etch-z",module(study).STUDY]


def mesh_x(x,model,nm,study):
    rule=module(study)
    if nm not in (20,40):
        raise ValueError("Unexpected physical mesh")
    return rule.taper_grid(x) if nm==20 else x


def provenance(study,base_protocol,sha):
    engine=module(study)
    return dict(physical_study=study,study_implementation_sha256=sha(Path(engine.__file__)),
                study_dispatch_sha256=sha(Path(__file__)),base_grating_protocol_sha256=sha(base_protocol),
                protocol_sha256=sha(engine.PROTOCOL))
