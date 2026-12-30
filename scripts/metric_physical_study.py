"""Registered variants of the straight grating with distinct physical inputs and memory evidence."""
from pathlib import Path

from scripts import metric_taper_refinement, metric_terminal_control, metric_etch_refinement, metric_collection, metric_transverse, metric_axial30
from scripts import metric_sheet, metric_lead, metric_axial35

TERMINALS = metric_terminal_control.STUDIES
TAPER = metric_taper_refinement.STUDY
COLLECTION = metric_collection.STUDY
TRANSVERSE = metric_transverse.STUDY
COLLECTIONS = (COLLECTION, TRANSVERSE, metric_axial30.STUDY, metric_axial35.STUDY, metric_sheet.STUDY, *metric_lead.GRID)
ETCH = (*metric_etch_refinement.STUDIES, *COLLECTIONS)


def module(study):
    if study in metric_lead.GRID:
        return metric_lead
    if study==metric_sheet.STUDY:
        return metric_sheet
    if study == metric_axial35.STUDY:
        return metric_axial35
    if study == metric_axial30.STUDY:
        return metric_axial30
    if study == TRANSVERSE:
        return metric_transverse
    if study == COLLECTION:
        return metric_collection
    if study in ETCH:
        return metric_etch_refinement
    if study in TERMINALS:
        return metric_terminal_control
    if study == TAPER:
        return metric_taper_refinement
    raise ValueError("Unknown registered finite-grating study")


def cli(parser):
    options=parser.add_mutually_exclusive_group()
    options.add_argument("--etch-z", dest="physical_study", choices=ETCH)
    options.add_argument("--terminal-control",dest="physical_study",choices=TERMINALS)
    options.add_argument("--refine-taper-x",dest="physical_study",action="store_const",const=TAPER,
                         help="Independently refine the unetched straight taper at fixed 20 nm tooth mesh.")


def arguments(study):
    if study in ETCH:
        return ["--etch-z", study]
    return ["--refine-taper-x"] if study==TAPER else ["--terminal-control",study]


def mesh_x(x,model,nm,study):
    engine=module(study)
    if engine is metric_lead and nm==20:
        return engine.grid(x,model["pml"],study)
    if study in ETCH:
        return engine.taper_grid(x) if nm == 20 else x
    if study==TAPER:
        return engine.physical_grid(x) if nm==20 else x
    return engine.physical_grid(x,model["pml"],study)


def provenance(study,base_protocol,sha):
    engine=module(study)
    return {"physical_study":study,"study_implementation_sha256":sha(Path(engine.__file__)),
            "study_dispatch_sha256":sha(Path(__file__)),"base_grating_protocol_sha256":sha(base_protocol),
            "protocol_sha256":sha(engine.PROTOCOL)}
