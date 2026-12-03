"""Build a saved symmetric-slab project and inspect a completed native MPB result."""
import json
from pathlib import Path

from .project import normalize_project, save_project
from backend.slab_modes import SlabModeStudy, example_modes
from backend.slab_mode_results import response as read_mode_result


def slab_project(polarization='TE', *, resolution=64):
    parameters=example_modes().model_dump()
    parameters.update(polarization=polarization,resolution=resolution)
    return normalize_project(SlabModeStudy.model_validate(parameters).model_dump())


def add_cli(commands):
    cmd=commands.add_parser('guided-modes',help='create or inspect a saved symmetric dielectric slab mode study')
    operations=cmd.add_subparsers(dest='operation',required=True)
    create=operations.add_parser('example',help='write a canonical editable symmetric slab project')
    create.add_argument('--polarization',choices=('TE','TM'),required=True)
    create.add_argument('--resolution',type=int,default=64)
    create.add_argument('--output','-o',type=Path,required=True)
    read=operations.add_parser('spectrum',help='inspect modal dispersion and a selected physical field')
    read.add_argument('run',type=Path)
    read.add_argument('--sample',type=int,default=0);read.add_argument('--order',type=int,default=0)
    read.add_argument('--output','-o',type=Path)


def run_cli(args):
    if args.operation=='example':
        print(save_project(slab_project(args.polarization,resolution=args.resolution),args.output))
    else:
        result=read_mode_result(args.run,args.sample,args.order)
        if args.output is not None:
            with args.output.open('x') as f:json.dump(result,f,allow_nan=False)
        else:print(json.dumps(result,allow_nan=False))
    return 0
