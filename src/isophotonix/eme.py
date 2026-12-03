"""Build an editable finite-wall mode expansion and inspect signed physical field components."""
import json
from pathlib import Path

from .project import normalize_project, save_project
from backend.eme_project import EmeStudy, example_eme
from backend.eme_results import response as read_eme_result


def eme_project(kind='step', *, segments=8, resolution=48, modes=24):
    settings=example_eme(kind,segments).model_dump()
    settings.update(resolution=resolution,mode_count=modes)
    return normalize_project(EmeStudy.model_validate(settings).model_dump())


def add_cli(commands):
    group=commands.add_parser('eme', help='create an editable finite-wall TE mode-matching project or inspect its results')
    operations=group.add_subparsers(dest='operation', required=True)
    create=operations.add_parser('example', help='write a canonical project containing actual contiguous strip sections')
    create.add_argument('--kind',choices=('step','taper','uniform','fresnel'),default='step')
    create.add_argument('--segments',type=int,default=8)
    create.add_argument('--resolution',type=int,default=48)
    create.add_argument('--modes',type=int,default=24)
    create.add_argument('--output','-o',required=True,type=Path)
    read=operations.add_parser('results',help='read the native S matrices and an incident-port field map')
    read.add_argument('run',type=Path)
    read.add_argument('--port',choices=('left','right'),default='left')
    read.add_argument('--component',choices=('Ez','Hx','Hy'),default='Ez')
    read.add_argument('--output','-o',type=Path)


def run_cli(args):
    if args.operation=='example':
        project=eme_project(args.kind,segments=args.segments,resolution=args.resolution,modes=args.modes)
        print(save_project(project,args.output))
    else:
        result=read_eme_result(args.run,int(args.port=='right'),args.component)
        if args.output is None:
            print(json.dumps(result,allow_nan=False))
        else:
            with args.output.open('x') as stream:json.dump(result,stream,allow_nan=False)
    return 0
