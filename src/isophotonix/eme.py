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


def vector_project(kind='step',*,resolution=24,modes=2,auxiliary_modes=0):
    from backend.vector_eme_project import vector_example
    from backend.project import normalize_project
    return normalize_project(vector_example(kind,resolution,modes,auxiliary_modes).model_dump())


def read_vector(run,*,section=0,channel=0,fraction=.5):
    from backend.vector_eme_results import response
    return response(Path(run),section=section,channel=channel,fraction=fraction)


def add_cli(commands):
    group=commands.add_parser('eme', help='create an editable finite-wall TE mode-matching project or inspect its results')
    operations=group.add_subparsers(dest='operation', required=True)
    create=operations.add_parser('example', help='write a canonical project containing actual contiguous strip sections')
    create.add_argument('--kind',choices=('step','taper','uniform','fresnel'),default='step')
    create.add_argument('--segments',type=int,default=8)
    create.add_argument('--resolution',type=int,default=48)
    create.add_argument('--modes',type=int,default=24)
    create.add_argument('--output','-o',required=True,type=Path)
    vector=operations.add_parser('vector-example',help='create a finite-height rectangular guide or step with six field components')
    vector.add_argument('--kind',choices=('step','uniform','lossy'),default='step')
    vector.add_argument('--resolution',type=int,default=24)
    vector.add_argument('--modes',type=int,default=2,help='power-carrying incident and output ports per side')
    vector.add_argument('--auxiliary-modes',type=int,default=0,help='additional unexcited matching channels for lossless periodic windows')
    vector.add_argument('--output','-o',type=Path,required=True)
    field=operations.add_parser('vector-results',help='read complex scattering and a physical field cross-section')
    field.add_argument('run',type=Path)
    field.add_argument('--section',type=int,default=0)
    field.add_argument('--channel',type=int,default=0,help='incident channel, left modes first and then right modes')
    field.add_argument('--fraction',type=float,default=.5,help='longitudinal fraction along the selected section')
    field.add_argument('--output','-o',type=Path)
    read=operations.add_parser('results',help='read the native S matrices and an incident-port field map')
    read.add_argument('run',type=Path)
    read.add_argument('--port',choices=('left','right'),default='left')
    read.add_argument('--component',choices=('Ez','Hx','Hy'),default='Ez')
    read.add_argument('--output','-o',type=Path)


def run_cli(args):
    if args.operation=='vector-example':
        print(save_project(vector_project(args.kind,resolution=args.resolution,modes=args.modes,auxiliary_modes=args.auxiliary_modes),args.output))
    elif args.operation=='vector-results':
        data=json.dumps(read_vector(args.run,section=args.section,channel=args.channel,fraction=args.fraction),allow_nan=False)
        if args.output is None:print(data)
        else:
            with args.output.open('x') as stream:stream.write(data+'\n')
    elif args.operation=='example':
        project=eme_project(args.kind,segments=args.segments,resolution=args.resolution,modes=args.modes)
        print(save_project(project,args.output))
    else:
        result=read_eme_result(args.run,int(args.port=='right'),args.component)
        if args.output is None:
            print(json.dumps(result,allow_nan=False))
        else:
            with args.output.open('x') as stream:json.dump(result,stream,allow_nan=False)
    return 0
