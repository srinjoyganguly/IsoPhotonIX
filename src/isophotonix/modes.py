"""Build a saved symmetric-slab project and inspect a completed native MPB result."""
import json
from pathlib import Path

from .project import normalize_project, save_project
from backend.mode_area import dual_widths, electric_mode_area
from backend.strip_modes import strip_project
from backend.strip_mode_results import response as _strip_response, native_cut, cut_csv
from backend.slab_modes import SlabModeStudy, example_modes
from backend.slab_mode_results import response as read_mode_result


def slab_project(polarization='TE', *, resolution=64):
    parameters=example_modes().model_dump()
    parameters.update(polarization=polarization,resolution=resolution)
    return normalize_project(SlabModeStudy.model_validate(parameters).model_dump())


def strip_area_evidence():
    from ._resources import application_root
    from backend.strip_area_evidence import read_strip_area
    return read_strip_area(application_root()/'docs/verification')


def read_strip_mode(run,quantity='intensity'):
    root=Path(run)
    return _strip_response(root,json.loads((root/'config.json').read_bytes()),quantity)


def read_strip_cut(run, quantity, axis, at_um):
    root=Path(run)
    return native_cut(root,json.loads((root/'config.json').read_bytes()),quantity,axis,at_um)


def add_cli(commands):
    cmd=commands.add_parser('guided-modes',help='create or inspect a saved symmetric dielectric slab mode study')
    operations=cmd.add_subparsers(dest='operation',required=True)
    create=operations.add_parser('example',help='write a canonical editable symmetric slab project')
    create.add_argument('--polarization',choices=('TE','TM'),required=True)
    create.add_argument('--resolution',type=int,default=64)
    create.add_argument('--output','-o',type=Path,required=True)
    vector=operations.add_parser('vector-example',help='create a finite-height rectangular-strip MPB project')
    vector.add_argument('--family',choices=['quasi-TE','quasi-TM'],required=True)
    vector.add_argument('--resolution',type=int,default=48)
    vector.add_argument('--output','-o',type=Path,required=True)
    field=operations.add_parser('vector-field',help='read an actual solved strip vector field on its physical transverse plane')
    field.add_argument('run',type=Path)
    field.add_argument('--quantity',default='intensity')
    field.add_argument('--output','-o',type=Path)
    cut=operations.add_parser('vector-cut',help='export a full-resolution physical line of the saved strip mode')
    cut.add_argument('run',type=Path)
    cut.add_argument('--axis',choices=['y','z'],required=True,help='axis along which samples vary')
    cut.add_argument('--at-um',type=float,required=True,help='coordinate on the other transverse axis')
    cut.add_argument('--quantity',default='intensity')
    cut.add_argument('--format',choices=['json','csv'],default='json')
    cut.add_argument('--output','-o',type=Path)
    evidence=operations.add_parser('strip-area',help='inspect measured native strip mode areas, grid sensitivity and the published comparison')
    evidence.add_argument('--output','-o',type=Path)
    read=operations.add_parser('spectrum',help='inspect modal dispersion and a selected physical field')
    read.add_argument('run',type=Path)
    read.add_argument('--sample',type=int,default=0);read.add_argument('--order',type=int,default=0)
    read.add_argument('--output','-o',type=Path)


def run_cli(args):
    if args.operation=='vector-example':
        print(save_project(strip_project(family=args.family,resolution=args.resolution),args.output))
    elif args.operation=='example':
        print(save_project(slab_project(args.polarization,resolution=args.resolution),args.output))
    else:
        if args.operation=='strip-area':result=strip_area_evidence()
        elif args.operation=='vector-field':result=read_strip_mode(args.run,args.quantity)
        elif args.operation=='vector-cut':
            result=read_strip_cut(args.run,args.quantity,args.axis,args.at_um)
            if args.format=='csv':
                data=cut_csv(result)
                if args.output is None:print(data,end='')
                else:
                    with args.output.open('x',newline='') as f:f.write(data)
                return 0
        else:result=read_mode_result(args.run,args.sample,args.order)
        if args.output is not None:
            with args.output.open('x') as f:json.dump(result,f,allow_nan=False)
        else:print(json.dumps(result,allow_nan=False))
    return 0
