"""Create a bounded longitudinal DBR project and read its measured loss accounting."""
import json
from pathlib import Path
from ._resources import activate_backend
activate_backend()
from backend.dbr_study import example_dbr,example_active_dbr
from backend.dbr_results import response
from backend.project import normalize_project

__all__=['new_dbr_project','read_cavity_result']


def new_dbr_project(left_pairs=3,right_pairs=3,*,active=False):
    config=example_dbr(left_pairs,right_pairs).model_dump()
    if active:config['active_model']=example_active_dbr().model_dump()['active_model']
    return normalize_project(config)


def read_cavity_result(directory):
    return response(directory)


def add_cli(commands):
    cmd=commands.add_parser('cavity',help='create a passive DBR or effective sheet-laser project and inspect measured losses')
    actions=cmd.add_subparsers(dest='operation',required=True)
    new=actions.add_parser('example',help='write a project with an explicitly selected DBR layer sequence')
    new.add_argument('--left-pairs',choices=[2,3],type=int,default=3)
    new.add_argument('--right-pairs',choices=[2,3],type=int,default=3)
    new.add_argument('--active',action='store_true',help='enable the specified synthetic sheet carrier/photon model')
    new.add_argument('-o','--output',required=True,type=Path)
    get=actions.add_parser('result',help='read the measured source-free fields, loss rates and any active model')
    get.add_argument('input',type=Path);get.add_argument('-o','--output',type=Path)


def run_cli(args):
    if args.operation=='example':
        from .project import save_project
        save_project(new_dbr_project(args.left_pairs,args.right_pairs,active=args.active),args.output)
    else:
        payload=json.dumps(read_cavity_result(args.input),allow_nan=False,indent=2)+'\n'
        if args.output is None:print(payload,end='')
        else:
            with args.output.open('x') as stream:stream.write(payload)
    return 0
