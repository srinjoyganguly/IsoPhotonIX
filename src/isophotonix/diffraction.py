"""Offline creation, study preparation and inspection for periodic diffraction projects."""
import json
from pathlib import Path

from .project import save_project
from backend.periodic import PeriodicTE, example_periodic, example_blazed
from backend.periodic_project import example_periodic_project
from backend.slanted_grating import SlantedGrating
from backend.periodic_results import response as read_diffraction_result

__all__ = ['SlantedGrating', 'PeriodicTE', 'example_periodic_project', 'read_diffraction_result']


def add_cli(commands):
    sub = commands.add_parser('diffraction', help='create or inspect a one-dimensional periodic diffraction study')
    actions=sub.add_subparsers(dest='operation', required=True)
    create=actions.add_parser('example',help='write an editable two-layer periodic tooth project')
    create.add_argument('--polarization',choices=('te','tm'),default='te',help='TE tooth or TM multilevel grating')
    create.add_argument('--device',choices=('cpu','gpu'),required=True)
    create.add_argument('--output','-o',required=True,type=Path)
    slant=actions.add_parser('slanted',help='make a periodic staircase from a dielectric ridge with parallel slanted sidewalls')
    slant.add_argument('--design',type=Path,help='JSON containing SlantedGrating physical parameters (defaults to the filed Ansys optimum)')
    slant.add_argument('--device',choices=('cpu','gpu'),required=True)
    slant.add_argument('--output','-o',required=True,type=Path)
    inspect=actions.add_parser('spectrum',help='read order powers, signed amplitudes and the sampled complex field')
    inspect.add_argument('run',type=Path)
    inspect.add_argument('--output','-o',type=Path)


def run_cli(args):
    if args.operation=='slanted':
        data=json.loads(args.design.read_bytes()) if args.design else {}
        print(save_project(SlantedGrating.model_validate({**data,'device':args.device}).project(),args.output))
    elif args.operation=='example':
        from backend.project import normalize_project
        config=(example_blazed() if args.polarization=='tm' else example_periodic()).model_dump()
        config['device']=args.device
        print(save_project(normalize_project(config),args.output))
    else:
        payload=json.dumps(read_diffraction_result(args.run),indent=2,allow_nan=False)+'\n'
        if args.output is None:
            print(payload,end='')
        else:
            with args.output.open('x') as out:
                out.write(payload)
    return 0
