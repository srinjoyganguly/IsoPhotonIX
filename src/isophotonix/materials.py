"""Set up and inspect passive causal-film projects; native execution uses the registered Meep CPU worker."""
import json
from pathlib import Path
from ._resources import activate_backend
activate_backend()
from backend.causal_film import example_film,example_film_heat
from backend.causal_layout import example_causal_layout,example_uniaxial_layout,probe_response
from backend.film_results import film_response
from backend.geometry_draft import evaluate_material,validate_material
from backend.project import normalize_project

__all__=['new_causal_film_project','read_film_result','new_film_heat_project','new_causal_layout_project','read_layout_probe','new_uniaxial_layout_project','evaluate_material','validate_material']


def new_causal_film_project():
    return normalize_project(example_film().model_dump())


def new_film_heat_project():
    return normalize_project(example_film_heat().model_dump())


def new_causal_layout_project():
    return normalize_project(example_causal_layout().model_dump())


def new_uniaxial_layout_project():
    return normalize_project(example_uniaxial_layout().model_dump())


def read_layout_probe(directory):
    return probe_response(Path(directory))


def read_film_result(directory):
    return film_response(Path(directory))


def add_cli(commands):
    cmd=commands.add_parser('material',help='create a passive dispersive film or inspect actual measured spectra')
    actions=cmd.add_subparsers(dest='operation',required=True)
    new=actions.add_parser('example',help='create the canonical Lorentz-film project')
    new.add_argument('--output','-o',type=Path,required=True)
    heat=actions.add_parser('heat-example',help='create a film with measured optical absorption and steady conduction')
    heat.add_argument('--output','-o',type=Path,required=True)
    layout=actions.add_parser('layout-example',help='create a finite Lorentz guide with a native field probe')
    layout.add_argument('--output','-o',type=Path,required=True)
    crystal=actions.add_parser('uniaxial-example',help='create a finite guide with real dielectric tensors and a vector field probe')
    crystal.add_argument('--output','-o',type=Path,required=True)
    probe=actions.add_parser('probe',help='inspect the saved native 3D field probe')
    probe.add_argument('input',type=Path)
    probe.add_argument('--output','-o',type=Path)
    inspect=actions.add_parser('spectrum',help='inspect a completed causal-film job directory')
    inspect.add_argument('input',type=Path)
    inspect.add_argument('--output','-o',type=Path)


def run_cli(args):
    starters={'example':new_causal_film_project,'layout-example':new_causal_layout_project,'heat-example':new_film_heat_project,'uniaxial-example':new_uniaxial_layout_project}
    if args.operation in starters:
        from .project import save_project
        project=starters[args.operation]()
        save_project(project,args.output)
    else:
        result=read_layout_probe(args.input) if args.operation=='probe' else read_film_result(args.input)
        data=json.dumps(result,indent=2,allow_nan=False)+'\n'
        if args.output is None:print(data,end='')
        else:
            with args.output.open('x') as stream:stream.write(data)
    return 0
