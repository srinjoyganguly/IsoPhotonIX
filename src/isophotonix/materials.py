"""Set up and inspect passive causal-film projects; native execution uses the registered Meep CPU worker."""
import json
from pathlib import Path
from ._resources import activate_backend
activate_backend()
from backend.causal_film import example_film
from backend.film_results import film_response
from backend.geometry_draft import evaluate_material,validate_material
from backend.project import normalize_project

__all__=['new_causal_film_project','read_film_result','evaluate_material','validate_material']


def new_causal_film_project():
    return normalize_project(example_film().model_dump())


def read_film_result(directory):
    return film_response(Path(directory))


def add_cli(commands):
    cmd=commands.add_parser('material',help='create a passive dispersive film or inspect actual measured spectra')
    actions=cmd.add_subparsers(dest='operation',required=True)
    new=actions.add_parser('example',help='create the canonical Lorentz-film project')
    new.add_argument('--output','-o',type=Path,required=True)
    inspect=actions.add_parser('spectrum',help='inspect a completed causal-film job directory')
    inspect.add_argument('input',type=Path)
    inspect.add_argument('--output','-o',type=Path)


def run_cli(args):
    if args.operation=='example':
        from .project import save_project
        save_project(new_causal_film_project(),args.output)
    else:
        data=json.dumps(read_film_result(args.input),indent=2,allow_nan=False)+'\n'
        if args.output is None:print(data,end='')
        else:
            with args.output.open('x') as stream:stream.write(data)
    return 0
