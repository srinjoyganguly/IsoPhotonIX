"""Create a physical capacitor cross section and inspect its native electrostatic field."""
import json
from pathlib import Path

from .project import normalize_project, save_project
from backend.electrostatic_project import ElectrostaticStudy, example_capacitance
from backend.electrostatic_results import FIELDS, response as read_field


def capacitance_project(*, ny=64, nz=32, top_V=1., bottom_V=0., device='cpu'):
    settings = example_capacitance().model_dump()
    settings.update(ny=ny, nz=nz, top_V=top_V, bottom_V=bottom_V, device=device)
    return normalize_project(ElectrostaticStudy.model_validate(settings).model_dump())


def add_cli(commands):
    command = commands.add_parser('electrostatics', help='create or inspect a static electrode cross section')
    operations = command.add_subparsers(dest='operation', required=True)
    create = operations.add_parser('example', help='write an editable dielectric-loaded capacitance project')
    create.add_argument('--device', choices=['cpu'], required=True)
    create.add_argument('--ny', type=int, default=64)
    create.add_argument('--nz', type=int, default=32)
    create.add_argument('--bottom-volts', type=float, default=0.)
    create.add_argument('--top-volts', type=float, default=1.)
    create.add_argument('-o', '--output', required=True, type=Path)
    read = operations.add_parser('field', help='inspect verified native potential, signed electric field or permittivity')
    read.add_argument('run', type=Path)
    read.add_argument('--component', choices=tuple(FIELDS), default='potential_V')
    read.add_argument('--samples', type=int, default=128)
    read.add_argument('-o', '--output', type=Path)


def run_cli(args):
    if args.operation == 'example':
        project = capacitance_project(ny=args.ny, nz=args.nz, top_V=args.top_volts, bottom_V=args.bottom_volts, device=args.device)
        print(save_project(project, args.output))
    else:
        result = read_field(args.run, field=args.component, samples=args.samples)
        if args.output is None:
            print(json.dumps(result, allow_nan=False))
        else:
            with args.output.open('x') as stream:
                json.dump(result, stream, allow_nan=False)
    return 0
