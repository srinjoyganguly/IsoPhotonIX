"""Local modal mesh studies with reproducible plans and restart-safe queue submission."""
import json
from pathlib import Path
from urllib.parse import quote, urlencode

from ._resources import activate_backend
from .queue import call

activate_backend()
from backend.modal_mesh import mesh_plan, compare_modal_meshes

__all__ = ['mesh_plan', 'compare_modal_meshes']


def add_cli(commands):
    group = commands.add_parser('mesh', help='plan, queue or compare finite-height modal mesh studies')
    actions = group.add_subparsers(dest='operation', required=True)
    for name in ('plan', 'queue'):
        sub = actions.add_parser(name)
        sub.add_argument('project', type=Path)
        sub.add_argument('--study', required=True, help='existing two-port study ID')
        sub.add_argument('--resolutions', nargs='+', required=True, type=int, metavar='CELLS_PER_UM')
        if name == 'queue':
            from uuid import UUID
            sub.add_argument('--request-id', required=True, type=UUID,
                             help='a UUID chosen once for this submission; reuse for retries')
            sub.add_argument('--port', type=int, default=8000)
        sub.add_argument('-o', '--output', type=Path, help='new JSON file (default stdout)')
    comp = actions.add_parser('compare')
    comp.add_argument('runs', nargs='+', type=Path, help='completed native job directories')
    comp.add_argument('-o', '--output', type=Path, help='new JSON report file (default stdout)')


def run_cli(args):
    from .project import read_project
    if args.output is not None and args.output.exists():
        raise FileExistsError('Output already exists.')
    if args.operation == 'compare':
        result = compare_modal_meshes(args.runs)
    else:
        project = read_project(args.project).model_dump()
        if args.operation == 'plan':
            result = mesh_plan(project, args.study, args.resolutions)
        else:
            if not 1 <= args.port <= 65535:
                raise ValueError('Choose a loopback port between 1 and 65535.')
            query = urlencode({'resolution': args.resolutions, 'request_id': str(args.request_id)}, doseq=True)
            result = call('POST', '/api/projects/' + quote(args.study, safe='') + '/mesh/queue?' + query, args.port, project)
    payload = json.dumps(result, indent=2, allow_nan=False) + '\n'
    if args.output is None:
        print(payload, end='')
    else:
        with args.output.open('x') as out:
            out.write(payload)
    return 1 if result.get('complete') is False else 0

