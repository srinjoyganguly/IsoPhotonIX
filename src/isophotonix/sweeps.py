"""Plan a physical scan offline and submit its cases to a local IsoPhotonIX host."""
import json
from pathlib import Path
from urllib.parse import quote, urlencode
from uuid import UUID

from ._resources import activate_backend
from .queue import call

activate_backend()
from backend.parameter_sweep import preview, sweep_plan


def plan(project, study, axes):
    data = project.model_dump() if hasattr(project, 'model_dump') else project
    return preview(sweep_plan({'project': data, 'axes': axes}, study))


def submit(project, study, axes, *, request_id, port=8000):
    data = project.model_dump() if hasattr(project, 'model_dump') else project
    path = '/api/projects/'+quote(study,safe='')+'/sweep/queue?request_id='+str(UUID(str(request_id)))
    return call('POST', path, port, {'project': data, 'axes': axes})


def report(request_id, *, port=8000, direction='t', order=0, parameter='S21'):
    query = urlencode({'direction': direction, 'order': order, 'parameter': parameter})
    return call('GET', '/api/analysis/project-sweeps/'+str(UUID(str(request_id)))+'?'+query, port)


def add_cli(commands):
    parser = commands.add_parser('sweep', help='scan physical dimensions or solver settings on the selected local target')
    actions = parser.add_subparsers(dest='operation', required=True)
    for operation in ('plan','queue','report'):
        cmd = actions.add_parser(operation)
        cmd.add_argument('--output','-o', type=Path, help='new JSON file, default stdout')
        if operation in ('plan','queue'):
            cmd.add_argument('project', type=Path)
            cmd.add_argument('--study', required=True)
            cmd.add_argument('--axes', required=True, type=Path, help='JSON list of physical axes and coordinates')
        if operation in ('queue','report'):
            cmd.add_argument('--request-id', type=UUID, required=True)
            cmd.add_argument('--port', type=int, default=8000)
        if operation == 'report':
            cmd.add_argument('--direction', choices=('t','r'), default='t')
            cmd.add_argument('--order', type=int, default=0)
            cmd.add_argument('--parameter', choices=('S11','S21','S12','S22'), default='S21')


def run_cli(args):
    from .project import read_project
    if args.output and args.output.exists():
        raise FileExistsError('Choose a new output file.')
    if hasattr(args,'port') and not 1 <= args.port <= 65535:
        raise ValueError('Choose a valid loopback port.')
    if args.operation == 'report':
        value = report(args.request_id, port=args.port, direction=args.direction, order=args.order, parameter=args.parameter)
    else:
        project = read_project(args.project)
        axes = json.loads(args.axes.read_bytes())
        if args.operation == 'plan':
            value = plan(project, args.study, axes)
        else:
            value = submit(project, args.study, axes, request_id=args.request_id, port=args.port)
    output = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n'
    if args.output:
        with args.output.open('x') as f:
            f.write(output)
    else:
        print(output,end='')
    return 0
