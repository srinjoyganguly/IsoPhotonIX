"""Plan a physical scan offline and submit its cases to a local IsoPhotonIX host."""
import json
from pathlib import Path
from urllib.parse import quote, urlencode
from uuid import UUID

from ._resources import activate_backend
from .queue import call

activate_backend()
from backend.parameter_sweep import preview, sweep_plan


def plan(project, study, axes, *, sampling=None,strip_mesh_limits=None):
    data = project.model_dump() if hasattr(project, 'model_dump') else project
    return preview(sweep_plan({'project': data, 'axes': axes, 'sampling': sampling,'strip_mesh_limits':strip_mesh_limits}, study))


def submit(project, study, axes, *, request_id, port=8000, sampling=None,strip_mesh_limits=None):
    data = project.model_dump() if hasattr(project, 'model_dump') else project
    path = '/api/projects/'+quote(study,safe='')+'/sweep/queue?request_id='+str(UUID(str(request_id)))
    return call('POST', path, port, {'project': data, 'axes': axes, 'sampling': sampling,'strip_mesh_limits':strip_mesh_limits})


def report(request_id, *, port=8000, direction='t', order=0, parameter='S21'):
    query = urlencode({'direction': direction, 'order': order, 'parameter': parameter})
    return call('GET', '/api/analysis/project-sweeps/'+str(UUID(str(request_id)))+'?'+query, port)


def objective(request_id, *, port=8000, direction='t', order=0, parameter='S21',
              objective='maximize-minimum', threshold=.25):
    query=urlencode({'direction':direction,'order':order,'parameter':parameter,'objective':objective,'threshold':threshold})
    return call('GET','/api/analysis/project-sweeps/'+str(UUID(str(request_id)))+'/objective?'+query,port)


def convergence(request_id, *, port=8000, absolute_power=.005, phase_rad=.08, phase_power_floor=.01, flux_closure=1e-8):
    query = urlencode(dict(absolute_power=absolute_power, phase_rad=phase_rad, phase_power_floor=phase_power_floor,
                           flux_closure=flux_closure))
    return call('GET', '/api/analysis/project-sweeps/'+str(UUID(str(request_id)))+'/basis-convergence?'+query, port)


def add_cli(commands):
    parser = commands.add_parser('sweep', help='scan physical dimensions or solver settings on the selected local target')
    actions = parser.add_subparsers(dest='operation', required=True)
    for operation in ('plan','queue','report','objective','convergence'):
        cmd = actions.add_parser(operation)
        cmd.add_argument('--output','-o', type=Path, help='new JSON file, default stdout')
        if operation in ('plan','queue'):
            cmd.add_argument('project', type=Path)
            cmd.add_argument('--study', required=True)
            cmd.add_argument('--axes', required=True, type=Path, help='JSON list of physical axes and coordinates')
            cmd.add_argument('--uniform-trials',type=int,metavar='COUNT', help='independent continuous uniform samples from each pair of bounds')
            cmd.add_argument('--seed',type=int,help='required explicit seed for uniform trials')
            cmd.add_argument('--strip-relative-neff',type=float,help='registered relative index limit for a pure strip mesh scan (default .005)')
            cmd.add_argument('--strip-relative-area',type=float,help='registered relative area limit for a pure strip mesh scan (default .01)')
        if operation == 'convergence':
            cmd.add_argument('--absolute-power', type=float, default=.005)
            cmd.add_argument('--phase-rad', type=float, default=.08)
            cmd.add_argument('--phase-power-floor', type=float, default=.01)
            cmd.add_argument('--flux-closure', type=float, default=1e-8)
        if operation in ('queue','report','objective','convergence'):
            cmd.add_argument('--request-id', type=UUID, required=True)
            cmd.add_argument('--port', type=int, default=8000)
        if operation in ('report','objective'):
            cmd.add_argument('--direction', choices=('t','r'), default='t')
            cmd.add_argument('--order', type=int, default=0)
            if operation=='objective':
                cmd.add_argument('--objective',choices=('maximize-minimum','minimize-maximum'),default='maximize-minimum')
                cmd.add_argument('--threshold',type=float,default=.25)
            cmd.add_argument('--parameter', choices=('S11','S21','S12','S22'), default='S21')


def run_cli(args):
    from .project import read_project
    if args.output and args.output.exists():
        raise FileExistsError('Choose a new output file.')
    if hasattr(args,'port') and not 1 <= args.port <= 65535:
        raise ValueError('Choose a valid loopback port.')
    if args.operation == 'convergence':
        value = convergence(args.request_id, port=args.port, absolute_power=args.absolute_power,
                            phase_rad=args.phase_rad, phase_power_floor=args.phase_power_floor,
                            flux_closure=args.flux_closure)
    elif args.operation == 'objective':
        value = objective(args.request_id,port=args.port,direction=args.direction,order=args.order,parameter=args.parameter,objective=args.objective,threshold=args.threshold)
    elif args.operation == 'report':
        value = report(args.request_id, port=args.port, direction=args.direction, order=args.order, parameter=args.parameter)
    else:
        project = read_project(args.project)
        axes = json.loads(args.axes.read_bytes())
        if (args.uniform_trials is None) != (args.seed is None):
            raise ValueError('Specify both the uniform trial count and random seed.')
        sampling = None if args.uniform_trials is None else {'kind':'independent-uniform','count':args.uniform_trials,'seed':args.seed}
        limits={k:v for k,v in [('relative_neff',args.strip_relative_neff),('relative_area',args.strip_relative_area)] if v is not None} or None
        if args.operation == 'plan':
            value = plan(project, args.study, axes, sampling=sampling,strip_mesh_limits=limits)
        else:
            value = submit(project, args.study, axes, request_id=args.request_id, port=args.port, sampling=sampling,strip_mesh_limits=limits)
    output = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n'
    if args.output:
        with args.output.open('x') as f:
            f.write(output)
    else:
        print(output,end='')
    return 0
