"""Offline creation, study preparation and inspection for periodic diffraction projects."""
import json
from pathlib import Path

from .project import save_project
from backend.periodic import PeriodicTE, example_periodic, example_blazed
from backend.periodic_project import example_periodic_project
from backend.slanted_grating import SlantedGrating
from backend.periodic_results import response as _read_fourier_result

__all__ = ['SlantedGrating', 'PeriodicTE', 'example_periodic_project', 'read_diffraction_result','fdfd_project','compare_periodic_runs']


def read_diffraction_result(directory):
    """Read and validate the stored finite-difference or Fourier diffraction arrays."""
    from backend.archive_io import open_artifact
    path=Path(directory)
    with open_artifact(path/'metadata.json') as stream:
        kind=json.load(stream).get('config',{}).get('study_type')
    if kind=='periodic-fdfd':
        from backend.fdfd_results import response
        return response(path)
    return _read_fourier_result(path)


def fdfd_project(project, study_id, cells_per_period, *, target):
    """Derive a new scalar TE frequency-domain grid study from the supplied Fourier project."""
    from backend.fdfd_project import add_fdfd_study
    return add_fdfd_study(project, study_id, cells_per_period, target)


def compare_periodic_runs(fourier_run, fdfd_run):
    """Compare native amplitudes and powers from two saved TE runs at their shared physical faces."""
    from backend.diffraction_pair import compare_saved
    return compare_saved(fourier_run, fdfd_run)


def add_cli(commands):
    sub = commands.add_parser('diffraction', help='create or inspect a one-dimensional periodic diffraction study')
    actions=sub.add_subparsers(dest='operation', required=True)
    from .vector_cell import add_actions
    add_actions(actions)
    create=actions.add_parser('example',help='write an editable two-layer periodic tooth project')
    create.add_argument('--polarization',choices=('te','tm'),default='te',help='TE tooth or TM multilevel grating')
    create.add_argument('--device',choices=('cpu','gpu'),required=True)
    create.add_argument('--output','-o',required=True,type=Path)
    slant=actions.add_parser('slanted',help='make a periodic staircase from a dielectric ridge with parallel slanted sidewalls')
    slant.add_argument('--design',type=Path,help='JSON containing SlantedGrating physical parameters (defaults to the filed Ansys optimum)')
    slant.add_argument('--device',choices=('cpu','gpu'),required=True)
    slant.add_argument('--output','-o',required=True,type=Path)
    derived=actions.add_parser('fdfd-project',help='add an independent TE finite-difference frequency-domain study to the same physical scene')
    derived.add_argument('project',type=Path)
    derived.add_argument('--study-id',required=True,help='existing Fourier TE study ID')
    derived.add_argument('--cells-per-period',type=int,required=True)
    derived.add_argument('--target',choices=('fdfd/cpu',),required=True)
    derived.add_argument('--output','-o',type=Path,required=True)
    compare=actions.add_parser('compare',help='compare a saved Fourier TE and finite-difference TE run at matched material faces')
    compare.add_argument('fourier_run',type=Path)
    compare.add_argument('fdfd_run',type=Path)
    compare.add_argument('--output','-o',type=Path)
    inspect=actions.add_parser('spectrum',help='read order powers, signed amplitudes and the sampled complex field')
    inspect.add_argument('run',type=Path)
    inspect.add_argument('--output','-o',type=Path)


def run_cli(args):
    if args.operation.startswith('vector-'):
        from .vector_cell import run_cli as run_vector
        return run_vector(args)
    if args.operation=='fdfd-project':
        from .project import read_project
        project=read_project(args.project)
        derived=fdfd_project(project,args.study_id,args.cells_per_period,target=args.target)
        print(save_project(derived,args.output))
    elif args.operation=='slanted':
        data=json.loads(args.design.read_bytes()) if args.design else {}
        print(save_project(SlantedGrating.model_validate({**data,'device':args.device}).project(),args.output))
    elif args.operation=='example':
        from backend.project import normalize_project
        config=(example_blazed() if args.polarization=='tm' else example_periodic()).model_dump()
        config['device']=args.device
        print(save_project(normalize_project(config),args.output))
    else:
        data=(compare_periodic_runs(args.fourier_run,args.fdfd_run) if args.operation=='compare'
              else read_diffraction_result(args.run))
        payload=json.dumps(data,indent=2,allow_nan=False)+'\n'
        if args.output is None:
            print(payload,end='')
        else:
            with args.output.open('x') as out:
                out.write(payload)
    return 0
