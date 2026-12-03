"""Create an editable planar pulse study and inspect a native BeamZ result offline."""
import json
from pathlib import Path

from .project import normalize_project, save_project
from backend.beamz_planar import BeamzPlanarStudy, example_planar
from backend.beamz_planar_results import response as read_planar_result


def planar_project(*, device, gap_um=0.125, resolution=24):
    """Build a uniform strip (zero gap) or an aligned pair with a physical air/cladding gap."""
    if not 0 <= gap_um < 8:
        raise ValueError('Gap width must lie between zero and the 8 µm domain length.')
    settings = example_planar(gap_um).model_dump()
    settings.update(device=device, resolution=resolution)
    return normalize_project(BeamzPlanarStudy.model_validate(settings).model_dump())


def add_cli(commands):
    group = commands.add_parser('planar-pulse', help='create or inspect an editable BeamZ propagation study')
    operations = group.add_subparsers(dest='operation', required=True)
    create = operations.add_parser('example', help='write a canonical project with one guided pulse study')
    create.add_argument('--device', choices=('cpu', 'gpu'), required=True)
    create.add_argument('--gap-um', type=float, default=0.125)
    create.add_argument('--resolution', type=int, default=24)
    create.add_argument('--output', '-o', required=True, type=Path)
    read = operations.add_parser('field', help='read signed transfer and a native snapshot from a completed study')
    read.add_argument('run', type=Path)
    read.add_argument('--frame', type=int, default=0)
    read.add_argument('--output', '-o', type=Path)


def run_cli(args):
    if args.operation == 'example':
        project = planar_project(device=args.device, gap_um=args.gap_um, resolution=args.resolution)
        print(save_project(project, args.output))
    else:
        result = read_planar_result(args.run, frame=args.frame)
        if args.output is None:
            print(json.dumps(result, allow_nan=False))
        else:
            with args.output.open('x') as stream:
                json.dump(result, stream, allow_nan=False)
    return 0
