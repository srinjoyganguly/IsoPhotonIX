"""Launch the installed interface or inspect its local solver targets."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile


def main(argv=None):
    parser = argparse.ArgumentParser(prog='isophotonix', description='IsoPhotonIX local photonics simulation and design')
    commands = parser.add_subparsers(dest='command', required=True)
    from ._resources import activate_backend
    resources = activate_backend()
    from backend.storage import add_cli, storage_command
    add_cli(commands)
    from .queue import add_commands as add_queue_commands
    add_queue_commands(commands)
    from .gds import add_cli as add_gds_cli
    add_gds_cli(commands)
    from .resonances import add_cli as add_resonances_cli
    add_resonances_cli(commands)
    from .circuit import add_cli as add_circuit_cli
    add_circuit_cli(commands)
    from .cavity import add_cli as add_cavity_cli
    add_cavity_cli(commands)
    from .wave_optics import add_cli as add_wave_cli
    add_wave_cli(commands)
    from .fabrication import add_cli as add_fabricate_cli
    add_fabricate_cli(commands)
    from .materials import add_cli as add_material_cli
    add_material_cli(commands)
    from .sweeps import add_cli as add_sweep_cli
    add_sweep_cli(commands)
    from .mesh import add_cli as add_mesh_cli
    add_mesh_cli(commands)
    from .electrostatics import add_cli as add_electrostatic_cli
    add_electrostatic_cli(commands)
    from .eme import add_cli as add_eme_cli
    add_eme_cli(commands)
    from .planar import add_cli as add_planar_cli
    add_planar_cli(commands)
    from .modes import add_cli as add_mode_cli
    add_mode_cli(commands)
    from .diffraction import add_cli as add_diffraction_cli
    add_diffraction_cli(commands)
    datasets = commands.add_parser('datasets', help='inspect and retrieve pinned optional reference files')
    datasets.add_argument('--data-dir', type=Path)
    actions = datasets.add_subparsers(dest='operation', required=True)
    spatial = actions.add_parser('import-spatial', help='install the full historical spatial reference')
    spatial.add_argument('source', type=Path)
    spatial.add_argument('--data-dir', type=Path, default=argparse.SUPPRESS)
    listing = actions.add_parser('list', help='list immutable reference IDs, sizes and checksums')
    listing.add_argument('--filter', default='', help='show IDs containing this text')
    listing.add_argument('--json', action='store_true')
    fetch = actions.add_parser('fetch', help='retrieve one reference and verify its size and SHA-256')
    fetch.add_argument('id', help='exact reference path from datasets list')
    fetch.add_argument('--output', '-o', type=Path, required=True)
    fetch.add_argument('--from-file', type=Path, help='verify and copy a local source without a download')
    restore=actions.add_parser('restore',help='restore pinned references at their historical source paths')
    cohort=restore.add_mutually_exclusive_group(required=True)
    cohort.add_argument('--id',help='one exact reference ID from datasets list')
    cohort.add_argument('--grating-meshes',action='store_true',help='restore the signed finite-grating arrays used by the full native evidence regression')
    cohort.add_argument('--regression',action='store_true',help='restore the six small numerical regression fixtures')
    cohort.add_argument('--all',action='store_true',help='restore every historical calibration array')
    restore.add_argument('--checkout',type=Path,default=Path.cwd(),help='existing source checkout (default: working directory)')
    restore.add_argument('--download',action='store_true',help='permit a pinned public download if the local verified cache lacks the file')
    web = commands.add_parser('web', help='serve the local workbench on 127.0.0.1')
    web.add_argument('--port', type=int, default=8000)
    desktop = commands.add_parser('desktop', help='launch the local workbench in a dedicated browser app window')
    desktop.add_argument('--port', type=int, default=8765)
    desktop.add_argument('--browser', help='path to a Chromium-based browser executable')
    doctor = commands.add_parser('doctor', help='probe Meep and FDTDX on CPU and NVIDIA (Meep CUDA for 2D slabs and 3D sheet-driven guides)')
    doctor.add_argument('--json', action='store_true', help='print machine-readable probe results')
    run = commands.add_parser('run', help='run an exported study configuration in its selected solver')
    run.add_argument('config', type=Path)
    run.add_argument('--output', required=True, type=Path, help='new directory for the result')
    run.add_argument('--study', help='selected study ID for a project containing multiple studies')
    project = commands.add_parser('project', help='create, import or validate a portable project')
    operations = project.add_subparsers(dest='operation', required=True)
    create = operations.add_parser('new', help='create an empty editable project')
    create.add_argument('--name', required=True)
    create.add_argument('-o', '--output', required=True, type=Path)
    migrate = operations.add_parser('import', help='normalize project, geometry or finite-layout JSON')
    migrate.add_argument('input', type=Path)
    migrate.add_argument('-o', '--output', required=True, type=Path)
    inspect = operations.add_parser('validate', help='validate project structure without executing a study')
    inspect.add_argument('input', type=Path)
    from backend.study_recommendation import ROUTES
    guide = operations.add_parser('recommend', help='check which studies can measure a physical quantity in this scene')
    guide.add_argument('input', type=Path)
    guide.add_argument('--quantity', choices=tuple(ROUTES), required=True)
    references = commands.add_parser('compare-examples',help='reproduce the published component comparisons with local MPB')
    references.add_argument('--output',required=True,type=Path,help='new directory for measured results and refinement records')
    references.add_argument('--case',choices=('all','lumerical-coupler','tidy3d-strip-plugin'),default='all')
    references.add_argument('--resolutions',nargs='+',type=int,help='increasing grid densities, 24–256 cells/µm')
    cavity = commands.add_parser('benchmark-cavity', help='measure passive Fabry–Pérot modes with Meep against COMSOL Table 1')
    cavity.add_argument('--output', required=True, type=Path, help='new folder for the report, traces, Python and notebook')
    beamz = commands.add_parser('benchmark-beamz', help='run a local BeamZ reference study')
    beamz.add_argument('--device', required=True, choices=['cpu', 'gpu'])
    beamz.add_argument('--output', required=True, type=Path, help='new folder for the numerical reference study')
    calibration = commands.add_parser('calibrate',help='run a calibrated component preset and export its exact program and measurements')
    calibration.add_argument('case',choices=['coupler','splitter','ring','grating','multimode','multimode-3d','ring-3d','grating-3d','multimode-tm','layout-ports-2d','layout-ports-3d'])
    calibration.add_argument('--solver',choices=['meep','fdtdx'],required=True)
    calibration.add_argument('--device',choices=['cpu','gpu'],required=True)
    calibration.add_argument('--resolution',type=int,help='cells per µm on supported matrix presets')
    calibration.add_argument('--offset-um',type=float,help='lateral offset for a multimode joint, in µm')
    calibration.add_argument('--geometry-3d',choices=['lumerical','tidy3d','compact','compact-narrow','compact-radiation'],help='3D ring or grating geometry')
    calibration.add_argument('--layout',type=Path,help='planar model JSON with polygon vertices and port positions')
    calibration.add_argument('--port-distance-um',type=float,help='distance from the TM joint to its port planes')
    calibration.add_argument('--duration-um-c',type=float,help='observation duration for a loaded 3D ring in µm/c')
    calibration.add_argument('--ring-interface',choices=['legacy','exact-area','wall-tensor','reciprocal-wall'],help='lateral material coverage for the 3D ring')
    calibration.add_argument('--ring-material',choices=['constant','palik-ade'],help='material response of the 16-cell, exact-area Lumerical ring')
    calibration.add_argument('--grating-material-model',choices=['volume-average','direct-yee','residual-depth-only'],help='material sampling for the finite grating')
    calibration.add_argument('--grating-domain',choices=['full','mirror-y'],help='use the full domain or a qualified reflection symmetry')
    calibration.add_argument('--grating-spectrum',choices=['standard','dense'],help='five samples or 21 samples for the 12-cell Lumerical grating')
    calibration.add_argument('--resolve-weak-return',action='store_true',default=None,
                             help='also wait for the reflected amplitude on the 16-cell Tidy3D mirror grating, up to 2,000 fs')
    calibration.add_argument('--ring-scope',choices=['full','lumerical','tidy3d'])
    calibration.add_argument('--grating-scope',choices=['full','tidy3d-compact','lumerical-article','lumerical-project','lumerical-output','tidy3d-radiation','lumerical-radiation'])
    calibration.add_argument('--material-model',choices=['legacy-x','yee-aligned','polygon-area'],help='FDTDX permittivity placement')
    calibration.add_argument('--checkpoint',type=Path,help='reuse matching measured native stages from this directory')
    calibration.add_argument('--export-only', action='store_true', help='write a runnable Python and notebook ZIP without executing the solver')
    calibration.add_argument('--output',type=Path,required=True,help='new local study directory')
    mesh = commands.add_parser('compare-taper-mesh', help='measure changes between two saved taper-port meshes')
    mesh.add_argument('coarse', type=Path, help='coarse result directory or extracted result export')
    mesh.add_argument('fine', type=Path, help='finer result directory for the same physical study and target')
    mesh.add_argument('--output', type=Path, help='new JSON file for the report (default: standard output)')
    propagation = commands.add_parser('compare-propagation', help='compare measured straight-guide propagation phase')
    propagation.add_argument('input', type=Path, help='v1 JSON or JSON.gz with paired effective indices, wavelengths and lengths')
    propagation.add_argument('--output', type=Path, help='new report file (default: standard output)')
    propagation.add_argument('--format', choices=('json', 'csv'), default='json')
    setup = commands.add_parser('setup', help='install a managed local numerical environment')
    setup.add_argument('profile', choices=['meep', 'fdtdx-cpu', 'fdtdx-cuda12', 'beamz-cpu'])
    setup.add_argument('--conda', help='path to the Conda executable')
    setup.add_argument('--offline', action='store_true', help='install from the existing package cache or wheelhouse')
    setup.add_argument('--wheelhouse', type=Path, help='local directory of wheels for a managed pip-based solver')
    for command in (web, desktop, doctor, setup, run, references, cavity, beamz, calibration):
        command.add_argument('--data-dir', type=Path, help='location for local runs, settings and managed environments')
    args = parser.parse_args(argv)
    if args.command == 'electrostatics':
        from .electrostatics import run_cli
        try:
            return run_cli(args)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            parser.exit(1, str(exc)+chr(10))
    if args.command == 'eme':
        from .eme import run_cli
        try:
            return run_cli(args)
        except (ValueError, KeyError, TypeError, OSError, IndexError) as exc:
            parser.exit(1, str(exc)+chr(10))
    if args.command == 'planar-pulse':
        from .planar import run_cli
        try:
            return run_cli(args)
        except (ValueError, KeyError, TypeError, OSError, IndexError) as exc:
            parser.exit(1, str(exc)+chr(10))
    if args.command == 'guided-modes':
        from .modes import run_cli
        try:
            return run_cli(args)
        except (ValueError,KeyError,TypeError,OSError,IndexError) as exc:
            parser.exit(1, str(exc)+chr(10))
    if args.command == 'diffraction':
        from .diffraction import run_cli
        try:
            return run_cli(args)
        except (ValueError,KeyError,TypeError,OSError) as exc:
            parser.exit(1, f'Diffraction: {exc}\n')
    if args.command == 'sweep':
        from .sweeps import run_cli
        from http.client import HTTPException
        try:
            return run_cli(args)
        except (ValueError, TypeError, KeyError, OSError, HTTPException) as error:
            parser.exit(1, f'Parameter sweep: {error}\n')
    if args.command == 'mesh':
        from .mesh import run_cli
        from http.client import HTTPException
        try:
            return run_cli(args)
        except (ValueError, TypeError, KeyError, OSError, HTTPException) as error:
            parser.exit(1, f'Modal mesh study: {error}\n')
    if args.command == 'queue':
        from .queue import command
        from http.client import HTTPException
        try:
            command(args)
        except (ValueError, OSError, HTTPException) as error:
            parser.exit(1, f'Local queue: {error}\n')
        return 0
    if args.command=='cavity':
        from .cavity import run_cli
        try:
            return run_cli(args)
        except (ValueError,KeyError,TypeError,OSError) as exc:
            parser.exit(1,f'Cavity study: {exc}\n')
    if args.command == 'fabricate':
        from .fabrication import run_cli
        try:return run_cli(args)
        except (OSError,ValueError,KeyError,TypeError,RuntimeError) as exc:parser.exit(2,f'{exc}\n')
    if args.command == 'wave':
        from .wave_optics import run_cli
        try:return run_cli(args)
        except (OSError,ValueError,KeyError,IndexError,TypeError) as exc:parser.exit(2,f'{exc}\n')
    if args.command == 'material':
        from .materials import run_cli
        try:
            return run_cli(args)
        except (OSError,ValueError,KeyError,TypeError) as exc:
            parser.exit(2, f'{exc}\n')
    if args.command == 'resonances':
        from .resonances import run_cli
        try:
            return run_cli(args)
        except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
            parser.exit(2, str(exc)+chr(10))
    if args.command == 'circuit':
        from .circuit import run_cli
        try:
            return run_cli(args)
        except (OSError,ValueError,KeyError,TypeError) as exc:
            parser.exit(2, f'{exc}\n')
    if args.command == 'gds':
        from .gds import run_cli
        try:
            return run_cli(args)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            parser.exit(2, f'{exc}\n')
    if args.command == 'datasets':
        from backend.dataset_catalog import catalog, fetch, restore_arrays
        from backend.evidence import import_reference
        from backend.solver_environment import default_user_state
        try:
            if args.operation == 'list':
                rows = [row for name, row in catalog(resources).items() if args.filter.lower() in name.lower()]
                if args.json:
                    print(json.dumps(rows, indent=2))
                else:
                    for row in rows:
                        print(f"{row['bytes']:>10}  {row['sha256']}  {row['path']}")
            elif args.operation == 'restore':
                for path in restore_arrays(resources,args.checkout,identifier=args.id,all_arrays=args.all,regression=args.regression,grating_meshes=args.grating_meshes,download=args.download):
                    print(path)
            elif args.operation == 'fetch':
                print(fetch(resources, args.id, args.output, local_source=args.from_file))
            else:
                print(import_reference(args.source, args.data_dir or default_user_state()))
        except (ValueError, OSError) as error:
            parser.exit(1, f'Dataset import stopped: {error}\n')
        return 0
    if args.command in ('disk-usage', 'clean', 'cache'):
        from backend.solver_environment import default_user_state
        try:
            storage_command(args, (args.data_dir or default_user_state()).expanduser())
        except (ValueError, OSError) as error:
            parser.exit(1, f'Storage operation stopped: {error}\n')
        return 0
    if args.command in ('web', 'desktop') and not 1 <= args.port <= 65535:
        parser.error('Choose a port from 1 to 65535.')
    if args.command == 'project':
        from .project import new_project, read_project, save_project
        try:
            doc = new_project(args.name) if args.operation == 'new' else read_project(args.input)
            if args.operation == 'recommend':
                from .project import recommend_studies
                print(json.dumps(recommend_studies(doc, args.quantity), ensure_ascii=False, indent=2, allow_nan=False))
            elif args.operation == 'validate':
                print(json.dumps({'id': doc.id, 'name': doc.name, 'studies': [study.id for study in doc.studies]}))
            else:
                print(save_project(doc, args.output))
        except (ValueError, OSError, KeyError, TypeError) as exc:
            parser.exit(1, f'Project error: {exc}\n')
        return 0
    if args.command == 'compare-propagation':
        from tempfile import NamedTemporaryFile
        from .propagation import propagation_csv, read_propagation
        try:
            report = read_propagation(args.input)
            result = propagation_csv(report) if args.format == 'csv' else json.dumps(report, indent=2, allow_nan=False) + '\n'
            if args.output is None:
                sys.stdout.write(result)
            else:
                # Publish only complete reports. The link fails if another process already created the target.
                with NamedTemporaryFile(dir=args.output.parent, prefix='.isophotonix-') as stream:
                    stream.write(result.encode('utf-8'))
                    stream.flush()
                    os.fsync(stream.fileno())
                    os.link(stream.name, args.output)
        except (ValueError, OSError) as exc:
            parser.exit(1, f'Could not compare propagation: {exc}\n')
        return 0
    if args.command in ('web', 'desktop') and not (resources / 'frontend/dist/index.html').is_file():
        parser.exit(1, 'The compiled interface is missing. Reinstall the built IsoPhotonIX wheel.\n')
    # The application source lives in a private package resource tree. Numerical
    # subprocesses run with that tree as their cwd and resolve the same sources.
    if args.command == 'compare-taper-mesh':
        from backend.taper_refinement import compare_taper_mesh
        try:
            report = compare_taper_mesh(args.coarse, args.fine)
            result = json.dumps(report, indent=2, allow_nan=False)
            if args.output:
                with args.output.open('x', encoding='utf-8') as stream:
                    stream.write(result + '\n')
                print(f'Saved mesh sensitivity report to {args.output}')
            else:
                print(result)
        except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as error:
            parser.exit(1, f'Could not compare taper meshes: {error}\n')
        return 0
    from backend.solver_environment import default_user_state
    data = (args.data_dir or default_user_state()).expanduser().resolve()
    os.environ['ISOPHOTONIX_DATA_DIR'] = str(data)
    os.environ['PHOTONICS_DATA_DIR'] = str(data)  # Older workers and exported programs.
    data.mkdir(mode=0o700, parents=True, exist_ok=True)
    if args.command == 'calibrate':
        from backend.calibrations import Calibration, design_archive, run_config
        try:
            model=Calibration(revision=2,case=args.case,solver=args.solver,device=args.device,resolution=args.resolution,offset_um=args.offset_um,material_model=args.material_model,grating_scope=args.grating_scope,ring_scope=args.ring_scope,geometry_3d=args.geometry_3d,port_distance_um=args.port_distance_um,duration_um_c=args.duration_um_c,
                              ring_interface=args.ring_interface,ring_material=args.ring_material,
                              grating_material_model=args.grating_material_model,grating_spectrum=args.grating_spectrum,grating_domain=args.grating_domain,
                              grating_resolve_return=args.resolve_weak_return,
                              planar_layout=json.loads(args.layout.read_text()) if args.layout is not None else None)
            if args.export_only:
                archive = design_archive(model)
                args.output.mkdir(parents=True, exist_ok=False)
                (args.output/'python-notebook.zip').write_bytes(archive)
                return 0
            return run_config(model.model_dump(),args.output,args.checkpoint)
        except (OSError,ValueError,RuntimeError) as error:
            parser.exit(1,f'Calibration failed: {error}\n')
    if args.command == 'desktop':
        from .desktop import launch_desktop
        try:
            return launch_desktop(data, args.port, args.browser)
        except (OSError, RuntimeError, ValueError) as error:
            parser.exit(1, f'Could not launch the desktop workbench: {error}\n')
    if args.command == 'web':
        import fcntl
        import uvicorn
        # A second server with the same run store could recover a still-active
        # worker as interrupted. Claim the store before the application starts.
        state = data / '.local'
        state.mkdir(parents=True, exist_ok=True)
        with (state / 'web.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.exit(1, f'Another workbench server is already using {data}.\n')
            print(f'Open http://127.0.0.1:{args.port} in your browser. Runs are saved under {data / "runs"}.', flush=True)
            uvicorn.run('backend.app:app', host='127.0.0.1', port=args.port)
        return 0
    if args.command == 'run':
        return subprocess.call([sys.executable, str(resources / 'scripts/run_simulation.py'),
                                str(args.config.resolve()), '--output', str(args.output.resolve()),
                                *(['--study', args.study] if args.study is not None else [])])
    if args.command == 'benchmark-beamz':
        from backend.solver_environment import solver_interpreter
        interpreter = solver_interpreter('beamz', args.device, data)
        return subprocess.call([interpreter, str(resources / 'scripts/benchmark_beamz_reference.py'),
                                '--device', args.device, '--output', str(args.output.resolve())])
    if args.command == 'benchmark-cavity':
        from backend.runtime import interpreter, worker_env
        return subprocess.call([interpreter('meep'), str(resources / 'scripts/benchmark_passive_cavity.py'),
                                '--output', str(args.output.resolve())], env={**worker_env('meep', 'cpu'), 'OPENBLAS_NUM_THREADS': '1'})
    if args.command == 'compare-examples':
        from backend.runtime import interpreter, worker_env
        command = [interpreter('meep'), str(resources/'scripts/benchmark_component_references.py'),
                   '--output', str(args.output.resolve()), '--case', args.case]
        if args.resolutions:
            command.extend(['--resolutions', *map(str, args.resolutions)])
        return subprocess.call(command, env=worker_env('meep','cpu'))
    if args.command == 'setup':
        try:
            if args.profile == 'meep':
                from .managed_setup import setup_meep
                if args.wheelhouse:
                    parser.error('--wheelhouse applies to FDTDX and BeamZ setup. Meep uses the Conda package cache.')
                result = setup_meep(conda=args.conda, offline=args.offline, data_dir=data, resources=resources)
            elif args.profile == 'beamz-cpu':
                from .beamz_setup import setup_beamz
                if args.conda:
                    parser.error('--conda applies to the Meep setup profile.')
                result = setup_beamz(offline=args.offline, wheelhouse=args.wheelhouse, data_dir=data, resources=resources)
            else:
                from .fdtdx_setup import setup_fdtdx
                if args.conda:
                    parser.error('--conda applies to the Meep setup profile.')
                result = setup_fdtdx(profile=args.profile, offline=args.offline, wheelhouse=args.wheelhouse,
                                     data_dir=data, resources=resources)
        except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as error:
            parser.exit(1, f'{error}\n')
        print(json.dumps(result, indent=2))
        return 0
    from backend.capabilities import capabilities, volume_target
    result = capabilities(refresh=True)
    if args.json:
        print(json.dumps({'data_dir': str(data), 'targets': result['targets']}, indent=2))
    else:
        print(f'Local data: {data}')
        for target in result['targets']:
            if (target['solver'], target['device']) == ('meep', 'gpu'):
                for label, probe in [('2D slab', target), ('3D guide', volume_target(target))]:
                    if probe['available']:
                        counts = probe['meep_backend']
                        detail = (f"ready {probe.get('device_name', '')} · {counts['backend_steps']} CUDA steps"
                                  f" · {counts['fallback_steps']} CPU fallback steps")
                    else:
                        detail = f"unavailable {probe.get('reason', '')}"
                    print(f"meep gpu {label} probe: {detail}")
                continue
            detail = target.get('device_name', '') if target['available'] else target.get('reason', '')
            status = 'ready' if target['available'] else 'unavailable'
            print(f"{target['solver']} {target['device']}: {status} {detail}")
    return 0
