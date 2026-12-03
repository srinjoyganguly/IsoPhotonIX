"""Stream a size-bounded collection of portable cases, storing each unique file once."""
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryFile
from zipfile import ZipFile, ZIP_DEFLATED

from .archive_io import open_artifact
from .sweep_replay import check_case_inputs, check_plan_identity
from .passport import build_passport
from .reproduce import _cell, _notebook, study_bundle


def sweep_archive(directory, rows, target, *, basis_criteria=None):
    budget = 2 * 1024**3
    sizes = {}
    total = 0
    cases = []
    first = rows[0][1]
    strip_cases=[]
    is_strip=rows[0][0]['config']['study_type']=='strip-vector-modes'
    if len(rows)!=first['count']:
        raise ValueError('A measured export requires all registered sweep cases.')
    check_plan_identity(first['plan_sha256'],rows[0][0]['project']['study_id'],first['axes'],
                        first.get('sampling',{'kind':'cartesian'}),[ticket for _,ticket in rows])
    with ZipFile(target, 'w', compression=ZIP_DEFLATED, compresslevel=5) as bundle:
        for job, ticket in rows:
            path = directory/job['id']
            with open_artifact(path/'project.json') as inp:
                project = inp.read()
            check_case_inputs(first['axes'],ticket,json.loads(project),job['config'],job['project'])
            _, manifest = build_passport(job, path)
            if is_strip:
                from .strip_mode_results import read_fields
                from .strip_sweep import measurement
                with open_artifact(path/'metadata.json') as inp:meta=json.load(inp)
                read_fields(path,job['config'],meta)
                strip_cases.append({'index':ticket['index'],'coordinates':ticket['coordinates'],
                                    'mode':measurement(job['config'],meta)})
            files = {}
            with TemporaryFile() as single:
                study_bundle(job['config'], path, project_snapshot=(project, job['project']),
                             target=single, reference_records=manifest['files'])
                single.seek(0)
                with ZipFile(single) as archive:
                    for member in archive.infolist():
                        if member.filename in files or member.file_size > budget:
                            raise ValueError('A native numerical export exceeds the supported sweep archive limits.')
                        with archive.open(member) as inp:
                            checksum = hashlib.file_digest(inp, 'sha256').hexdigest()
                        if checksum not in sizes:
                            total += member.file_size
                            if total > budget:
                                raise ValueError('The sweep exceeds 2 GiB of unique data. Export individual cases.')
                            sizes[checksum] = member.file_size
                            with archive.open(member) as inp, bundle.open('objects/'+checksum, 'w', force_zip64=True) as out:
                                shutil.copyfileobj(inp, out, 1024*1024)
                        files[member.filename] = checksum
            case = {k: ticket[k] for k in ('index','coordinates','config_sha256','project_sha256')}
            cases.append({**case, 'job_id': job['id'], 'files': files})
        document = {'schema': 'isophotonix-standalone-sweep-v1', 'plan_sha256': first['plan_sha256'],
                    'axes': first['axes'], 'sampling': first.get('sampling',{'kind':'cartesian'}), 'cases': cases, 'unique_uncompressed_bytes': total,
                    'unique_files': len(sizes)}
        extra_cells = []
        if is_strip:
            from .strip_sweep import mesh_report
            kernel=Path(__file__).with_name('strip_sweep.py').read_bytes()
            report={'cases':strip_cases,'mesh_comparison':mesh_report(strip_cases,document['sampling'].get('strip_mesh_limits'),True)}
            payload=json.dumps(report,indent=2,allow_nan=False).encode()
            document['strip_modes']={'evidence_sha256':hashlib.sha256(payload).hexdigest(),
                                     'analysis_sha256':hashlib.sha256(kernel).hexdigest()}
            bundle.writestr('recorded-strip-modes.json',payload)
            bundle.writestr('workbench_strip_sweep.py',kernel)
        if basis_criteria is not None:
            from .basis_convergence import analyze_rows
            evidence = analyze_rows(directory, rows, first['request_id'], basis_criteria)
            kernel = Path(__file__).with_name('basis_math.py').read_bytes()
            payload = json.dumps(evidence, indent=2, allow_nan=False).encode()
            document['basis_convergence'] = {'criteria':evidence['criteria'],
                                            'evidence_sha256':hashlib.sha256(payload).hexdigest(),
                                            'analysis_sha256':hashlib.sha256(kernel).hexdigest()}
            bundle.writestr('recorded-basis-convergence.json', payload)
            bundle.writestr('workbench_basis_math.py', kernel)
            extra_cells = [_cell('markdown','## Basis convergence\nCompare adjacent signed diffraction channels over the full recorded wavelength grid. The limits and original decision accompany this notebook.', 'basis-intro'),
                           _cell('code','refinement = json.loads(Path("notebook-output/basis-convergence.json").read_bytes())\n(refinement["status"], refinement["recommended_half_orders"], refinement["pairs"])', 'basis-report')]
        bundle.writestr('sweep.json', json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
        bundle.writestr('sweep.py', Path(__file__).with_name('sweep_replay.py').read_bytes())
        bundle.writestr('sweep.ipynb', _notebook([
            _cell('markdown', '# Reproduce a physical parameter sweep\nRun each measured design using its recorded source, geometry, solver and execution target. Select case indices below to run a subset. Each restored folder also includes the original editable study notebook.', 'intro'),
            _cell('code', 'import json\nfrom pathlib import Path\nfrom sweep import run\nmanifest = json.loads(Path("sweep.json").read_text())\n[(c["index"], c["coordinates"]) for c in manifest["cases"]]', 'cases'),
            _cell('code', 'summary = run("notebook-output")\n[(c["index"], c["coordinates"], c["reproduction"]) for c in summary]', 'run'),
            (_cell('code','from sweep import plot_strip_modes\nreport = json.loads(Path("notebook-output/strip-modes.json").read_bytes())\nprint(report["mesh_comparison"])\ndisplay(plot_strip_modes(report))','plot') if is_strip else _cell('code', 'from sweep import plot_power\n# Select another propagating order or port coefficient here.\nfigure = plot_power(\"notebook-output\", order=0, parameter=\"S21\")\nif figure is not None:\n    display(figure)', 'plot')), *extra_cells]))
        bundle.writestr('README.md', '# Reproduce this sweep\n\nExtract this ZIP into a new directory. Use Python 3.11 with the original local solver environments and the controller dependencies named in the per-case requirements. Run `python sweep.py --restore-only --output inputs` to access those requirements, executable studies, notebooks and reference arrays. Each case README describes how to select its solver interpreter. Run `python sweep.py --output computed` from the extracted directory, or open `sweep.ipynb` in the same environment. Use `--case 0` to rerun one case. Each destination must be new. The manifest binds geometry coordinates to checksummed inputs and source.\n')
