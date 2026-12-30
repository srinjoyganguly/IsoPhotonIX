"""Copy only explicitly selected application files into release artifacts."""
from html.parser import HTMLParser
from pathlib import Path
import ast
import gzip
import hashlib
import json
import os
import tarfile
import tempfile
import re
import shutil

from setuptools.command.build_py import build_py
from setuptools.command.sdist import sdist

ROOT = Path(__file__).resolve().parent
MODULES = ('__init__ archive_io storage evidence dataset_catalog app benchmarks calibrated_geometry calibrations calibration_phase calibration_performance calibration_fields planar_port_layout calibration_replay capabilities compare3d ade_evidence diffraction_pair causal_layout causal_film material_fit material_comparison material_fit_refinement material_fit_api material_fit_export cavity_loss laser_rates dbr_cavity dbr_study dbr_results film_heat thermo_optic film_results fdfd_project fdfd_geometry fdfd_periodic fdfd_results fdfd_api compact_network resonance resonance_api resonance_io direct_circuit circuit_models component_library geometry_draft process_stack etch_profile etch_api mask_drc gds_exchange gds_worker gds_api jobs '
           'layout_examples layout_grid voxel_material layout_study modal_mesh polarization polarization_export parameter_sweep design_objectives sweep_results basis_convergence basis_math sweep_api sweep_export sweep_replay library_layout mode_benchmarks mode_area strip_area_evidence strip_modes strip_mode_geometry strip_mode_solver strip_mode_results strip_quadrature strip_sweep model passport ports ports3d ports_capabilities ports_probe probe '
           'reproduce reproduction_runtime runtime solver_environment source_snapshot project project_api study_recommendation periodic periodic_scattering slanted_grating electrostatic_model electrostatic_project electrostatic_results electrostatic_solver eme_project eme_engine eme_results beamz_planar beamz_planar_geometry beamz_planar_solver beamz_planar_results scalar_wave scalar_wave_model scalar_wave_solver scalar_wave_results pupil_aberration slab_modes slab_mode_theory slab_mode_results periodic_project periodic_results propagation routing sparameters spectra study_queue study3d taper_geometry '
           'taper_refinement taper_study taper_ports taper_port_geometry thin_film volume worker').split()
ADAPTERS = ('fdtdx_adapter fdtdx3d_adapter fdtdx_ports_adapter fdtdx_ports3d_adapter fdtdx_taper fdtdx_layout fdtdx_dispersive_layout '
            'meep_causal_film meep_adapter meep3d_adapter meep_ports_adapter meep_ports3d_adapter meep_taper meep_layout').split()
FILES = ('docs/datasets/manifest.json', 'docs/licenses/REFRACTIVEINDEX-CC0-1.0.txt', 'docs/licenses/GDSTK-BSL-1.0.txt', 'docs/licenses/KLAYOUT-GPL-3.0.txt', 'examples/process-mask-project.json', 'examples/measured-gap-network.json', 'examples/measured-ring-powers.json', 'LICENSE', 'CREDITS.md', 'frontend/THIRD_PARTY_NOTICES.txt', 'frontend/dist/index.html',
         'docs/licenses/FDTDX-MIT.txt','docs/licenses/MEEP-GPL-2.0.txt', 'docs/licenses/MPB-GPL-2.0.txt', 'docs/licenses/BEAMZ-APACHE-2.0.txt',
         'docs/verification/v014-ring-wall-stability.json','docs/verification/v014-ring-meshes.json',
         'docs/verification/ring-substructure-native-audit.json.gz',
         'docs/verification/finite-fiber-compact-meep.json.gz',
         'docs/verification/guide-sheet-final-cycles.json.gz',
         'scripts/reciprocal_ring_wall.py','scripts/run_reciprocal_ring3d.py',
         'environment-meep.yml', 'environment-meep-linux-64.lock', 'requirements-meep-cuda.txt',
         'environment-fdtdx-cpu-linux-64.lock', 'environment-fdtdx-cuda12-linux-64.lock', 'environment-beamz-cpu-linux-64.lock', 'requirements-api.txt', 'scripts/run_simulation.py', 'scripts/benchmark_component_references.py', 'scripts/benchmark_passive_cavity.py', 'scripts/benchmark_beamz_reference.py',
         'docs/verification/v014-grating-meshes.json','docs/verification/v014-gpu-performance.json.gz','docs/verification/v014-gpu-performance.csv.gz','docs/verification/v012-calibrated-index.json','docs/verification/v011-calibrated-index.json.gz', 'scripts/calibrate_multiport.py', 'scripts/calibrate_fdtdx_multiport.py',
         'scripts/grating_mirror.py','scripts/grating_cuda_identity.py','scripts/grating_emission.py','scripts/lumerical_grating3d.py', 'scripts/grating_angular_spectrum.py', 'docs/verification/v012-grating-commercial-references.json','docs/verification/v012-grating-memory-budget.json',
         'docs/verification/v013-grating-dense-reference.json','docs/verification/v013-grating-dense-memory.json',
         'scripts/gpu_timing.py','scripts/phase_polygon_material.py','scripts/ring_wall_tensor.py','scripts/ring_stage_provenance.py', 'scripts/measure_loaded_ring_losses.py', 'scripts/calibrate_loaded_ring3d.py', 'scripts/calibrate_finite_grating.py', 'scripts/calibrate_planar_tm.py', 'scripts/calibrate_layout_ports.py', 'scripts/calibrate_layout_ports3d.py',
         'scripts/ring_ade_stage.py','scripts/ring_palik_dispersion.py','docs/verification/v013-ring-project-audit.json',
         'scripts/calibrate_multimode.py', 'scripts/calibrate_ring.py', 'scripts/calibrate_grating.py', 'scripts/calibration_checkpoint.py',
         'docs/verification/v010-passive-cavity.json', 'docs/verification/v010-beamz-cpu.json', 'docs/verification/v010-beamz-gpu.json',
         'requirements-fdtdx.txt', 'requirements-fdtdx-cuda.txt', 'docs/verification/public-mode-benchmarks.json',
         'docs/verification/public-component-comparisons.json', 'docs/verification/v09-family-fields.json', 'examples/finite-waveguide-3d.json', 'examples/ports-gap.json', 'examples/ports-straight.json',
         'examples/ports3d-gap.json', 'examples/ports3d-straight.json', 'examples/slab-waveguide.json')



FILES += tuple('docs/verification/'+name+'.json' for name in
               ('strip-observation-grid','strip-observation-grid-protocol','strip-interface-observation',
                'strip-interface-observation-protocol','vector-eme-third-meep-straight-500-r32',
                'vector-eme-radiation-completeness','vector-eme-radiation-completeness-protocol',
                'vector-eme-junction-lower-bound','vector-eme-junction-lower-bound-protocol'))
FILES += tuple('examples/weak-guided-port/'+name for name in
               ('open-r24.json','recovered-r20.json','numerical-sources.json.gz','replay.py','replay.ipynb'))
FILES += tuple('examples/hierarchical-coupler/'+name for name in
               ('lead-model.json','lead-source-sha256.json','replay-lead.py','compare-lead.py','review-terminal-phase.py'))
FILES += ('docs/verification/hierarchy-straight-referenced.json','docs/verification/hierarchy-straight-referenced-protocol.json',
          'docs/verification/hierarchy-travelling-phase.json', 'docs/verification/hierarchy-travelling-phase-protocol.json',
          'docs/verification/vector-eme-matched-third-r32.json','docs/verification/vector-eme-matched-third-r32-protocol.json',
          'docs/verification/vector-eme-third-meep-straight-460-r32.json',
          'docs/verification/vector-eme-third-meep-step-r32.json',
          'docs/verification/hierarchy-longitudinal-yee.json','docs/verification/hierarchy-longitudinal-yee-protocol.json',
          'scripts/measure_circuit_lead_phase.py','scripts/qualify_circuit_lead_phase.py',
          'scripts/measure_circuit_bloch.py','scripts/review_circuit_bloch.py','examples/hierarchical-coupler/replay-bloch.py',
          'scripts/review_circuit_bloch_vertical.py','docs/verification/circuit-bloch-vertical-protocol.json',
          'docs/verification/circuit-bloch-vertical-comparison.json','docs/verification/circuit-bloch-vertical-native.json.gz',
          'docs/verification/circuit-bloch-cell-protocol.json','docs/verification/circuit-bloch-homogeneous-holdout.json',
          'docs/verification/circuit-bloch-comparison.json','docs/verification/circuit-bloch-native-frequencies.json.gz',
          'scripts/check_lossy_mode_cluster.py','docs/verification/silicon-source-fit-protocol.json',
          'docs/verification/silicon-source-fit.json')
FILES += ('examples/ebeam-public/controls.gds', 'examples/ebeam-public/SiEPIC_EBeam_DRC.lydrc',
          'docs/verification/finite-fiber-metric-observations.json')
FILES += tuple('examples/hierarchical-coupler/'+name for name in
               ('design.gds','network-r16.json','placements.json','schematic.json','swapped-schematic.json','direct-em.json'))
FILES += ('docs/verification/material-fit-independent-silicon.json',
          'docs/verification/silicon-midpoints-forecast.json.gz',
          'docs/verification/silicon-transfer-295-protocol.json','docs/verification/silicon-transfer-295.json.gz',
          'docs/verification/silicon-midpoints.json.gz','docs/verification/silicon-midpoints-protocol.json')
FILES += tuple('docs/verification/'+name+'.json' for name in (
    'vector-eme-meep-step-protocol',
    'vector-eme-meep-step',
    'vector-eme-meep-matched-step',
    'vector-eme-continuous-solids',
    'vector-eme-meep-open-protocol',
    'vector-lossy-tidy-protocol',
    'vector-lossy-tidy',
    'vector-lossy-tidy-tracking-protocol',
    'vector-lossy-shared-tensor-protocol',
    'vector-lossy-shared-tensor',
    'vector-eme-meep-matched-native-flux',
    'vector-eme-meep-open-step',
    'vector-lossy-shared-tensor-refinement-protocol',
    'vector-lossy-shared-tensor-refinement',
    'vector-lossy-parity-protocol'))
FILES += ('scripts/run_placed_mask.py','scripts/measure_hierarchy_field.py','scripts/project_hierarchy_native_fields.py')
FILES += ('docs/verification/hierarchical-mask-plane.json.gz','docs/verification/hierarchical-four-port.json','docs/verification/vector-periodic-cell.json','docs/verification/finite-fiber-field-crops.json','docs/verification/measured-die-corners.json','docs/verification/vector-periodic-cell-protocol.json',
          'docs/verification/multiport-layout-interchange.json')
FILES += ('docs/verification/ring-workbench-measurements.json','docs/verification/ring-plotted-spectra.json.gz',)
FILES += ('examples/finite-guide-multimode.json','examples/ebeam-optical-mask-rules.json','docs/licenses/SIEPIC-EBEAM-MIT.txt','scripts/grating_residual_depth.py','scripts/grating_tooth_depth.py','docs/verification/finite-fiber-research-routes.json')

FILES += tuple('examples/material-fit/'+name for name in ('silicon-295K.json','green-control.json','jellison-room-temperature.json'))

FILES += tuple('examples/etched-profile/'+name for name in ('recipe.json','process.json','protected-strip.gds'))

FILES += tuple('examples/fabricated-circuit/'+name for name in
               ('template-r16.json','process.json','rules.json','negative-spacing.gds','primitive.gds',
                'spacer.gds','short_pair.gds','long_pair.gds','measured-network.json','direct-two-gap.json'))


FILES += tuple('docs/verification/'+name+'.json' for name in (
    'strip-mode-area','strip-mode-area-protocol','strip-mode-area-refinement',
    'strip-mode-area-refinement-protocol','strip-operator-sampling','strip-area-independent-fem-protocol','strip-area-independent-fem'))


FILES += (
    'docs/verification/hierarchy-port-dispersion.json', 'scripts/qualify_fdtdx_hierarchy.py',
    'scripts/export_metric_grating.py','scripts/rectilinear_grating_replay.py',
    'examples/metric-gratings/compact-40-members.json','examples/metric-gratings/compact-source-1.json.gz',
    'examples/metric-gratings/compact-field.json','examples/metric-gratings/compact-40-export.json',
    'docs/verification/finite-fiber-metric-memory.json','examples/finite-guide-two-band.json',
    'examples/metric-gratings/vendor-source-members.json','examples/metric-gratings/vendor-export-members.json',
    'examples/metric-gratings/compact-source-2.json.gz','examples/metric-gratings/compact-source-3.json.gz',
    'docs/verification/finite-fiber-metric-portable.json','docs/verification/finite-fiber-ansys-curved-area.json',
    'examples/hierarchical-coupler/gpu-acquisition-sources.json.gz', 'docs/verification/hierarchy-fdtdx-ports-r16.json',
    'docs/verification/hierarchy-fdtdx-ports-r20.json', 'docs/verification/hierarchy-fdtdx-refinement.json',
    'docs/verification/hierarchy-port-flux-r20.json','docs/verification/hierarchy-fdtdx-refinement-replay.json',
    'docs/verification/vector-eme-third-meep-source-460.json','docs/verification/vector-eme-third-meep-source-500.json',
    'docs/verification/vector-eme-third-meep-source-refinement.json','docs/verification/vector-eme-third-meep-source-refinement-protocol.json',
    'docs/verification/vector-eme-third-meep-straight-500.json','docs/verification/vector-eme-third-meep-source-protocol.json','docs/verification/vector-eme-recovered-package-replay.json','docs/verification/vector-eme-open-port-browser.json',
    'docs/verification/vector-eme-open-radiation-basis.json','docs/verification/vector-eme-open-radiation-basis-protocol.json',
    'scripts/refine_fdtdx_hierarchy.py', 'docs/verification/hierarchy-fdtdx-replay.json',
    'docs/verification/hierarchy-fdtdx-protocol.json', 'docs/verification/hierarchy-fdtdx-preflight.json',
    'docs/verification/hierarchy-fdtdx-gpu.json', 'docs/verification/hierarchy-fdtdx-refinement-protocol.json',
    'docs/verification/vector-lossy-parity.json', 'docs/verification/vector-lossy-tidy-tracking.json',
    'docs/verification/vector-eme-near-cutoff-window-protocol.json','docs/verification/vector-eme-near-cutoff-window.json',
    'docs/verification/vector-eme-open-port-identity-protocol.json','docs/verification/vector-eme-open-port-identity.json',
    'docs/verification/vector-eme-third-tidy-protocol.json','docs/verification/vector-eme-third-tidy.json',
    'docs/verification/vector-lossy-default-refinement.json', 'docs/verification/vector-lossy-default-refinement-protocol.json',
    'docs/verification/hierarchy-port-flux-protocol.json', 'docs/verification/hierarchy-port-flux-r16.json',
    'docs/verification/hierarchy-relative-port-phase-protocol.json',
    'docs/verification/silicon-experimental-uncertainty-protocol.json',
    'docs/verification/silicon-experimental-uncertainty.json',
)


class FrontendAssets(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = set()

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag == 'script' and 'src' in values:
            reference = values['src']
        elif tag == 'link' and values.get('rel') in ('stylesheet', 'modulepreload'):
            reference = values['href']
        else:
            return
        if not re.fullmatch(r'/assets/[\w-]+\.(?:js|css)', reference, flags=re.ASCII):
            raise ValueError(f'Unexpected asset in the compiled interface: {reference!r}')
        self.paths.add('frontend/dist' + reference)


def frontend_files(dist):
    """Follow Vite static and lazy imports to package only the live asset graph."""
    index = dist / 'index.html'
    manifest_path = dist / '.vite/manifest.json'
    if not index.is_file() or not manifest_path.is_file():
        raise RuntimeError('Build the interface with pnpm run build in frontend before packaging.')
    html = FrontendAssets()
    html.feed(index.read_text())
    manifest = json.loads(manifest_path.read_bytes())
    pending = [key for key, node in manifest.items() if node.get('isEntry')]
    if not pending:
        raise ValueError('The UI build manifest has no entry point.')
    visited, selected = set(), set()
    while pending:
        key = pending.pop()
        if key in visited:
            continue
        visited.add(key)
        node = manifest[key]
        for name in [node['file'], *node.get('css', []), *node.get('assets', [])]:
            if not re.fullmatch(r'assets/[\w-]+\.(?:css|js|png|svg|webp|woff2)', name, flags=re.ASCII):
                raise ValueError(f'Unexpected bundled asset: {name!r}')
            selected.add('frontend/dist/' + name)
        pending.extend(node.get('imports', []))
        pending.extend(node.get('dynamicImports', []))
    if not html.paths or not html.paths.issubset(selected):
        raise ValueError('The HTML references assets outside its build manifest.')
    return selected | {'frontend/dist/.vite/manifest.json'}


def build_fingerprint(root, names):
    checksum = hashlib.sha256()
    for name in sorted(names):
        path = root/name
        if not path.is_file() or path.resolve() != path:
            raise ValueError('Missing or indirect Studio build input: '+name)
        content = hashlib.sha256(path.read_bytes()).hexdigest()
        checksum.update((name+'\0'+content+'\n').encode())
    return {'files':len(names), 'sha256':checksum.hexdigest()}


def verify_frontend_identity(root, assets, admitted):
    root = root.resolve()
    source = root/'frontend'
    files = [p.relative_to(source).as_posix() for p in (source/'src').rglob('*') if p.is_file()]
    files.extend(['index.html','package.json','pnpm-lock.yaml','pnpm-workspace.yaml','tsconfig.json','vite.config.ts'])
    if set('frontend/'+n for n in files) - set(admitted):
        raise ValueError('A compiled Studio input is missing from the source distribution allowlist.')
    outputs = {'index.html', *(p.removeprefix('frontend/dist/') for p in assets)}
    path = source/'dist/.vite/build-identity.json'
    if not path.is_file() or path.is_symlink():
        raise ValueError('Rebuild Studio with pnpm run build to record its source and compiled asset identities.')
    actual = json.loads(path.read_bytes())
    expected = dict(schema='isophotonix-studio-build-v1', inputs=build_fingerprint(source,files),
                    outputs=build_fingerprint(source/'dist',outputs))
    if actual != expected:
        raise ValueError('The compiled Studio or its TypeScript inputs changed. Rebuild the interface before packaging.')
    return 'frontend/dist/.vite/build-identity.json'


ADAPTERS += ['meep_guide_ports','guide_point_readout','fdtdx_guide_probes','fdtdx_guide_planes']
MODULES += ('circuit_lead_evidence','public_mask_rules','public_mask_export','ring_refinement_evidence','vendor_grating_sources','metric_grating_api','metric_grating_sources','port_sampling','hierarchy_gpu_evidence','hierarchy_api','hierarchy_export','material_comparison_export','vector_eme_evidence','mask_continuity','guide_experiment','help_guides','calibrated_network','optical_touchstone','layout_lvs','vector_periodic_cell','vector_cell_project','vector_cell_results','open_vector_modes','vector_eme','vector_eme_geometry','vector_eme_project','vector_eme_results')


def runtime_files():
    from backend.help_guides import guide_assets
    assets = frontend_files(ROOT / 'frontend/dist')
    receipt = verify_frontend_identity(ROOT, assets, source_files())
    assets.add(receipt)
    selected = {*FILES, *assets, *guide_assets(), *(f'backend/{m}.py' for m in MODULES),
                *(f'backend/adapters/{m}.py' for m in ADAPTERS)}
    from backend.vendor_grating_sources import observation_files, project_files as vendor_grating_files
    selected.update(vendor_grating_files(ROOT))
    selected.update(observation_files(ROOT))
    from backend.vector_eme_evidence import OPTIONAL, PACKED_MEASUREMENTS, RECORDS
    for key, stem in RECORDS.items():
        record = stem + '.json'
        name = 'docs/verification/' + record
        if record in PACKED_MEASUREMENTS:
            name += '.gz'
        if key not in OPTIONAL or (ROOT / name).is_file():
            selected.add(name)
    # The standalone worker can dynamically dispatch any adapter. Its complete
    # numerical import closure must be available even in the lightest wheel.
    from backend.source_snapshot import source_files as numerical_sources
    missing={name.removeprefix('source/') for name in numerical_sources(ROOT)}-selected
    if missing:
        raise ValueError('Required numerical worker source missing from the package: '+', '.join(sorted(missing)))
    for row in json.loads((ROOT/'docs/verification/v014-ring-meshes.json').read_bytes())['qualified']:
        if row['geometry'] not in ('lumerical','tidy3d'):
            raise ValueError('Unexpected reciprocal ring geometry.')
        selected.add(f"docs/verification/v014-ring-memory-{row['geometry']}-r24-reciprocal.json")
    fiber_routes=json.loads((ROOT/'docs/verification/finite-fiber-research-routes.json').read_text())['routes']
    for route in fiber_routes:
        for filename in (route.get('memory_profile'),route.get('proof')):
            if filename:
                if not re.fullmatch(r'[a-zA-Z0-9_-]+[.]json',filename):raise ValueError('Invalid fiber verification filename.')
                selected.add('docs/verification/'+filename)
    grating_routes=json.loads((ROOT/'docs/verification/v014-grating-meshes.json').read_text())['qualified']
    for route in grating_routes:
        if route['resolution'] >= 16:
            mirror='-mirror' if route['domain']=='mirror-y' else ''
            selected.add(f"docs/verification/v014-grating-memory-{route['geometry']}{mirror}-r{route['resolution']}.json")
    spatial=json.loads((ROOT/'docs/verification/v012-calibrated-index.json').read_text())
    from backend.calibration_phase import PACKED_PHASE
    for group in spatial.values():
        for study in group.get('phase_studies',[]):
            name=study['receipt']
            if not re.fullmatch(r'v014-(?:ring|grating)-phase[-a-z0-9]*[.]json',name):
                raise ValueError('Invalid phase report filename.')
            selected.add('docs/verification/'+name+('.gz' if name in PACKED_PHASE else ''))
    for case in ('coupler','splitter'):
        for name in (f'v012-{case}-phase.json',f'v014-{case}-polygon-phase.json'):
            phase_file='docs/verification/'+name
            if (ROOT / phase_file).is_file():
                selected.add(phase_file)
    for name in sorted(selected):
        source = ROOT / name
        if not source.is_file() or source.resolve() != source:
            raise RuntimeError(f'Missing regular release input: {name}')
        yield name


def copy_payload(destination):
    from backend.evidence import SPATIAL_INDEX, compact_index
    for name in runtime_files():
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if name == 'docs/verification/' + SPATIAL_INDEX:
            target.write_bytes(compact_index((ROOT / name).read_bytes()))
        else:
            shutil.copyfile(ROOT / name, target)


def source_files():
    """Human-reviewed source inputs shared by wheels and source distributions."""
    manifest=ROOT/'packaging/source-files.txt'
    paths=manifest.read_text().splitlines()
    if sorted(set(paths))!=paths or 'packaging/source-files.txt' not in paths:
        raise ValueError('The packaging source list must be sorted, unique and self-contained.')
    for name in paths:
        path=Path(name)
        if path.is_absolute() or '..' in path.parts or path.as_posix()!=name or not name:
            raise ValueError(f'Invalid package source path: {name}')
        source=ROOT/path
        if source.resolve()!=source or not source.is_file():
            raise ValueError(f'Missing or irregular package source: {name}')
    allowed=set(paths)
    for name in paths:
        if not name.startswith('src/isophotonix/') or not name.endswith('.py'):
            continue
        tree=ast.parse((ROOT/name).read_bytes(),filename=name)
        for node in ast.walk(tree):
            if isinstance(node,ast.ImportFrom) and node.level==1:
                siblings=[node.module.split('.')[0]] if node.module else [entry.name for entry in node.names]
                for sibling in siblings:
                    dep='src/isophotonix/'+sibling+'.py'
                    if (ROOT/dep).is_file() and dep not in allowed:
                        raise ValueError(f'{name} imports {dep}; review it for packaging/source-files.txt.')
            if isinstance(node,ast.Import):
                imports=[entry.name for entry in node.names]
            elif isinstance(node,ast.ImportFrom) and not node.level and node.module:
                imports=[node.module] if '.' in node.module else [node.module+'.'+entry.name for entry in node.names]
            else:
                imports=[]
            for module in imports:
                parts=module.split('.')
                if len(parts)==2 and parts[0]=='backend' and (ROOT/'backend'/(parts[1]+'.py')).is_file() and parts[1] not in MODULES:
                    raise ValueError(f'{name} imports {module}; review the backend runtime module list.')
    return paths


class ApplicationBuild(build_py):
    def find_package_modules(self, package, package_dir):
        admitted=set(source_files())
        return [row for row in super().find_package_modules(package,package_dir)
                if (Path(row[2]).resolve().relative_to(ROOT).as_posix() in admitted)]

    def run(self):
        # Remove the previous distribution's modules and payload on incremental
        # builds. The compatibility package contains only its namespace shim.
        legacy = Path(self.build_lib) / 'photonics_workbench'
        if legacy.is_dir() and legacy.resolve() != ROOT / 'src/photonics_workbench':
            shutil.rmtree(legacy)
        sdk=Path(self.build_lib)/'isophotonix'
        if sdk.resolve()==ROOT/'src/isophotonix':
            raise ValueError('Use a build directory separate from SDK sources.')
        modules={Path(name).name for name in source_files() if name.startswith('src/isophotonix/')}
        if sdk.is_dir() and any(p.name not in modules|{'_app','__pycache__'} or p.is_symlink() for p in sdk.iterdir()):
            raise ValueError('Unexpected files in a previous wheel build. Select a new empty build directory.')
        super().run()
        destination = Path(self.build_lib) / 'isophotonix/_app'
        # Remove stale hashed bundles from previous builds in this build area.
        if destination.exists():
            shutil.rmtree(destination)
        copy_payload(destination)


class ApplicationSdist(sdist):
    """Stage only reviewed inputs; never sweep local tests, run data or private files."""
    def make_release_tree(self, base_dir, files):
        destination=Path(base_dir)
        destination.mkdir()
        for name in source_files():
            target=destination/name
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/name,target)
        copy_payload(destination)
        from scripts.check_benchmark_manifest import include_sdist_evidence
        include_sdist_evidence(ROOT, destination)
        # Validate the staged tree itself. A tracked guide can gain a local link
        # after the reviewed source allowlist was last updated.
        from scripts.check_sdist_contents import audit_tree
        audit_tree(destination)
        self.distribution.metadata.write_pkg_info(base_dir)

    def make_distribution(self):
        destination=Path(self.dist_dir).resolve()
        destination.mkdir(parents=True,exist_ok=True)
        base=self.distribution.get_fullname()
        epoch=int(os.environ.get('SOURCE_DATE_EPOCH','315532800'))
        if not 0<=epoch<=2**32-1:
            raise ValueError('SOURCE_DATE_EPOCH is outside the range supported by gzip.')
        self.archive_files=[]
        with tempfile.TemporaryDirectory(prefix='isophotonix-sdist-') as scratch:
            stage=Path(scratch)/base
            self.make_release_tree(stage,())
            for fmt in self.formats:
                if fmt=='gztar':
                    path=destination/(base+'.tar.gz')
                    # Deterministic gzip header, ordered regular files and stable
                    # archive metadata, independent of host identity and checkout timestamps.
                    tmp=Path(scratch)/(base+'.tar.gz')
                    with tmp.open('wb') as stream, gzip.GzipFile(filename='',fileobj=stream,mode='wb',mtime=epoch) as compressed:
                        with tarfile.open(mode='w',fileobj=compressed,format=tarfile.PAX_FORMAT) as archive:
                            for item in [stage,*sorted(stage.rglob('*'))]:
                                info=tarfile.TarInfo(item.relative_to(stage.parent).as_posix())
                                info.mtime=epoch
                                if item.is_dir():
                                    info.type=tarfile.DIRTYPE
                                    info.mode=0o755
                                    archive.addfile(info)
                                else:
                                    info.mode=0o644
                                    info.size=item.stat().st_size
                                    with item.open('rb') as content:
                                        archive.addfile(info,content)
                    self.copy_file(str(tmp),str(path))
                else:
                    path=Path(self.make_archive(str(destination/base),fmt,root_dir=str(stage.parent),base_dir=base))
                self.archive_files.append(str(path))
                self.distribution.dist_files.append(('sdist','',str(path)))
