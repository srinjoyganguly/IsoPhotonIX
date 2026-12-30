from uuid import UUID
import io
import gzip
import json
import tomllib
from importlib.metadata import version as installed_version
import zipfile
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Literal
from urllib.parse import urlsplit

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse, Response
from .storage import artifact, usage
from .archive_io import copy_artifact, open_artifact
from fastapi.staticfiles import StaticFiles

from .calibration_phase import phase_bytes, registered_csv
from .calibration_performance import stage_rows, timing_csv
from .calibration_fields import field_plane
from .calibrations import CASES, RING_MESHES, grating_meshes, reciprocal_ring_meshes, calibration_routes, Calibration, design_archive, result_zip
from .capabilities import capabilities
from .jobs import JobManager
from .model import WaveguideConfig
from .passport import FramesUnavailable, build_passport, passport_html, stored_frames
from .runtime import ROOT
from .slanted_grating import SlantedGrating
from .study3d import Waveguide3DConfig, example3d, parse_study
from .layout_study import LayoutStudy, example_layout
from . import project_api
from .propagation import compare_propagation, propagation_csv
from .project import ID as ProjectId, snapshot as project_snapshot
from .taper_ports import TaperPortStudy, example_taper_ports
from .taper_study import TaperStudy, example_taper
from .volume import stored_volume, volume_info, volume_slice
from .compare3d import compare_runs
from .benchmarks import benchmark_report, component_benchmark_report
from .ports import PortStudy, example_ports
from .ports_capabilities import port_capabilities
from .spectra import stored_spectrum, spectrum_response, spectrum_csv
from .ports3d import ModalPortStudy, example_ports3d
from .sparameters import stored_sparameters, sparameters_response, sparameters_csv
from pydantic import BaseModel, ConfigDict, Field, ValidationError

manager = JobManager(defer_recovery=True)


@asynccontextmanager
async def lifespan(app):
    if isinstance(manager, JobManager):
        manager.start()
    try:
        yield
    finally:
        manager.shutdown()


def product_version():
    # A checkout can be newer than its installed launcher. A wheel carries its version in distribution metadata.
    descriptor = Path(__file__).resolve().parents[1]/"pyproject.toml"
    if descriptor.is_file():
        with descriptor.open("rb") as stream:
            project = tomllib.load(stream).get("project", {})
        if project.get("name", "").casefold() == "isophotonix" and project.get("version"):
            return project["version"]
    return installed_version("IsoPhotonIX")


app = FastAPI(title="IsoPhotonIX", version=product_version(), lifespan=lifespan)

from .gds_api import router as gds_router
app.include_router(gds_router)
from .hierarchy_api import router as hierarchy_router
app.include_router(hierarchy_router)
from .etch_api import router as etch_profile_router
app.include_router(etch_profile_router)
app.include_router(project_api.router)
from .help_guides import guide_router
app.include_router(guide_router())
from .material_fit_api import router as material_fit_router
app.include_router(material_fit_router)
from .metric_grating_api import router as metric_grating_router
app.include_router(metric_grating_router)

@app.middleware("http")
async def local_browser_only(request: Request, call_next):
    # Local service: no remote origin may launch jobs on the user's machine.
    host = request.url.hostname
    if host not in ("localhost", "127.0.0.1", "::1", "testserver"):
        return JSONResponse({"detail": "Use this local app through localhost."}, status_code=403)
    origin = request.headers.get("origin")
    if origin and urlsplit(origin).hostname not in ("localhost", "127.0.0.1", "::1"):
        return JSONResponse({"detail": "Remote browser origins are not allowed."}, status_code=403)
    return await call_next(request)


@app.post("/api/analysis/propagation")
async def propagation_analysis(request: Request, format: Literal['json', 'csv'] = 'json'):
    document = await project_api.read_document(request, 'Propagation')
    try:
        report = await run_in_threadpool(compare_propagation, document)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if format == 'csv':
        content = await run_in_threadpool(propagation_csv, report)
        return Response(content, media_type='text/csv', headers={
            'Content-Disposition': 'attachment; filename="propagation-comparison.csv"'})
    return report


@app.get("/api/health")
def health():
    return {"status": "ok", "version": app.version, "compute": "local"}


class LibraryPlacement(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, allow_inf_nan=False)
    x: float = Field(0, ge=-500, le=500)
    y: float = Field(0, ge=-500, le=500)
    z: float = Field(0, ge=-500, le=500)
    rotation_deg: float = Field(0, ge=-360, le=360)


class LibraryBuild(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, allow_inf_nan=False)
    component_id: str = Field(min_length=1, max_length=80)
    parameters: dict[str, float] = Field(default_factory=dict, max_length=64)
    placement: LibraryPlacement = Field(default_factory=LibraryPlacement)
    material_id: str = Field('generic-core', min_length=1, max_length=80)
    material: dict | None = None


class LibraryPlace(LibraryBuild):
    geometry: dict
    replace_component_id: str | None = Field(None, min_length=1, max_length=80)
    fit_domain: bool = False


@app.get('/api/library')
def library_catalog():
    from .component_library import get_catalog
    return get_catalog()


@app.post('/api/library/build')
def library_build(request: LibraryBuild):
    from .library_layout import build_design
    try:
        return build_design(**request.model_dump())
    except (ValueError, TypeError, KeyError) as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post('/api/library/place')
def library_place(request: LibraryPlace):
    from .library_layout import place_component
    if request.material is not None:
        raise HTTPException(422, 'Save a custom material in the design before placing a component with it.')
    try:
        return place_component(**request.model_dump(exclude={'material'}, exclude_unset=True))
    except (ValueError, TypeError, KeyError) as exc:
        raise HTTPException(422, str(exc)) from exc


class PortAlignment(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    geometry: dict
    moving_component: str = Field(min_length=1, max_length=80)
    moving_port: str = Field(min_length=1, max_length=80)
    fixed_component: str = Field(min_length=1, max_length=80)
    fixed_port: str = Field(min_length=1, max_length=80)
    fit_domain: bool = False


class PortRoute(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    geometry: dict
    moving_component: str = Field(min_length=1, max_length=80)
    moving_port: str = Field(min_length=1, max_length=80)
    fixed_component: str = Field(min_length=1, max_length=80)
    fixed_port: str = Field(min_length=1, max_length=80)
    min_radius_um: float = Field(default=2., gt=0, le=1000, allow_inf_nan=False)


@app.post('/api/library/route')
def library_route(request: PortRoute):
    from .routing import route_ports
    try:
        return route_ports(**request.model_dump())
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post('/api/library/align')
def library_align(request: PortAlignment):
    from .library_layout import align_ports
    try:
        return {'geometry': align_ports(**request.model_dump())}
    except (ValueError, TypeError, KeyError) as exc:
        raise HTTPException(422, str(exc)) from exc


class PortConnection(PortAlignment):
    align: bool = False


class CircuitDesign(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)
    geometry: dict


class PortDisconnection(CircuitDesign):
    connection_id: str=Field(min_length=1,max_length=80)


@app.post('/api/library/connect')
def library_connect(request: PortConnection):
    from .library_layout import connect_ports
    try:
        return connect_ports(**request.model_dump())
    except ValueError as exc:
        raise HTTPException(422,str(exc)) from exc


@app.post('/api/library/disconnect')
def library_disconnect(request: PortDisconnection):
    from .library_layout import disconnect_ports
    try:
        return {'geometry':disconnect_ports(**request.model_dump())}
    except ValueError as exc:
        raise HTTPException(422,str(exc)) from exc


@app.post('/api/library/connections')
def library_connections(request: CircuitDesign):
    from .library_layout import connection_status
    try:
        return {'connections':connection_status(request.geometry)}
    except ValueError as exc:
        raise HTTPException(422,str(exc)) from exc


@app.post('/api/materials/film')
def material_film(config: dict):
    from .thin_film import film_spectrum
    try:
        return film_spectrum(config)
    except (ValueError, ArithmeticError) as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post('/api/materials/film/export')
def export_material_film(config: dict):
    from .thin_film import film_export
    try:
        return Response(film_export(config), media_type='application/zip',
                        headers={'Content-Disposition':'attachment; filename="planar-film.zip"'})
    except (ValueError, ArithmeticError) as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post('/api/geometry/validate')
def validate_draft(geometry: dict):
    from .geometry_draft import validate_geometry
    try:
        return {'valid': True, 'geometry': validate_geometry(geometry),
                'simulation_support': 'Design validation does not qualify an electromagnetic study; use an explicitly supported study.'}
    except (ValueError, TypeError, KeyError) as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get('/api/ports3d/example')
def modal_example(kind: str = 'gap'):
    if kind not in ('straight','gap'):
        raise HTTPException(422,'Choose straight or gap.')
    return example_ports3d(kind).model_dump()


@app.get('/api/ports3d/capabilities')
def modal_targets(refresh: bool = False):
    capability = port_capabilities(refresh)
    recommendation = capability.get('recommendation')
    if recommendation:
        recommendation = {**recommendation,'reason':'Meep provides an independent CPU modal-decomposition baseline. FDTDX can evolve the finite-height fields on CPU or NVIDIA GPU; its local mode preparation uses CPU. Review four-stage cost and measured numerical sensitivities.'}
    return {**capability,'recommendation':recommendation,'note':'Local mode preparation and device execution are probed. Each 3D S-matrix requires four measured directional solves; readiness alone is not numerical qualification.'}


@app.post('/api/ports3d/validate')
def validate_modal(config: ModalPortStudy):
    return {'valid':True,'config':config.model_dump(),'estimate':config.estimate(),'layout':config.layout(),'warnings':config.warnings()}


@app.post('/api/ports3d/jobs',status_code=202)
def submit_modal(config: ModalPortStudy):
    return submit_modal_checked(config)


@app.get('/api/taper-ports/example')
def taper_port_example():
    return example_taper_ports().model_dump()


@app.post('/api/taper-ports/validate')
def validate_taper_ports(config: TaperPortStudy):
    return {'valid':True,'config':config.model_dump(),'estimate':config.estimate(),'layout':config.layout(),'warnings':config.warnings()}


@app.post('/api/taper-ports/jobs',status_code=202)
def submit_taper_ports(config: TaperPortStudy):
    return submit_modal_checked(config)


def submit_modal_checked(config):
    target = next((t for t in port_capabilities()['targets'] if t['solver']==config.solver and t['device']==config.device),None)
    if not target or not target['available']:
        raise HTTPException(409,(target or {}).get('reason','Requested modal-study target is unavailable.'))
    try:
        return manager.submit(config.model_dump())
    except RuntimeError as exc:
        raise HTTPException(409,str(exc)) from exc


def code_archive(data,filename):
    return Response(data,media_type='application/zip',headers={'Content-Disposition':f'attachment; filename="{filename}"'})


@app.post('/api/reproduce/study')
def reproduce_study(config: dict):
    from .reproduce import study_bundle
    try:
        if config.get('study_type')=='calibrated-component':
            calibrated=Calibration.model_validate(config)
            return _archive_response(lambda stream: design_archive(calibrated, target=stream),
                                     f'isophotonix-{calibrated.case}-python-notebook.zip', kind='builds')
        study = parse_study(config)
        return code_archive(study_bundle(study.model_dump()),'isophotonix-study-python-notebook.zip')
    except ValidationError as exc:
        raise HTTPException(422,json.loads(exc.json())) from exc
    except (ValueError,TypeError,KeyError) as exc:
        raise HTTPException(422,str(exc)) from exc


@app.post('/api/reproduce/geometry')
def reproduce_geometry(geometry: dict):
    from .reproduce import geometry_bundle
    try:
        return code_archive(geometry_bundle(geometry),'isophotonix-design-python-notebook.zip')
    except (ValueError,TypeError,KeyError) as exc:
        raise HTTPException(422,str(exc)) from exc


@app.get('/api/ports/example')
def port_example(kind: str = 'gap'):
    if kind not in ('straight','gap'):
        raise HTTPException(422,'Choose straight or gap.')
    return example_ports(kind).model_dump()


@app.get('/api/ports/capabilities')
def ports_targets(refresh: bool = False):
    return port_capabilities(refresh)


@app.post('/api/ports/validate')
def validate_ports(config: PortStudy):
    return {'valid':True,'estimate':config.estimate(),'layout':config.layout(),'warnings':config.warnings()}


@app.post('/api/ports/jobs',status_code=202)
def submit_port(config: PortStudy):
    target=next((target for target in port_capabilities()['targets'] if target['solver']==config.solver and target['device']==config.device),None)
    if not target or not target['available']:
        raise HTTPException(409,(target or {}).get('reason','Requested port-study target is unavailable.'))
    try:
        return manager.submit(config.model_dump())
    except RuntimeError as exc:
        raise HTTPException(409,str(exc)) from exc


@app.get("/api/benchmarks")
def public_benchmarks():
    try:
        return benchmark_report()
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise HTTPException(409, "Recorded benchmark evidence is incomplete or invalid. Rerun the local benchmark command.") from exc


@app.get("/api/example")
def example():
    return WaveguideConfig().model_dump()


@app.get("/api/capabilities")
def get_capabilities(refresh: bool = False):
    return capabilities(refresh)


@app.post("/api/validate")
def validate(config: WaveguideConfig):
    return {"valid": True, "estimate": config.estimate(), "warnings": config.warnings()}


@app.get("/api/example3d")
def get_example3d():
    return example3d().model_dump()


@app.get('/api/ports3d/target')
def modal_project_target(solver: Literal['meep', 'fdtdx'], device: Literal['cpu', 'gpu'], refresh: bool = False):
    if solver == 'meep' and device != 'cpu':
        raise HTTPException(422, 'Meep modal decomposition requires CPU.')
    return port_capabilities(refresh, target=(solver, device))['targets'][0]


@app.get('/api/guide/target')
def guide_target(solver: Literal['meep', 'fdtdx'], device: Literal['cpu', 'gpu'], refresh: bool = False):
    from .capabilities import volume_target
    target = capabilities(refresh, target=(solver, device))['targets'][0]
    return volume_target(target) if (solver,device)==("meep","gpu") else target


@app.post("/api/validate3d")
def validate3d(config: Waveguide3DConfig):
    boundaries = "PML on all six faces; finite height along Z"
    if experiment := config.experiment:
        source = {"sources": [s.model_dump(exclude_none=True) for s in experiment.sources]}
        boundaries = f"X PML, Y {experiment.y_boundary.upper()}, Z {experiment.z_boundary.upper()}"
    else:
        source = (config.sheet_source.model_dump() if config.sheet_source else
                  {"component": "Ey", "x_um": -config.geometry.domain.x / 2 + config.pml_um + .5})
        if config.solver == "fdtdx":
            source.setdefault("direction", "+")
        if source.get("mode_band"):
            source["aperture"] = "Full nonabsorbing transverse section"
        else:
            source.update(width_um=config.core.size.y, height_um=config.core.size.z)
    estimate = config.estimate()
    if estimate["minimum_free_mib"]:
        from .study_queue import admission_thresholds
        estimate["queue_free_mib"] = admission_thresholds(config.model_dump(), estimate)
    return {"valid": True, "estimate": estimate, "warnings": config.warnings(),
            "source": source, "boundaries": boundaries}


@app.post("/api/jobs3d", status_code=202)
def create_job3d(config: Waveguide3DConfig):
    return submit_checked(config)


@app.get('/api/taper/example')
def get_taper_example():
    return example_taper().model_dump()


@app.post('/api/taper/validate')
def validate_taper(config: TaperStudy):
    layout = config.layout()
    return {'valid': True, 'estimate': config.estimate(layout), 'warnings': config.warnings(),
            'physical_layout': layout, 'boundaries': 'PML on all six faces',
            'source': {'component': 'Ey', 'x_um': layout['source_x'],
                       'width_um': layout['width_in'], 'height_um': layout['height']}}


@app.post('/api/taper/jobs', status_code=202)
def submit_taper(config: TaperStudy):
    return submit_checked(config)


@app.get('/api/layout/example')
def get_layout_example(family: str | None = None):
    if family is None:
        return example_layout().model_dump()
    from .layout_examples import qualified_layout_example
    try:
        return qualified_layout_example(family).model_dump()
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except (OSError, ValueError, TypeError) as exc:
        raise HTTPException(409, 'The measured field configuration is unavailable or differs from its recorded grid.') from exc


@app.post('/api/layout/validate')
def validate_layout(config: LayoutStudy):
    spec = config.layout()
    return {'valid':True,'estimate':spec,'scene_layout':spec,
            'warnings':['Finite as-drawn structures in homogeneous cladding with six PML faces.',
                'A local Ey point dipole excites all available channels. Interpret the final field in arbitrary source units.',
                'Shapes use a staircase grid. Refine the grid and absorbing boundaries before interpreting quantitative changes.',
                spec['precedence']]}


@app.post('/api/layout/jobs', status_code=202)
def submit_layout(config: LayoutStudy):
    return submit_checked(config)


@app.get('/api/beamz-benchmark')
def beamz_benchmark():
    folder = ROOT / 'docs/verification'
    try:
        rows = {device: json.loads((folder / f'v010-beamz-{device}.json').read_text()) for device in ('cpu', 'gpu')}
        if not all(row['passed'] and len(row['propagation']) == 3 for row in rows.values()):
            raise ValueError('Incomplete BeamZ measurement')
        return rows
    except (OSError, KeyError, ValueError) as exc:
        raise HTTPException(503, 'The measured BeamZ comparison is unavailable.') from exc


@app.get('/api/cavity-benchmark')
def passive_cavity_benchmark():
    try:
        from .evidence import recorded_json
        return recorded_json(ROOT/'docs/verification/v010-passive-cavity.json.gz', 43730,
                             '814f34b046d2a984f03497bb7db9dae44a6cfcbb8d28539d4417bf636bf7e000')
    except (OSError, ValueError) as exc:
        raise HTTPException(503, 'The measured cavity report is unavailable.') from exc


@app.get('/api/component-benchmarks')
def public_component_benchmarks():
    try:
        return component_benchmark_report()
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise HTTPException(409, 'The recorded component comparison is missing or inconsistent.') from exc


class Compare3DRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reference_run_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,80}$")
    candidate_run_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,80}$")


@app.post("/api/compare3d")
def compare3d(config: Compare3DRequest):
    reference = get_job(config.reference_run_id)
    candidate = get_job(config.candidate_run_id)
    try:
        return compare_runs(reference, candidate, manager.directory)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    except (OSError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        raise HTTPException(409, "Saved result files are incomplete; comparison is unavailable.") from exc


@app.post("/api/guide-mesh")
def guide_mesh(config: Compare3DRequest):
    from .guide_mesh import mesh_comparison
    left=get_job(config.reference_run_id)
    right=get_job(config.candidate_run_id)
    try:
        return mesh_comparison(left,right,manager.directory)
    except ValueError as exc:
        raise HTTPException(409,str(exc)) from exc
    except (OSError, KeyError, IndexError, TypeError, zipfile.BadZipFile) as exc:
        raise HTTPException(409,"The run files or solver metadata are incomplete.") from exc


class TaperMeshRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    coarse_run_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,80}$")
    fine_run_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,80}$")


@app.get("/api/taper-ports/mesh-runs")
def taper_mesh_runs():
    with manager.lock:
        return [
            {"id": job["id"], "solver": job["config"]["solver"], "device": job["config"]["device"],
             "resolution": job["config"]["resolution"], "name": job["config"]["geometry"]["name"]}
            for job in reversed(list(manager.jobs.values()))
            if job["status"] == "completed" and job["config"].get("study_type") == "taper-ports-3d"
        ]


@app.post("/api/taper-ports/compare-mesh")
def compare_taper_mesh_runs(config: TaperMeshRequest):
    from .taper_refinement import compare_taper_mesh
    coarse, coarse_output = completed_output(config.coarse_run_id)
    fine, fine_output = completed_output(config.fine_run_id)
    try:
        for job, folder in ((coarse, coarse_output), (fine, fine_output)):
            if job["config"] != json.loads((folder / "config.json").read_text()):
                raise ValueError("The saved configuration differs from its job record.")
        return {"coarse_run_id": coarse["id"], "fine_run_id": fine["id"],
                **compare_taper_mesh(coarse_output, fine_output)}
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    except (OSError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        raise HTTPException(409, "Saved taper results are incomplete. Check both result exports.") from exc


@app.get('/api/calibrations')
def calibrated_presets():
    index = ROOT/'docs/verification/v011-calibrated-index.json'
    from .dataset_catalog import historical_report_bytes
    try:
        original = historical_report_bytes(index)
        receipts = json.loads(original) if original is not None else {}
    except (EOFError, OSError, ValueError) as error:
        raise HTTPException(409, 'The measured component index failed its local integrity check.') from error
    next_index = ROOT/'docs/verification/v012-calibrated-index.json'
    if next_index.is_file():
        from .evidence import gallery_index
        try:
            receipts.update(gallery_index(next_index, manager.directory.parent, physical_axes=True))
        except (ValueError, OSError) as error:
            raise HTTPException(409, 'Spatial reference gallery failed verification. Check the registered local dataset.') from error
    for case in ('coupler','splitter'):
        if case not in receipts:
            continue
        checks=[]
        for name,label in [(f'v012-{case}-phase.json','Electric-field-aligned grid'),
                           (f'v014-{case}-polygon-phase.json','Integrated polygon area')]:
            path=index.parent/name
            if not path.is_file():
                continue
            study=json.loads(path.read_text())
            current=[{**measurement,'launch':study['launch'],'receipt':name,'material_label':label}
                     for measurement in study['measurements']]
            if current and name.startswith('v012-'):
                receipts[case]['phase_check']=current[-1]
            checks.extend(current)
        receipts[case]['phase_checks']=checks
    from .calibrations import grating_research_routes
    grating_options = {name:{domain:{material:grating_meshes(name,domain,material)
                           for material in ('volume-average','direct-yee','residual-depth-only')}
                           for domain in ('full','mirror-y')} for name in ('tidy3d','lumerical')}
    return [{'case':key,'name':title,'scope':scope,'routes':calibration_routes(key), 'evidence':receipts.get(key),
             **({'grating_meshes':grating_options,'research_routes':grating_research_routes()} if key=='grating-3d' else {}),
             **({'ring_meshes':RING_MESHES,'reciprocal_meshes':{g:reciprocal_ring_meshes(g) for g in ('lumerical','tidy3d')}}
                if key=='ring-3d' else {})}
            for key,(title,scope) in CASES.items()]


@app.get('/api/calibrations/ring-refinement')
def ring_refinement_measurements():
    from .ring_refinement_evidence import measured_ring_catalog
    try:
        return measured_ring_catalog(ROOT)
    except (OSError, ValueError) as exc:
        raise HTTPException(409, "The local ring measurement catalog failed verification.") from exc


@app.get('/api/calibrations/ring-refinement/spectrum')
def ring_spectrum_measurements(port: str = 'drop', observable: str = 'power'):
    from .ring_refinement_evidence import measured_ring_spectrum
    if port not in ('reflection', 'through', 'drop', 'add_side') or observable not in ('power', 'phase'):
        raise HTTPException(422, "Select a measured ring port and power or phase.")
    try:
        return measured_ring_spectrum(ROOT, port, observable)
    except (OSError, ValueError) as exc:
        raise HTTPException(409, "The local ring spectrum failed verification.") from exc


@app.get('/api/calibrations/performance')
def calibrated_performance(case: str | None = None):
    ledger = json.loads(gzip.decompress((ROOT/'docs/verification/v014-gpu-performance.json.gz').read_bytes()))
    return [row for row in ledger['rows'] if case is None or case == row['case']]


@app.get('/api/calibrations/performance.csv')
def download_performance(case: str | None = None):
    return Response(timing_csv(calibrated_performance(case)), media_type='text/csv',
                    headers={'Content-Disposition':'attachment; filename="isophotonix-gpu-performance.csv"'})


@app.get('/api/calibrations/phase.csv')
def download_phase(receipt: str):
    import re
    if not re.fullmatch(r'v014-(?:ring|grating)-phase[-a-z0-9]*[.]json',receipt):
        raise HTTPException(404,'Unknown registered phase study.')
    path=ROOT/'docs/verification'/receipt
    try:
        study=json.loads(phase_bytes(path))
    except FileNotFoundError as exc:
        raise HTTPException(404,'Unknown registered phase study.') from exc
    if study.get('component') not in ('ring','grating') or not study.get('native_samples'):
        raise HTTPException(404,'No registered wavelength samples in this report.')
    return Response(registered_csv(study),media_type='text/csv',
                    headers={'Content-Disposition':f'attachment; filename="{path.stem}.csv"'})


@app.get('/api/calibrations/planar-layout-example')
def planar_layout_example():
    from .planar_port_layout import default_planar_port_layout
    return default_planar_port_layout()


@app.post('/api/reproduce/calibration')
def export_calibration_inputs(config: Calibration):
    return _archive_response(lambda stream: design_archive(config, target=stream),
                                     f'isophotonix-{config.case}-python-notebook.zip', kind='builds')


@app.post('/api/calibrations/jobs',status_code=202)
def start_calibration(config: Calibration):
    return submit_checked(config)


@app.get('/api/calibrations/jobs')
def calibrated_jobs():
    with manager.lock:
        rows = sorted((j for j in manager.jobs.values() if j['config'].get('study_type')=='calibrated-component'),
                      key=lambda j:j['created_at'],reverse=True)
        return [dict(j,can_resume=manager.calibration_can_resume(j)) for j in rows[:50]]


def calibration_directory(job_id):
    job = get_job(job_id)
    if job['config'].get('study_type') != 'calibrated-component':
        raise HTTPException(409, 'Choose a calibrated component job.')
    return job, manager.directory/job_id


@app.post('/api/calibrations/jobs/{job_id}/resume',status_code=202)
def resume_calibration(job_id: str):
    job,_=calibration_directory(job_id)
    config=job['config']
    target=next((t for t in capabilities(target=(config['solver'],config['device']))['targets'] if t['solver']==config['solver'] and t['device']==config['device']),None)
    if not target or not target['available']:
        raise HTTPException(409,(target or {}).get('reason','The captured execution target is unavailable.'))
    try:
        return manager.resume_calibration(job_id)
    except RuntimeError as exc:
        raise HTTPException(409,str(exc)) from exc


@app.get('/api/calibrations/jobs/{job_id}/report')
def calibration_report(job_id: str):
    job, folder = calibration_directory(job_id)
    if job['status'] not in ('completed','failed'):
        raise HTTPException(409,'The numerical measurement has not finished.')
    try:
        from .calibration_replay import ring_rejection
        data=json.loads((folder/'calculation/report.json').read_text())
        reason=ring_rejection(data)
        return {**data,'spectrum_rejection':reason} if reason else data
    except (ValueError,OSError) as exc:
        raise HTTPException(409,'No complete calibration report is available.') from exc


@app.get('/api/calibrations/jobs/{job_id}/performance')
def run_performance(job_id: str):
    return stage_rows(calibration_report(job_id), job_id)


@app.get('/api/calibrations/jobs/{job_id}/field')
def calibration_field(job_id: str):
    job, folder = calibration_directory(job_id)
    if job['status'] not in ('completed', 'failed'):
        raise HTTPException(409, 'Wait until the field measurement completes.')
    try:
        calculation = folder / 'calculation'
        report=calibration_report(job_id)
        if report.get('spectrum_rejection'):
            raise HTTPException(409,report['spectrum_rejection'])
        return field_plane(report, calculation / 'arrays.npz')
    except (OSError, KeyError, IndexError, ValueError) as exc:
        raise HTTPException(409, 'The saved field or its physical coordinates could not be read.') from exc


def calibration_download(job_id):
    job, folder = calibration_directory(job_id)
    diagnostic=False
    if job['status']=='failed' and job['config']['case']=='ring-3d':
        from .calibration_replay import diagnostic_ring
        try:
            folder_data=folder/'calculation'
            with open_artifact(folder_data/'report.json') as stream, open_artifact(folder_data/'arrays.npz'):
                diagnostic=diagnostic_ring(json.load(stream),folder_data)
        except (OSError,ValueError):
            pass
    if job['status']!='completed' and not diagnostic:
        raise HTTPException(409,'A complete acquired study with verified numerical arrays is required to export.')
    filename = f'isophotonix-{job["config"]["case"]}-{"diagnostic-" if diagnostic else ""}{job_id[:8]}.zip'
    try:
        return _archive_response(lambda stream: result_zip(folder, stream), filename)
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        raise HTTPException(409, 'Calibrated source or result artifacts could not be verified.') from exc


@app.get('/api/calibrations/jobs/{job_id}/export')
def export_calibration(job_id: str):
    return calibration_download(job_id)


@app.get("/api/jobs")
def jobs():
    return [manager.get(j) for j in reversed(list(manager.jobs))][:30]


@app.post("/api/jobs", status_code=202)
def create_job(config: WaveguideConfig):
    return submit_checked(config)


@app.get('/api/projects/{project_id}/jobs')
def project_jobs(project_id: ProjectId, offset: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=100)):
    with manager.lock:
        matching = [job for job in manager.jobs.values() if (job.get('project') or {}).get('id') == project_id]
        matching.sort(key=lambda job: (job.get('created_at', ''), job['id']), reverse=True)
        return [{**{key: job.get(key) for key in ('id', 'status', 'created_at', 'error', 'project')},
                 'config': {key: job['config'].get(key) for key in
                            ('study_type', 'solver', 'device', 'resolution', 'wavelength_um')}}
                for job in matching[offset:offset+limit]]


@app.post('/api/projects/{study_id}/export')
def export_project_program(study_id: str, project=Depends(project_api.opened), config=Depends(project_api.compiled)):
    from .reproduce import study_bundle
    data = study_bundle(config.model_dump(), project_snapshot=project_snapshot(project, study_id))
    return code_archive(data, f'isophotonix-{study_id}-python-notebook.zip')


@app.get('/api/queue')
def queue_status():
    return manager.queue_status()


@app.post('/api/projects/{study_id}/queue', status_code=202)
def queue_project(study_id: str, priority: str = 'normal', after: list[str] = Query(default=[]),
                  project=Depends(project_api.opened), config=Depends(project_api.compiled)):
    estimate = config.estimate() if isinstance(config, ModalPortStudy) else config.layout()
    return submit_checked(config, project_snapshot(project, study_id), queue_options=(priority, after, estimate))


@app.post('/api/projects/{study_id}/mesh/plan')
def project_mesh_plan(study_id: str, resolution: list[int] = Query(), project=Depends(project_api.opened)):
    from .modal_mesh import mesh_plan
    try:
        plan = mesh_plan(project.model_dump(), study_id, resolution)
        return {**plan, 'cases': [{k: v for k, v in row.items() if k != 'project'} for row in plan['cases']]}
    except (ValueError, KeyError, TypeError) as exc:
        raise project_api.validation_error(exc) from exc


@app.post('/api/projects/{study_id}/mesh/queue', status_code=202)
def queue_mesh_plan(study_id: str, request_id: UUID, resolution: list[int] = Query(), project=Depends(project_api.opened)):
    from .modal_mesh import mesh_plan
    from .project import normalize_project, canonical_bytes
    from hashlib import sha256
    try:
        plan = mesh_plan(project.model_dump(), study_id, resolution)
    except (ValueError, KeyError, TypeError) as exc:
        raise project_api.validation_error(exc) from exc
    identity = sha256(canonical_bytes([project.model_dump(), study_id, resolution])).hexdigest()
    response = {'request_id': str(request_id), 'jobs': [], 'complete': False, 'error': None}
    for case in plan['cases']:
        variant = normalize_project(case['project'])
        try:
            run = submit_checked(variant.compile(study_id), project_snapshot(variant, study_id),
                                 queue_options=('normal', [], case['estimate']),
                                 mesh_request={'request_id': str(request_id), 'plan_sha256': identity,
                                               'resolution': case['resolution']})
        except HTTPException as exc:
            if not response['jobs']:
                raise
            response['error'] = exc.detail
            return response
        response['jobs'].append({'resolution': case['resolution'], 'id': run['id'], 'status': run['status']})
    response['complete'] = True
    return response


@app.get('/api/analysis/modal-mesh')
def modal_mesh_comparison(job_id: list[str] = Query(min_length=2, max_length=8)):
    from .modal_mesh import compare_modal_meshes
    try:
        return compare_modal_meshes([completed_output(key)[1] for key in job_id])
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post('/api/projects/{study_id}/jobs', status_code=202)
def submit_project(study_id: str, project=Depends(project_api.opened), config=Depends(project_api.compiled)):
    return submit_checked(config, project_snapshot(project, study_id))


def submit_checked(config, snapshot=None, *, queue_options=None, mesh_request=None, sweep_request=None):
    if queue_options is not None:
        # Device discovery can allocate GPU memory. Defer computational probes
        # until this job holds the hardware lease.
        from .runtime import interpreter
        import os
        executable = Path(interpreter(config.solver, config.device))
        if not executable.is_file() or not os.access(executable, os.X_OK):
            raise HTTPException(409, 'The selected local solver interpreter is unavailable.')
        try:
            return manager.submit(config.model_dump(), project_snapshot=snapshot, queue_options=queue_options, mesh_request=mesh_request, sweep_request=sweep_request)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
    if isinstance(config, ModalPortStudy):
        targets = port_capabilities(target=(config.solver, config.device))['targets']
    else:
        targets = capabilities(target=(config.solver, config.device))['targets']
    target = next((t for t in targets if t['solver'] == config.solver and t['device'] == config.device), None)
    if target and isinstance(config,Waveguide3DConfig) and (config.solver,config.device)==("meep","gpu"):
        from .capabilities import volume_target
        target = volume_target(target)
    if not target or not target["available"]:
        raise HTTPException(409, (target or {}).get("reason", "Requested execution target is unavailable."))
    try:
        if snapshot is not None:
            return manager.submit(config.model_dump(), project_snapshot=snapshot)
        return manager.submit(config.model_dump())
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


def get_job(job_id):
    try:
        return manager.get(job_id)
    except KeyError:
        raise HTTPException(404, "Run not found")


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    return get_job(job_id)


@app.post("/api/jobs/{job_id}/cancel")
def cancel(job_id: str):
    get_job(job_id)
    return manager.cancel(job_id)


@app.get("/api/jobs/{job_id}/field")
def field(job_id: str):
    job = get_job(job_id)
    if job["status"] != "completed":
        raise HTTPException(409, "Results are available only after successful completion.")
    if job['config'].get('study_type')=='dbr-cavity-1d':
        raise HTTPException(422,'Use the cavity-loss result for the measured 1D field and energy traces.')
    if job['config'].get('study_type')=='periodic-fdfd':
        raise HTTPException(422,'Use the FDFD result for the native complex field.')
    if job['config'].get('study_type') in ('periodic-te','periodic-tm'):
        raise HTTPException(422,'Use the periodic result for the reconstructed complex periodic field.')
    if job['config'].get('study_type')=='causal-film-1d':
        raise HTTPException(422,'Use the causal-film result for the actual one-dimensional Ex field profile.')
    if job["config"].get("study_type") == "calibrated-component":
        raise HTTPException(409, "Inspect the calibrated component report and its array download.")
    if job["config"].get("study_type") in ("waveguide-3d","waveguide-ports-3d","taper-3d","layout-3d","taper-ports-3d"):
        raise HTTPException(409, "This is a 3D run. Use the volume and slice endpoints with explicit component and plane.")
    with np.load(manager.directory/job_id/"arrays.npz") as arrays:
        data = {key: arrays[key].tolist() for key in ("field", "epsilon", "x_um", "y_um")}
    return {**data, "metadata": job["result"]}


def completed_output(job_id):
    job = get_job(job_id)
    if job["status"] != "completed":
        raise HTTPException(409, "Results are available only after successful completion.")
    return job, manager.directory / job_id


def load_volume(job_id):
    job, output = completed_output(job_id)
    if job["config"].get("study_type") not in ("waveguide-3d","waveguide-ports-3d","taper-3d","layout-3d","taper-ports-3d"):
        raise HTTPException(409, "This run is a 2D slab, not a recorded 3D volume.")
    try:
        return job, stored_volume(output,config=job['config'],allow_zero=job['config'].get('study_type') in ('waveguide-ports-3d','taper-ports-3d'))
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        raise HTTPException(409, "Saved 3D fields are missing or invalid.") from exc


@app.get("/api/jobs/{job_id}/volume")
def volume(job_id: str):
    job, data = load_volume(job_id)
    return {**volume_info(data), "metadata": job["result"]}


@app.get("/api/jobs/{job_id}/slice")
def slice3d(job_id: str, plane: str = "xy", index: int | None = None, component: str = "Ey"):
    job, data = load_volume(job_id)
    try:
        return {**volume_slice(data, plane, index, component), "metadata": job["result"]}
    except IndexError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/jobs/{job_id}/passport")
def passport(job_id: str):
    job, output = completed_output(job_id)
    try:
        result, _ = build_passport(job, output)
        return result
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        raise HTTPException(409, "Saved result files are missing or invalid; a passport could not be produced.") from exc


def port_output(job_id):
    job,output=completed_output(job_id)
    if job['config'].get('study_type') != 'waveguide-ports-2d':
        raise HTTPException(409,'This run did not measure calibrated port spectra.')
    try:
        metadata=json.loads((output/'metadata.json').read_text())
        config=json.loads((output/'config.json').read_text())
        if metadata.get('config') != config or config != job['config']:
            raise ValueError('Saved configuration mismatch.')
        return stored_spectrum(output,metadata),metadata
    except (OSError,ValueError,KeyError,TypeError,zipfile.BadZipFile) as exc:
        raise HTTPException(409,'Saved power spectra are missing, inconsistent or invalid.') from exc


@app.get('/api/jobs/{job_id}/spectrum')
def spectrum(job_id: str):
    data,metadata=port_output(job_id)
    return spectrum_response(data,metadata)


@app.get('/api/jobs/{job_id}/spectrum.csv')
def spectrum_download(job_id: str):
    data,_=port_output(job_id)
    return Response(spectrum_csv(data),media_type='text/csv',headers={'Content-Disposition':f'attachment; filename="ports-{job_id[:8]}-spectrum.csv"'})


def modal_output(job_id):
    job,output = completed_output(job_id)
    if job['config'].get('study_type') not in ('waveguide-ports-3d','taper-ports-3d'):
        raise HTTPException(409,'This run did not measure a finite-height modal S-matrix.')
    try:
        metadata = json.loads((output/'metadata.json').read_text())
        config = json.loads((output/'config.json').read_text())
        if metadata.get('config') != config or config != job['config']:
            raise ValueError('Saved configuration mismatch.')
        return stored_sparameters(output,metadata),metadata
    except (OSError,ValueError,KeyError,TypeError,zipfile.BadZipFile) as exc:
        raise HTTPException(409,'Saved complex S-parameters are missing, inconsistent or invalid.') from exc


@app.get('/api/jobs/{job_id}/sparameters')
def modal_spectrum(job_id: str):
    values,metadata = modal_output(job_id)
    return sparameters_response(values,metadata)


@app.get('/api/materials/causal-layout/example')
def causal_layout_example():
    from .causal_layout import example_causal_layout
    from .project import normalize_project
    return normalize_project(example_causal_layout().model_dump()).model_dump()


@app.get('/api/materials/uniaxial-layout/example')
def uniaxial_layout_example():
    from .causal_layout import example_uniaxial_layout
    from .project import normalize_project
    return normalize_project(example_uniaxial_layout().model_dump()).model_dump()


@app.get('/api/jobs/{job_id}/layout-probe')
def layout_field_probe(job_id: str):
    from .causal_layout import probe_response
    job,output=completed_output(job_id)
    if job['config'].get('study_type')!='layout-3d' or not job['config'].get('field_probe_um'):
        raise HTTPException(422,'Choose a finite 3D run with a physical point probe.')
    try:
        return probe_response(output)
    except (ValueError,KeyError,TypeError,OSError) as exc:
        raise HTTPException(409,'Stored point-probe measurement is inconsistent.') from exc


@app.get('/api/jobs/{job_id}/layout-probe/polarization')
def layout_polarization(job_id:str,plane:str,start_fs:float,stop_fs:float):
    from .polarization import analyze_trace
    trace=layout_field_probe(job_id)
    try:
        return analyze_trace(trace,plane=plane,start_fs=start_fs,stop_fs=stop_fs)
    except ValueError as exc:
        raise HTTPException(422,str(exc)) from exc


@app.get('/api/jobs/{job_id}/layout-probe/polarization/export')
def layout_polarization_export(job_id:str,plane:str,start_fs:float,stop_fs:float):
    from .polarization_export import bundle
    from fastapi.responses import Response
    trace=layout_field_probe(job_id)
    try:
        archive=bundle(trace,plane=plane,start_fs=start_fs,stop_fs=stop_fs)
    except ValueError as exc:
        raise HTTPException(422,str(exc)) from exc
    return Response(archive,media_type='application/zip',headers={'Content-Disposition':'attachment; filename="probe-polarization.zip"'})


@app.get('/api/cavities/dbr/active-example')
def active_dbr_example():
    from .dbr_study import example_active_dbr
    from .project import normalize_project
    return normalize_project(example_active_dbr().model_dump()).model_dump()


@app.get('/api/cavities/dbr/example')
def dbr_example(left_pairs: int=3,right_pairs: int=3):
    from .dbr_study import example_dbr
    from .project import normalize_project
    try:return normalize_project(example_dbr(left_pairs,right_pairs).model_dump()).model_dump()
    except ValueError as exc:raise HTTPException(422,str(exc)) from exc


@app.get('/api/jobs/{job_id}/cavity-loss')
def recorded_cavity_loss(job_id: str):
    from .dbr_results import response
    job,output=completed_output(job_id)
    if job['config'].get('study_type')!='dbr-cavity-1d':raise HTTPException(422,'Choose a measured passive DBR run.')
    try:return response(output,job['config'])
    except (ValueError,KeyError,TypeError,OSError,zipfile.BadZipFile) as exc:raise HTTPException(409,'Stored cavity records disagree.') from exc


@app.get('/api/materials/film-heat/example')
def film_heat_example():
    from .causal_film import example_film_heat
    from .project import normalize_project
    return normalize_project(example_film_heat().model_dump()).model_dump()


@app.get('/api/periodic/example')
def periodic_example(polarization: Literal['te','tm']='te', benchmark: Literal['straight-tooth'] | None=None,
                     device: Literal['cpu','gpu']='cpu'):
    from .periodic_project import example_periodic_project, published_tooth_project
    if benchmark == 'straight-tooth':
        if polarization != 'te':
            raise HTTPException(422,'The measured straight-tooth benchmark uses TE polarization.')
        return published_tooth_project(device).model_dump()
    return example_periodic_project(polarization).model_dump()


@app.get('/api/periodic/slanted/presets')
def slanted_presets():
    return {'optimized':SlantedGrating().model_dump(),
            'initial':SlantedGrating(fill=.5,height_um=.3,slant_deg=30.).model_dump()}


@app.post('/api/periodic/slanted/project')
def slanted_project(design: SlantedGrating):
    try:
        return design.project().model_dump()
    except ValueError as exc:
        raise HTTPException(422,str(exc)) from exc


@app.get('/api/periodic/target')
def periodic_target(device: Literal['cpu','gpu']):
    return capabilities(target=('fourier-modal',device))['targets'][0]


@app.get('/api/jobs/{job_id}/periodic')
def periodic_result(job_id: str):
    from .periodic_results import response
    job,output=completed_output(job_id)
    if job['config'].get('study_type') not in ('periodic-te','periodic-tm'):
        raise HTTPException(422,'Choose a completed periodic diffraction study.')
    try:
        return response(output,job['config'])
    except (OSError,ValueError,KeyError,TypeError) as exc:
        raise HTTPException(409,'Inconsistent stored diffraction measurements.') from exc


@app.get('/api/materials/causal-film/example')
def causal_film_example():
    from .causal_film import example_film
    from .project import normalize_project
    return normalize_project(example_film().model_dump()).model_dump()


@app.get('/api/jobs/{job_id}/causal-film')
def causal_film_result(job_id: str):
    from .film_results import film_response
    job,output=completed_output(job_id)
    if job['config'].get('study_type')!='causal-film-1d':
        raise HTTPException(422,'Choose a completed causal material film.')
    try:
        return film_response(output)
    except (ValueError,KeyError,TypeError,OSError) as exc:
        raise HTTPException(409,'Stored film measurement is inconsistent.') from exc


@app.get('/api/jobs/{job_id}/compact-model')
def compact_job_model(job_id: str):
    from .circuit_models import model_from_job
    _,output=completed_output(job_id)
    try:
        return model_from_job(output)
    except (KeyError,OSError,ValueError,TypeError) as exc:
        raise HTTPException(422,str(exc)) from exc


@app.post('/api/circuits/{action}')
async def evaluate_circuit(action: str, request: Request):
    from .compact_network import solve_circuit
    from .circuit_models import network_bundle
    from fastapi.concurrency import run_in_threadpool
    if action not in ('solve','export'):
        raise HTTPException(404,'Unknown circuit action.')
    value = await project_api.read_document(request,'Circuit')
    try:
        if action=='solve':
            return await run_in_threadpool(solve_circuit,value)
        data=await run_in_threadpool(network_bundle,value)
        return code_archive(data,'isophotonix-circuit-python-notebook.zip')
    except (ValueError,KeyError,TypeError,OverflowError) as exc:
        raise HTTPException(422,str(exc)) from exc


@app.get('/api/jobs/{job_id}/sparameters.csv')
def modal_csv(job_id: str):
    values,_ = modal_output(job_id)
    return Response(sparameters_csv(values),media_type='text/csv',headers={'Content-Disposition':f'attachment; filename="sparameters-{job_id[:8]}.csv"'})


@app.get('/api/jobs/{job_id}/reproduce')
def reproduce_run(job_id: str):
    from .reproduce import study_bundle
    job,output = completed_output(job_id)
    if job['config'].get('study_type') == 'calibrated-component':
        return calibration_download(job_id)
    try:
        _, manifest = build_passport(job,output)
        config = job['config']
        source = None
        if 'project' in job:
            with open_artifact(output/'project.json') as stream:
                source = (stream.read(), job['project'])
        return _archive_response(lambda stream: study_bundle(config, output, project_snapshot=source, target=stream,
                                 reference_records=manifest['files']), f'isophotonix-{job_id[:8]}-python-notebook.zip', kind='builds')
    except (OSError,ValueError,KeyError,TypeError,zipfile.BadZipFile) as exc:
        raise HTTPException(409,'Saved result files are inconsistent; reproducible code export is unavailable.') from exc


def frame_data(job_id):
    _, output = completed_output(job_id)
    try:
        return stored_frames(output)
    except FramesUnavailable as exc:
        raise HTTPException(404, str(exc)) from exc
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        raise HTTPException(409, "Saved frame data is missing or invalid.") from exc


@app.get("/api/jobs/{job_id}/frames")
def frames(job_id: str):
    values, times, peak = frame_data(job_id)
    return {"count": len(values), "times_fs": times.tolist(), "global_peak_abs": peak}


@app.get("/api/jobs/{job_id}/frames/{index}")
def frame(job_id: str, index: int):
    values, times, _ = frame_data(job_id)
    if index < 0 or index >= len(values):
        raise HTTPException(404, "Frame index is outside this run's recorded range.")
    return {"field": values[index].tolist(), "time_fs": float(times[index]), "index": index}


@app.get("/api/jobs/{job_id}/export")
def export(job_id: str):
    job = get_job(job_id)
    if job["status"] != "completed":
        raise HTTPException(409, "Only completed runs can be exported as results.")
    if job['config'].get('study_type') == 'calibrated-component':
        return calibration_download(job_id)
    output = manager.directory/job_id
    try:
        record, manifest = build_passport(job, output)
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        raise HTTPException(409, "Saved result files are missing or invalid; export could not be produced.") from exc
    def write_archive(stream):
        with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
            for name, expected in manifest['files'].items():
                copy_artifact(archive, name, output/name, expected=expected)
            archive.writestr("run-log.txt", job["logs"])
            archive.writestr("passport.html", passport_html(record))
            archive.writestr("manifest.json", json.dumps(manifest, indent=2))
            array_note = ("3D arrays: fields[component,z,y,x] in Ex/Ey/Ez order, field=Ey[z,y,x], epsilon[z,y,x], and x_um/y_um/z_um display coordinates. Final-time snapshots only. Read metadata field_sampling before interpreting interpolated Yee-grid samples. FDTDX also retains raw_fields and their coordinate convention. "
                          if job["config"].get("study_type") in ("waveguide-3d","waveguide-ports-3d","taper-3d","layout-3d","taper-ports-3d") else
                          "2D arrays: field and epsilon[y,x], x_um/y_um, plus any frames/times_fs. Field is signed Ez. The final snapshot may be later than the last recorded frame. ")
            measurement_note = 'Fields use arbitrary source amplitude, not normalized transmission. '
            if job['config'].get('study_type') in ('periodic-te','periodic-tm'):
                array_note='Complex TE r/t and normal diffraction power are stored per wavelength and transverse order. '
                measurement_note='The reconstructed complex electric[depth,x] field uses unit incident amplitude and the two exterior face phase references. '

            if job['config'].get('study_type') == 'vector-periodic-cell':
                array_note = 'arrays.npz stores complex transmitted_e_x and transmitted_e_y on the x_um/y_um plane and the quadrature weights. Each field array has axes [outgoing electric component, x, y] for the indicated incident polarization. '
                measurement_note = 'The complex r and t matrices use [outgoing, incident] Cartesian polarization. Transmission is relative to the empty cell. Reflection is referred to the input face. Inspect the measured plane integrals and normal-incidence zero-order powers in the passport. '
            if job['config'].get('study_type')=='periodic-fdfd':
                array_note='grid_field[wavelength,depth,x] includes one exterior row at each end. Interior Ey uses depth_um and x_um cell centers. Signed discrete order power is normalized by incident normal flux.'
            if job['config'].get('study_type') == 'electrostatic-capacitance':
                array_note = 'arrays.npz stores potential, relative static permittivity, signed electric fields and face displacement on the y-z cross section. '
                measurement_note = 'Electrode charges and energy determine capacitance per metre of the invariant x extrusion. '
            if job['config'].get('study_type')=='scalar-angular-spectrum':
                array_note='arrays.npz stores complex scalar fields on ordered (z, y, x) samples, physical coordinates, phase validity and input amplitude pupil. '
                measurement_note='The launch field and optional thin-element transmission are prescribed in a homogeneous medium. Summed cropped intensity, full padded intensity and axial scalar flux have distinct meanings. '
            if job['config'].get('study_type')=='dbr-cavity-1d':
                array_note='1D cavity. arrays.npz includes final Ex, epsilon, physical z, source-free Ex/time, energy, synchronized outward port power and core absorption. '
                measurement_note='Positive energy decay kappa gives Q=omega/kappa. See the recorded comparison windows and qualifications. '
            if job['config'].get('study_type')=='planar-eme':
                array_note='arrays.npz contains unit-power fundamental S matrices, propagating-channel powers, native discrete transverse modes, directional amplitudes and complex Ez, Hx and Hy for both excitations. '
                measurement_note='Each reference plane is the physical cross section specified in the studied project. Unqualified samples and weak phases are masked. Conducting sidewalls bound this scalar TE model. '
            if job['config'].get('study_type')=='vector-eme':
                array_note = 'arrays.npz retains complex E,H[section,mode,component,y,z], forward_left and backward_right at the selected field wavelength, plus wavelength_um, beta, S and power_rt. The six electromagnetic components are on their native transverse Yee sites. '
                measurement_note = 'S[wavelength,outgoing,incoming] uses unit-power physical inputs and the signed phase convention and terminal reference planes in the passport. Auxiliary modes support the junction expansion. See per-input continuity, coherent powers and finite-basis limitations before interpreting weak scattering. '
            if job['config'].get('study_type')=='causal-film-1d':
                array_note='arrays.npz contains final Ex(z), high-frequency permittivity, physical z coordinates, complex electric amplitudes, flux measurements and validity arrays. '
                measurement_note='Complex r and t use the physical film faces at normal incidence in vacuum; raw broadband DFT fields and independent reference/film fluxes are retained. '
            if job['config'].get('study_type') == 'waveguide-ports-2d':
                array_note = 'arrays.npz contains actual final-time Ez and material samples after the pulse. spectra.npz preserves signed measured powers and unclipped ratios. spectrum.csv retains raw values and valid_bin flags; ignore unqualified bins as measurements. Supplemental monitor files retain solver-specific provenance. '
                measurement_note = 'R=-reflected_flux/incident_flux and T=transmitted_flux/incident_flux use the measured straight reference. 1-R-T is uncollected flux, not absorption. These are finite-aperture powers, not complex modal S-parameters. '
            if job['config'].get('study_type') in ('waveguide-ports-3d','taper-ports-3d'):
                measurement_note = 'sparameters.npz preserves complex unit-power modal amplitudes and the 2x2 S-matrix in [frequency,outgoing,incoming] order. Read physical reference planes, phase gauge and four-stage settlement in metadata.json. CSV retains raw complex values and validity flags. Residual fundamental-channel power includes radiation/other modes/error, not absorption. arrays.npz is the actual forward-device late-time volume, not a monochromatic field synthesized from S. '
            archive.writestr("README.txt", "Actual local solver output. Open passport.html for configuration, recorded execution, file checks, limitations and reproduction. manifest.json identifies all original result files with SHA256. " + array_note + measurement_note + f"Reproduce with {record['reproduce_command']} (choose a new output directory).\n")
    try:
        return _archive_response(write_archive, f'waveguide-{job_id[:8]}.zip')
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        raise HTTPException(409, 'Result artifacts changed or could not be archived.') from exc


class _ScratchResponse(FileResponse):
    async def __call__(self, scope, receive, send):
        # A pathsend extension can outlive this lease. Deliver all bytes while
        # the pinned descriptor remains open, including on head/range requests.
        if 'http.response.pathsend' in scope.get('extensions', {}):
            scope = {**scope, 'extensions': {k:v for k,v in scope['extensions'].items() if k != 'http.response.pathsend'}}
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.lease.__exit__(None, None, None)


def _archive_response(write, filename, *, kind='temporary'):
    lease = artifact(manager.directory.parent, kind)
    stream = lease.__enter__()
    try:
        write(stream)
        stream.flush()
        # The open descriptor pins the archive until Starlette finishes the response.
        response = _ScratchResponse(f'/proc/self/fd/{stream.fileno()}', media_type='application/zip', filename=filename)
        response.lease = lease
        return response
    except BaseException:
        lease.__exit__(None, None, None)
        raise


@app.get('/api/electrostatics/example')
def electrostatic_example():
    from .electrostatic_project import example_capacitance
    from .project import normalize_project
    return normalize_project(example_capacitance().model_dump()).model_dump()


@app.get('/api/electrostatics/target')
def electrostatic_target(refresh: bool = False):
    return capabilities(refresh=refresh, target=('electrostatic-fvm', 'cpu'))['targets'][0]


@app.get('/api/jobs/{job_id}/electrostatics')
def electrostatic_result(job_id: str, field: Literal['potential_V', 'Ey_V_per_m', 'Ez_V_per_m', 'epsilon_r'] = 'potential_V',
                         samples: int = Query(128, ge=8, le=512)):
    from .electrostatic_results import response
    job, output = completed_output(job_id)
    if job['config'].get('study_type') != 'electrostatic-capacitance':
        raise HTTPException(422, 'Choose a completed electrostatic capacitance study.')
    try:
        return response(output, field, samples, expected_config=job['config'])
    except (KeyError, OSError, ValueError, TypeError) as exc:
        raise HTTPException(409, 'The saved static fields, boundary conditions or capacitance failed verification.') from exc


@app.get('/api/wave-optics/example')
def scalar_wave_example(kind:Literal['gaussian','circle','slit','astigmatism']='gaussian'):
    from .scalar_wave import example_wave
    from .project import normalize_project
    return normalize_project(example_wave(kind).model_dump()).model_dump()


@app.get('/api/wave-optics/target')
def scalar_wave_target(device:Literal['cpu','gpu'],refresh:bool=False):
    return capabilities(refresh=refresh,target=('angular-spectrum',device))['targets'][0]


@app.get('/api/jobs/{job_id}/wave-optics')
def scalar_wave_result(job_id:str,plane:int=Query(0,ge=0),samples:int=Query(128,ge=16,le=512)):
    from .scalar_wave_results import response
    job,output=completed_output(job_id)
    if job['config'].get('study_type')!='scalar-angular-spectrum':
        raise HTTPException(422,'Choose a completed scalar wave-optics study.')
    try:return response(output,plane,samples,expected_config=job['config'])
    except IndexError as exc:raise HTTPException(422,str(exc)) from exc
    except (ValueError,KeyError,TypeError,OSError) as exc:raise HTTPException(409,'Stored scalar-wave measurements are inconsistent.') from exc


@app.get('/api/periodic/vector-cell/example')
def vector_cell_example():
    from .project import normalize_project
    from .vector_cell_project import starter
    return normalize_project(starter().model_dump()).model_dump()


@app.get('/api/periodic/vector-cell/target')
def vector_cell_target(refresh:bool=False):
    return capabilities(refresh=refresh,target=('meep','cpu'))['targets'][0]


@app.get('/api/jobs/{job_id}/vector-cell')
def vector_cell_response(job_id:str,polarization:Literal['x','y']='x',component:Literal['x','y']='y'):
    from .vector_cell_results import response
    job,folder=completed_output(job_id)
    if job['config'].get('study_type')!='vector-periodic-cell':
        raise HTTPException(422,'Select a completed doubly periodic polarization study.')
    try:return response(folder,polarization,component)
    except (OSError,ValueError,KeyError) as exc:raise HTTPException(409,str(exc)) from exc


@app.get('/api/modes/vector-eme/example')
def vector_eme_example(kind:Literal['step','uniform','lossy']='step'):
    from .vector_eme_project import vector_example
    from .project import normalize_project
    return normalize_project(vector_example(kind).model_dump()).model_dump()


@app.get('/api/modes/vector-eme/benchmarks')
def vector_eme_benchmarks(archive: bool=False):
    from .vector_eme_evidence import bundle, read_records, verified_summary
    try:
        raw, measurements = read_records(ROOT / 'docs/verification')
        if archive:
            return Response(bundle(raw, measurements), media_type='application/zip', headers={
                'Content-Disposition':'attachment; filename="vector-waveguide-evidence.zip"'})
        return verified_summary(raw, measurements)
    except (OSError, KeyError, ValueError, StopIteration, TypeError) as exc:
        raise HTTPException(409, 'Recorded vector waveguide evidence is missing or inconsistent.') from exc


@app.get('/api/modes/vector-eme/target')
def vector_eme_target(refresh:bool=False):
    return capabilities(refresh=refresh,target=('vector-eme','cpu'))['targets'][0]


@app.get('/api/jobs/{job_id}/vector-eme')
def vector_eme_result(job_id:str,section:int=Query(0,ge=0),channel:int=Query(0,ge=0),fraction:float=Query(.5,ge=0,le=1)):
    from .vector_eme_results import response
    job,output=completed_output(job_id)
    if job['config'].get('study_type')!='vector-eme':raise HTTPException(422,'Choose a completed full-vector expansion.')
    try:return response(output,section,channel,fraction,expected_config=job['config'])
    except (KeyError,OSError,ValueError) as exc:raise HTTPException(409,str(exc)) from exc


@app.get('/api/modes/eme/example')
def eme_example(kind:Literal['step','uniform','fresnel','taper']='step',segments:int=Query(8,ge=2,le=32)):
    from .eme_project import example_eme
    from .project import normalize_project
    return normalize_project(example_eme(kind,segments).model_dump()).model_dump()


@app.get('/api/modes/eme/target')
def eme_target(refresh:bool=False):
    return capabilities(refresh=refresh,target=('eigenmode-expansion','cpu'))['targets'][0]


@app.get('/api/jobs/{job_id}/eme')
def eme_result(job_id:str,port:int=Query(0,ge=0,le=1),component:Literal['Ez','Hx','Hy']='Ez'):
    from .eme_results import response
    job,output=completed_output(job_id)
    if job['config'].get('study_type')!='planar-eme':raise HTTPException(422,'Choose a completed finite-wall TE mode-matching study.')
    try:return response(output,port,component,expected_config=job['config'])
    except (KeyError,OSError,ValueError) as exc:raise HTTPException(409,'Saved modal coefficients, geometry or fields failed verification.') from exc


@app.get('/api/beamz/planar/example')
def beamz_planar_example(kind:Literal['gap','straight','wide-gap','weak-insert']='gap'):
    from .beamz_planar import example_planar
    from .project import normalize_project
    gap,width,index={'gap':(.125,1.,None),'straight':(0.,1.,None),
                     'wide-gap':(.125,1.5,None),'weak-insert':(.5,1.5,1.98)}[kind]
    return normalize_project(example_planar(gap,width=width,insert_index=index).model_dump()).model_dump()


@app.get('/api/beamz/planar/target')
def beamz_planar_target(device:Literal['cpu','gpu']='cpu',refresh:bool=False):
    return capabilities(refresh=refresh,target=('beamz',device))['targets'][0]


@app.get('/api/jobs/{job_id}/beamz-planar')
def beamz_planar_result(job_id:str,frame:int | None=Query(None,ge=0)):
    from .beamz_planar_results import response
    job,output=completed_output(job_id)
    if job['config'].get('study_type')!='beamz-planar':raise HTTPException(422,'Choose a completed BeamZ planar propagation study.')
    try:return response(output,frame,expected_config=job['config'])
    except IndexError as e:raise HTTPException(422,str(e)) from e
    except (OSError,KeyError,ValueError) as e:raise HTTPException(409,'Stored planar propagation arrays failed verification.') from e


@app.get('/api/modes/strip/example')
def strip_example(family:Literal['quasi-TE','quasi-TM']='quasi-TE',resolution:int=Query(48,ge=16,le=192)):
    from .strip_modes import strip_project
    return strip_project(family=family,resolution=resolution).model_dump()


@app.get('/api/jobs/{job_id}/strip-mode/cut')
def strip_mode_cut(job_id:str,axis:Literal['y','z'],at_um:float,
                   quantity:str=Query('intensity',pattern=r'^(?:intensity|power_x|epsilon|[EHD][xyz]_(?:real|imag|abs|phase))$'),
                   format:Literal['json','csv']='json'):
    from .strip_mode_results import CutCoordinateError, native_cut, cut_csv
    job,folder=completed_output(job_id)
    if job['config'].get('study_type')!='strip-vector-modes':
        raise HTTPException(422,'Choose a completed finite strip vector mode.')
    try:
        cut=native_cut(folder,job['config'],quantity,axis,at_um)
    except CutCoordinateError as exc:
        raise HTTPException(422,str(exc)) from exc
    except (ValueError,KeyError,TypeError,OSError) as exc:
        raise HTTPException(409,'The saved native mode is inconsistent with its physical project or fields.') from exc
    if format=='csv':
        return Response(cut_csv(cut),media_type='text/csv',headers={
            'Content-Disposition':f'attachment; filename="strip-{job_id[:8]}-{quantity}-along-{axis}.csv"'})
    return cut


@app.get('/api/jobs/{job_id}/strip-mode')
def strip_mode_result(job_id:str,quantity:str=Query('intensity',pattern=r'^(?:intensity|power_x|epsilon|[EHD][xyz]_(?:real|imag|abs|phase))$')):
    from .strip_mode_results import response
    job,folder=completed_output(job_id)
    if job['config'].get('study_type')!='strip-vector-modes':
        raise HTTPException(422,'Choose a completed finite strip vector mode.')
    try:return response(folder,job['config'],quantity)
    except (ValueError,KeyError,TypeError,OSError) as exc:
        raise HTTPException(409,'The saved native mode is inconsistent with its physical project or fields.') from exc


@app.get('/api/modes/slab/example')
def slab_mode_example():
    from .slab_modes import example_modes
    from .project import normalize_project
    return normalize_project(example_modes().model_dump()).model_dump()


@app.get('/api/modes/slab/target')
def slab_mode_target(refresh:bool=False):
    return capabilities(refresh=refresh,target=('mpb','cpu'))['targets'][0]


@app.get('/api/jobs/{job_id}/slab-modes')
def slab_modes_result(job_id:str,sample:int=Query(0,ge=0),order:int=Query(0,ge=0)):
    from .slab_mode_results import response
    job,output=completed_output(job_id)
    if job['config'].get('study_type')!='slab-modes':raise HTTPException(422,'Choose a completed slab-mode study.')
    try:return response(output,sample,order,expected_config=job['config'])
    except IndexError as e:raise HTTPException(422,str(e)) from e
    except (OSError,ValueError,KeyError) as e:raise HTTPException(409,'Stored slab mode arrays failed verification.') from e


@app.get('/api/datasets/calibration')
def historical_calibration_inventory():
    from .dataset_catalog import calibration_inventory
    return {'files':calibration_inventory(ROOT,manager.directory.parent)}


@app.get('/api/storage')
def storage_overview():
    try:
        return usage(manager.directory.parent)
    except (OSError, ValueError) as error:
        raise HTTPException(409, 'Storage inspection could not complete. Inspect the configured state directory.') from error


from .sweep_api import sweep_router
app.include_router(sweep_router(manager, submit_checked, _archive_response))
from .fdfd_api import router as fdfd_router
app.include_router(fdfd_router(completed_output,capabilities))

from .resonance_api import resonance_router
app.include_router(resonance_router(completed_output))


dist = ROOT/"frontend/dist"
if dist.exists():
    app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
