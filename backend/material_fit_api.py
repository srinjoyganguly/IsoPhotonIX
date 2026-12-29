"""Local measured-material analysis and construction of an editable Meep film."""
from typing import Literal
from fastapi import APIRouter, Depends
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field
from .material_fit import FitRequest, example_table, film_from_fit, fit_optical_table
from .material_fit_export import fit_bundle, with_qualification
from .project_api import document, opened, validation_error
from .material_fit import original_material, assign_fitted_material, ridge_from_fit

router = APIRouter(prefix='/api/materials/fit')


class OpticalComparison(BaseModel):
    model_config=ConfigDict(strict=True,extra='forbid',allow_inf_nan=False)
    left: dict
    right: dict
    thickness_um: float=Field(default=1.,gt=0)
    k_step_left: float=Field(default=0.,ge=0)
    k_step_right: float=Field(default=0.,ge=0)


@router.get('/independent-silicon')
def independent_silicon():
    import json
    from pathlib import Path
    return json.loads((Path(__file__).resolve().parents[1]/'docs/verification/material-fit-independent-silicon.json').read_bytes())


@router.post('/compare-tables')
def compare_tables(value=Depends(document)):
    from .material_comparison import compare_optical_tables
    try:
        return compare_optical_tables(**OpticalComparison.model_validate(value).model_dump())
    except (TypeError,ValueError) as exc:
        raise validation_error(exc) from exc


@router.post('/export-comparison')
def export_comparison(value=Depends(document)):
    from .material_comparison_export import bundle
    try:
        data=bundle(OpticalComparison.model_validate(value).model_dump())
        return Response(data,media_type='application/zip',
                        headers={'Content-Disposition':'attachment; filename="optical-measurements.zip"'})
    except (TypeError,ValueError) as exc:
        raise validation_error(exc) from exc


class FilmRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', allow_inf_nan=False)
    inputs: FitRequest
    target: Literal['meep/cpu']
    interface_sampling: Literal['native-block','tangential-cell-average'] = 'native-block'
    thickness_um: float = Field(default=.35, ge=.05, le=1.5)
    resolution: int = Field(default=128, ge=16, le=320)
    wavelength_min_um: float | None = None
    wavelength_max_um: float | None = None
    allow_failed_fit: bool = False


@router.get('/example')
def example(dataset: Literal['silicon-295K','green-300K','jellison-room-temperature']='silicon-295K'):
    return example_table(dataset)


@router.post('/preview')
def preview(value=Depends(document)):
    try:
        return with_qualification(fit_optical_table(value))
    except (ValueError, TypeError) as exc:
        raise validation_error(exc) from exc


@router.post('/film')
def film(value=Depends(document)):
    try:
        spec = FilmRequest.model_validate(value)
        lo, hi = spec.wavelength_min_um, spec.wavelength_max_um
        if (lo is None) != (hi is None):
            raise ValueError('Specify both wavelength bounds or use the complete material band.')
        return film_from_fit(spec.inputs, thickness_um=spec.thickness_um, resolution=spec.resolution,
                             interface_sampling=spec.interface_sampling,wavelengths=(lo,hi) if lo is not None else None,
                             allow_failed_fit=spec.allow_failed_fit).model_dump()
    except (ValueError, TypeError) as exc:
        raise validation_error(exc) from exc


class RidgeRequest(BaseModel):
    model_config=ConfigDict(strict=True,extra='forbid',allow_inf_nan=False)
    inputs:FitRequest
    target:Literal['meep/cpu','fdtdx/cpu','fdtdx/gpu']
    wavelength_um:float=Field(ge=.5,le=3.)
    allow_failed_fit:bool=False


@router.post('/ridge')
def ridge(value=Depends(document)):
    try:
        req=RidgeRequest.model_validate(value)
        return ridge_from_fit(req.inputs,target=req.target,wavelength_um=req.wavelength_um,
                              allow_failed_fit=req.allow_failed_fit).model_dump()
    except (ValueError,TypeError) as exc:
        raise validation_error(exc) from exc


class AssignRequest(BaseModel):
    model_config=ConfigDict(strict=True,extra='forbid')
    project:dict
    inputs:FitRequest
    object_ids:list[str]=Field(min_length=1,max_length=128)
    allow_failed_fit:bool=False


@router.post('/assign')
def assign(value=Depends(document)):
    try:
        spec=AssignRequest.model_validate(value)
        return assign_fitted_material(spec.project,spec.inputs,spec.object_ids,allow_failed_fit=spec.allow_failed_fit).model_dump()
    except (ValueError,TypeError,KeyError) as exc:
        raise validation_error(exc) from exc


@router.post('/original')
def original(material_id:str|None=None,project=Depends(opened)):
    try:
        record = original_material(project,material_id)
        return dict(record,fit=with_qualification(record['fit']))
    except (ValueError, TypeError) as exc:
        raise validation_error(exc) from exc


@router.post('/export')
def export(value=Depends(document)):
    try:
        data = fit_bundle(value)
    except (ValueError, TypeError) as exc:
        raise validation_error(exc) from exc
    return Response(data, media_type='application/zip',
                    headers={'Content-Disposition':'attachment; filename="measured-material.zip"'} )
