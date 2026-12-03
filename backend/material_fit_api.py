"""Local measured-material analysis and construction of an editable Meep film."""
from typing import Literal
from fastapi import APIRouter, Depends
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field
from .material_fit import FitRequest, example_table, film_from_fit, fit_optical_table
from .material_fit_export import fit_bundle
from .project_api import document, opened, validation_error
from .material_fit import original_material

router = APIRouter(prefix='/api/materials/fit')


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
def example(dataset: Literal['silicon-295K','green-300K']='silicon-295K'):
    return example_table(dataset)


@router.post('/preview')
def preview(value=Depends(document)):
    try:
        return fit_optical_table(value)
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


@router.post('/original')
def original(project=Depends(opened)):
    try:
        return original_material(project)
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
