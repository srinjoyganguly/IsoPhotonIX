"""Expose local postprocessing of portable measured power samples. No native worker starts."""
import zipfile
from typing import Literal
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response
from .project_api import read_document
from .resonance import inspect_spectrum, normalize_spectrum
from .resonance_io import inspection_bundle, modal_spectrum, recorded_catalog, recorded_spectrum


async def _spectrum(request: Request):
    return await read_document(request, 'Spectrum')


def resonance_router(completed):
    panel = APIRouter(prefix='/api/analysis/resonances')

    @panel.get('/recorded')
    def catalog():
        return recorded_catalog()

    @panel.get('/recorded/{case}')
    def ring(case: str, channel: str='drop'):
        try:
            return recorded_spectrum(case, channel)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @panel.get('/jobs/{job_id}')
    def native(job_id: str, channel: Literal['S11','S21','S12','S22']='S21'):
        _, path = completed(job_id)
        try:
            return modal_spectrum(path, channel)
        except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
            raise HTTPException(409, 'Cannot verify this finite-height two-port result. '+str(exc)) from exc

    @panel.post('/inspect')
    def inspect(kind: Literal['peak','dip']='peak', spectrum=Depends(_spectrum)):
        try:
            return {'spectrum': normalize_spectrum(spectrum), 'inspection': inspect_spectrum(spectrum, kind)}
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @panel.post('/export')
    def export(kind: Literal['peak','dip']='peak', spectrum=Depends(_spectrum)):
        try:
            bundle = inspection_bundle(spectrum, kind)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return Response(bundle, media_type='application/zip',
                        headers={'Content-Disposition':'attachment; filename="spectral-inspection.zip"'})

    return panel
