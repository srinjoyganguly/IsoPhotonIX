"""A source-registered dielectric surface-relief grating built from physical dimensions."""
import math
from typing import Literal

from pydantic import Field
from .periodic import _Strict, GratingLayer, PeriodicTE


class SlantedGrating(_Strict):
    period_um: float=Field(default=.393,ge=.1,le=10.)
    height_um: float=Field(default=.32936221063778595,ge=.01,le=10.)
    fill: float=Field(default=.6008638790721254,gt=0.,lt=1.)
    slant_deg: float=Field(default=32.86777863413551,ge=-80.,le=80.)
    ridge_index: float=Field(default=1.8,ge=1.,le=8.)
    top_index: float=Field(default=1.,ge=1.,le=8.)
    bottom_index: float=Field(default=1.8,ge=1.,le=8.)
    slices: int=Field(default=32,ge=1,le=64)
    half_orders: int=Field(default=31,ge=1,le=63)
    wavelength_um: list[float]=Field(default_factory=lambda:[.55],min_length=1,max_length=65)
    incidence_deg: float=Field(default=0.,ge=-80.,le=80.)
    polarization: Literal['te','tm']='te'
    device: Literal['cpu','gpu']='cpu'

    def spectral(self):
        height=self.height_um/self.slices
        slope=math.tan(math.radians(self.slant_deg))
        layers=[]
        for j in range(self.slices):
            midpoint_height=self.height_um-(j+.5)*height
            centre=(-.5+self.fill/2+midpoint_height*slope/self.period_um+.5)%1-.5
            layers.append(GratingLayer(thickness_um=height,ridge_index=self.ridge_index,
                groove_index=self.top_index,fill=self.fill,centre_fraction=centre))
        return PeriodicTE(study_type='periodic-'+self.polarization,period_um=self.period_um,
            top_index=self.top_index,bottom_index=self.bottom_index,incidence_deg=self.incidence_deg,
            wavelength_um=self.wavelength_um,half_orders=self.half_orders,layers=layers,device=self.device)

    def project(self):
        from .project import normalize_project
        if self.height_um/self.slices<.001:
            raise ValueError('Each editable slice must be at least 1 nm thick.')
        project=normalize_project(self.spectral().model_dump())
        name='Slanted surface-relief grating'
        project.geometry['name']=name
        project.name=name
        project.studies[0].name='Slanted grating diffraction'
        return project
