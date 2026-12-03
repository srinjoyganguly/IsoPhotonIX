"""Validated normally incident, one-dimensional passive material study."""
import math
from typing import Literal
from pydantic import Field,model_validator

from .geometry_draft import EPS,evaluate_material,validate_geometry
from .study3d import StrictModel


class FilmHeatSettings(StrictModel):
    wavelength_index: int = Field(ge=0, le=32)
    irradiance_w_m2: float = Field(gt=0., le=1e12)
    conductivity_w_m_k: float = Field(gt=0., le=5000.)
    front_temperature_k: float = Field(ge=1., le=3000.)
    rear_temperature_k: float = Field(ge=1., le=3000.)


class FilmSettings(StrictModel):
    schema_version: Literal[8] = 8
    study_type: Literal['causal-film-1d'] = 'causal-film-1d'
    interface_sampling: Literal['native-block','tangential-cell-average'] = Field(
        default='native-block', exclude_if=lambda v:v=='native-block')
    heat_flow: FilmHeatSettings | None = Field(default=None,exclude_if=lambda v:v is None)
    film_object_id: str = Field(pattern=r'^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$')
    wavelength_min_um: float = Field(1.42,ge=.5,le=3.)
    wavelength_max_um: float = Field(1.68,ge=.5,le=3.)
    frequency_points: int=Field(9,ge=3,le=33)
    resolution: int=Field(192,ge=16,le=320)
    after_source_fs: float=Field(480.,ge=80.,le=1500.)
    pml_um: float=Field(1.,ge=.5,le=1.25)
    solver: Literal['meep']
    device: Literal['cpu']


class FilmStudy(FilmSettings):
    geometry: dict

    def layout(self):
        cells=round(self.resolution*self.geometry['domain']['z'])
        width=2*(1/self.wavelength_min_um-1/self.wavelength_max_um)
        # Gaussian source support: 2*cutoff/fwidth. Round up to one additional time step.
        steps=math.ceil((12/width+self.after_source_fs*.299792458)*2*self.resolution)+2
        return {'cells':cells,'maximum_steps_per_stage':steps,'stage_count':2,
                'planning_memory_mib':max(1.,round(cells*(640+128*self.frequency_points)/2**20,2))}

    @model_validator(mode='after')
    def physically_supported(self):
        self.geometry=validate_geometry(self.geometry)
        g=self.geometry
        if len(g['objects'])!=1 or g.get('components') or g.get('connections'):
            raise ValueError('One homogeneous full-XY box is required for the infinite planar-film approximation.')
        film=g['objects'][0];domain=g['domain']
        if (film['id']!=self.film_object_id or film['kind']!='box' or any(abs(v)>EPS for v in film['position'].values())
                or film['rotation_deg']!=0 or any(abs(film['size'][a]-domain[a])>EPS for a in 'xy')
                or abs(domain['z']-8)>EPS or not .05<=film['size']['z']<=1.5):
            raise ValueError('Use a centered full-XY unrotated film of thickness 0.05–1.5 µm in an 8 µm z cell.')
        material=next((m for m in g.get('materials',[]) if m['id']==film.get('material_id')),None)
        if not material or material['model']!='lorentz':
            raise ValueError('Assign the actual passive Lorentz material to the selected film.')
        lo,hi=material['valid_band_um']
        if not lo<=self.wavelength_min_um<self.wavelength_max_um<=hi:
            raise ValueError('Use increasing wavelengths entirely inside the declared material band.')
        f0,f1=1/self.wavelength_max_um,1/self.wavelength_min_um
        if self.heat_flow and self.interface_sampling!='native-block':
            raise ValueError('The spatial heating probe currently requires native-block interface sampling.')
        if self.heat_flow and self.heat_flow.wavelength_index>=self.frequency_points:
            raise ValueError('Select an existing spectral bin for monochromatic heating.')
        if not .035<=(f1-f0)/((f1+f0)/2)<=.35:
            raise ValueError('Use a 3.5–35% frequency span for the broadband pulse.')
        if self.resolution*film['size']['z']<6 or self.resolution*self.pml_um<8:
            raise ValueError('Resolve the film with at least six cells and each absorbing layer with eight.')
        fractions=[j/128 for j in range(129)]
        probes=[f0+(f1-f0)*s for s in fractions]
        probes.extend(p['resonance_per_um'] for p in material['poles'] if f0<=p['resonance_per_um']<=f1)
        for f in probes:
            w=min(self.wavelength_max_um,max(self.wavelength_min_um,1/f))
            nk=evaluate_material(material,w)
            if w*self.resolution/max(1.,nk['n'],nk['k'])<10.:
                raise ValueError('Refine the mesh: at least ten cells per material wave or attenuation wavelength are required.')
        if any(max(p['resonance_per_um'],p['gamma_per_um'])*.5/self.resolution>.1 for p in material['poles']):
            raise ValueError('Refine the time step to resolve each Lorentz oscillator frequency and damping rate.')
        return self


def example_film():
    material=dict(id='synthetic-lorentz',name='Synthetic passive Lorentz dielectric',model='lorentz',
        reference_wavelength_um=1.55,epsilon_inf=2.25,poles=[dict(delta_epsilon=.8,resonance_per_um=.81,gamma_per_um=.06)],
        valid_band_um=[1.35,1.75],source='Synthetic oscillator for independent normal-incidence Maxwell verification.',
        notes='One passive pole for the entire qualified band; no experimental material fit.')
    film=dict(id='film',name='Planar film',kind='box',visible=True,position=dict(x=0.,y=0.,z=0.),
        size=dict(x=2.,y=2.,z=.5),radius=1.,inner_radius=0.,rotation_deg=0.,material_id=material['id'],
        refractive_index=evaluate_material(material,1.55)['n'])
    geometry=dict(schema='isophotonix-geometry',schema_version=2,units='um',mode='draft-3d',
        name='Passive Lorentz film in vacuum',domain=dict(x=2.,y=2.,z=8.),objects=[film],components=[],materials=[material])
    return FilmStudy(film_object_id='film',geometry=geometry,solver='meep',device='cpu')


def example_film_heat():
    config=example_film().model_dump()
    config['heat_flow']=dict(wavelength_index=4,irradiance_w_m2=2e8,conductivity_w_m_k=1.4,
                             front_temperature_k=300.,rear_temperature_k=300.)
    return FilmStudy.model_validate(config)
