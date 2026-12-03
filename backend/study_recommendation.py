"""Map a requested observable to geometry-checked local study models without probing or running a solver."""
from functools import lru_cache
from math import isclose
from typing import Literal

from pydantic import ValidationError

from .beamz_planar import example_planar
from .electrostatic_project import example_capacitance
from .eme_project import example_eme
from .geometry_draft import geometry_bounds
from .layout_study import example_layout
from .periodic_project import example_periodic_project
from .ports3d import example_ports3d
from .project import ProjectStudy, normalize_project
from .scalar_wave import example_wave
from .slab_modes import example_modes
from .strip_modes import strip_project


Quantity=Literal['fields','guided-transfer','guided-modes','diffraction','free-space','capacitance']
ROUTES={
    'fields':('waveguide-3d','layout-3d'),
    'guided-transfer':('waveguide-ports-3d','planar-eme','beamz-planar'),
    'guided-modes':('strip-vector-modes','slab-modes'),
    'diffraction':('periodic-te','periodic-tm','periodic-fdfd'),
    'free-space':('scalar-angular-spectrum',),
    'capacitance':('electrostatic-capacitance',),
}
# The form key opens the same editor as the corresponding New study button.
MODELS={
    'waveguide-3d':('guide','Native finite-height waveguide','Full-vector fields from the original Ey sheet or directed plane. The centered strip and optional substrate must have constant lossless indices. The excitation has no normalized modal ports.'),
    'layout-3d':('field','Finite 3D layout fields','A local Ey dipole samples the actual finite solids and surrounding dielectric. Passive Lorentz solids use Meep CPU or FDTDX CPU/NVIDIA with a physical probe. Rotated uniaxial tensors require Meep CPU. A field snapshot does not measure modal transmission.'),
    'waveguide-ports-3d':('modal','Finite-height two-port scattering','Launch the fundamental guided mode in both directions. Admit an axis-aligned straight guide or a centered interruption with matching lossless rectangular rails. The native solver defines both reference planes and apertures.'),
    'planar-eme':('eme','Planar eigenmode expansion','Match forward, backward and evanescent TE modes in contiguous dielectric sections. The transverse walls are perfect conductors. The structure is uniform along z. The two reference planes must be inside terminal sections.'),
    'beamz-planar':('beamz','Planar guided-pulse transfer','Launch a scalar Ez pulse between straight terminal guides and compare with a matched straight reference. Material and geometry are invariant along z. The measured forward transfer and input reflection use one launch.'),
    'strip-vector-modes':('vector','Finite strip vector mode','Solve the full electric and magnetic transverse fields of a single finite-width, finite-height guide. MPB returns effective index, electric mode area and a confinement check.'),
    'slab-modes':('modes','Symmetric dielectric slab modes','Find bound TE or TM modes of one centered, lossless slab with homogeneous cladding. The cross section varies along y, with propagation along x and invariance along z. Check the stored cutoff and boundary diagnostics.'),
    'periodic-te':('periodic','Periodic TE diffraction','Illuminate a periodic x–z dielectric cell with TE polarization (Ey). Each bar spans y. The signed orders resolve power in the exterior media. Finite-beam and fiber coupling require different observables.'),
    'periodic-fdfd':('periodic','Finite-difference TE diffraction','Solve the scalar Ey field on a periodic dielectric grid with outgoing exterior channels. Studio retains signed order amplitudes and powers at the material faces. This CPU study covers lossless rectangular layers and incidence within 45 degrees.'),
    'periodic-tm':('periodic','Periodic TM diffraction','Illuminate a periodic x–z dielectric cell with TM polarization (Hy). Each bar spans y. Magnetic-field amplitudes and normal power use the TM convention.'),
    'scalar-angular-spectrum':('wave','Homogeneous scalar wave propagation','Propagate a scalar beam or pupil field between specified planes in one homogeneous medium. The transverse sampling, pupil extent and free-space distances must pass the wave model.'),
    'electrostatic-capacitance':('electrostatic','Electrostatic capacitance per length','Use electrode potentials and the static dielectric cross section in y–z, invariant along x. Static relative permittivity must be specified independently for every dielectric. The result is capacitance per unit length.'),
}
FACTORIES={'layout-3d':example_layout,'waveguide-ports-3d':example_ports3d,'planar-eme':example_eme,
           'beamz-planar':example_planar,'slab-modes':example_modes,'strip-vector-modes':strip_project,'periodic-te':lambda:example_periodic_project('te'),
           'periodic-tm':lambda:example_periodic_project('tm'),'scalar-angular-spectrum':example_wave,
           'electrostatic-capacitance':example_capacitance}


class PortBindingNeeded(ValueError):
    """The model can be considered once the user identifies ambiguous physical terminals."""


@lru_cache(maxsize=len(FACTORIES))
def _starter_settings(kind):
    example=FACTORIES[kind]()
    project=normalize_project(example.model_dump() if hasattr(example,'model_dump') else example)
    return project.studies[0].settings.model_dump()


def _trial(project,kind):
    """Use the example's numerical controls and the actual scene, without creating a project study."""
    settings=dict(_starter_settings(kind))
    solids=project.geometry['objects'];ids=[obj['id'] for obj in solids]
    if kind=='layout-3d':
        if not ids:raise ValueError('Add a finite solid to inspect a device field, or choose free-space propagation for an empty bench.')
        materials={m['id']:m for m in project.geometry.get('materials',[])}
        causal=any(materials.get(obj.get('material_id'),{}).get('model') in ('lorentz','uniaxial') for obj in solids)
        settings.update(source_um=dict(x=-.8,y=-.17,z=0.) if causal else dict(x=0.,y=0.,z=0.),
                        resolution=24 if causal else 16,duration_fs=45. if causal else 35.,
                        pml_um=.5 if causal else .75,interface_sampling='cell-center' if causal else 'yee-average')
        if causal:settings['field_probe_um']=dict(x=.75,y=.15,z=0.)
    elif kind=='waveguide-ports-3d':
        domain=project.geometry['domain']
        # The native substrate fills both lateral spans and reaches the bottom of the 3D domain.
        bases=[obj['id'] for obj in solids if obj['kind']=='box' and abs(obj['rotation_deg'])<=1e-8
               and all(isclose(obj['size'][axis],domain[axis],abs_tol=1e-8,rel_tol=0) for axis in ('x','y'))
               and obj['position']['z']<0 and isclose(geometry_bounds(obj)['min']['z'],-domain['z']/2,abs_tol=1e-8,rel_tol=0)]
        if len(bases)>1:raise PortBindingNeeded('Several boxes could be the substrate. Bind the intended substrate and rails in the two-port form.')
        substrate=bases[0] if bases else None
        rails=sorted((obj for obj in solids if obj['id']!=substrate),key=lambda obj:obj['position']['x'])
        if not rails:raise ValueError('Add a straight core and identify its two end faces.')
        if len(rails)>3:raise ValueError('The finite-height two-port model admits at most three collinear rails and one substrate.')
        settings.update(core_object_ids=[obj['id'] for obj in rails],substrate_object_id=substrate)
    elif kind=='planar-eme':
        if not ids:raise ValueError('Add contiguous longitudinal dielectric sections before defining reference planes.')
        settings['section_object_ids']=[obj['id'] for obj in sorted(solids,key=lambda obj:obj['position']['x'])]
    elif kind=='beamz-planar':
        if not ids:raise ValueError('Add a guided input and output rail before choosing the launch and sampling planes.')
        half=project.geometry['domain']['x']/2
        for key,edge,face in [('input_core_object_id','min',-half),('output_core_object_id','max',half)]:
            ends=[obj['id'] for obj in solids if obj['kind']=='box' and abs(obj['rotation_deg'])<=1e-9
                  and isclose(geometry_bounds(obj)[edge]['x'],face,abs_tol=1e-8,rel_tol=0)]
            if not ends:raise ValueError('A rectangular terminal strip must reach each outer x face.')
            if len(ends)>1:raise PortBindingNeeded('More than one strip reaches this outer x face. Choose the input and output strip IDs in the guided-pulse form.')
            settings[key]=ends[0]
    elif kind=='strip-vector-modes':
        if len(ids)!=1:raise ValueError('Choose one centered rectangular strip with uniform cladding.')
        settings['core_object_id']=ids[0]
    elif kind=='slab-modes':
        if len(ids)!=1:raise ValueError('Use one centered, homogeneous slab core and its cladding.')
        settings['core_object_id']=ids[0]
    elif kind=='scalar-angular-spectrum':
        domain=project.geometry['domain']
        if max(settings['distances_um'])>domain['z']:
            settings['distances_um']=[0.,domain['z']/2,domain['z']]
        settings['waist_um']=min(settings['waist_um'],min(domain['x'],domain['y'])/8)
    elif kind=='electrostatic-capacitance':
        # A neutral test dielectric checks the geometric mesh fit. No static values are assigned to the project.
        settings['static_epsilon_by_id']={key:1. for key in ids}
    return ProjectStudy(id='measurement-preview',name='Geometry check',settings=settings)


def _facts(config):
    kind=config.study_type
    if kind=='waveguide-ports-3d':
        layout=config.layout()
        return [f"Reference planes at x = {layout['port_1_x_um']:g} and {layout['port_2_x_um']:g} µm.",
                f"Physical gap {config.gap_um:g} µm. Aperture {layout['aperture_y_um']:g} × {layout['aperture_z_um']:g} µm."]
    if kind=='planar-eme':
        return [f'{len(config.section_object_ids)} sections. Reference planes at {config.left_plane_x_um:g} and {config.right_plane_x_um:g} µm.']
    if kind=='strip-vector-modes':
        layout=config.layout()
        return [f"Core {config.core_object_id}: {layout['width_um']:g} × {layout['height_um']:g} µm.",
                f"{config.family} mode in cladding of index {config.cladding_index:g}."]
    if kind=='slab-modes':
        return [f'Core {config.core_object_id}. {config.polarization} polarization and {config.mode_count} requested modes.']
    if kind=='periodic-fdfd':
        nz,nx=config.layout()['grid_shape']
        return [f'Period {config.period_um:g} µm. Native z × x grid {nz} × {nx}.',
                f'{len(config.wavelength_um)} wavelength samples at {config.incidence_deg:g}° incidence.']
    if kind in ('periodic-te','periodic-tm'):
        return [f'Period {config.period_um:g} µm. {2*config.half_orders+1} retained Fourier orders.']
    if kind=='beamz-planar':
        return [f'Input guide {config.input_core_object_id}, output guide {config.output_core_object_id}.']
    if kind=='scalar-angular-spectrum':
        return [f'{config.points_x} × {config.points_y} transverse samples. {len(config.distances_um)} observation planes.']
    if kind=='electrostatic-capacitance':
        return [f'{config.ny} × {config.nz} transverse cells. Electrode difference {config.top_V-config.bottom_V:g} V.']
    if kind=='waveguide-3d':return [f'Finite core {config.core.size.y:g} × {config.core.size.z:g} µm.']
    return [f'{len(config.geometry["objects"])} solids. Source ({config.source_um.x:g}, {config.source_um.y:g}, {config.source_um.z:g}) µm.']


def _reason(error):
    if isinstance(error,ValidationError):
        issue=error.errors(include_url=False)[0]
        return str(issue['msg']).removeprefix('Value error, ')
    return str(error)


def recommend(project,quantity:Quantity):
    if quantity not in ROUTES:raise ValueError('Choose a supported physical quantity.')
    saved=[s for s in project.studies if s.settings.study_type in ROUTES[quantity]]
    items=[]
    def entry(kind,study=None):
        form,title,limits=MODELS[kind]
        row={'study_type':kind,'form':form,'title':title,'limits':limits,'study_id':study.id if study else None,
             'study_name':study.name if study else None,'target':({'solver':study.settings.solver,'device':study.settings.device} if study else None)}
        try:
            if study:cfg=project.compile(study.id)
            else:
                trial=_trial(project,kind)
                cfg=project.model_copy(update={'schema_version':2,'studies':[trial]}).compile(trial.id)
            row.update(status='saved-admitted' if study else 'configure',facts=_facts(cfg),reason=None)
            if not study:
                row['bindings']={key:value for key,value in trial.settings.model_dump().items() if key in
                                 ('core_object_ids','substrate_object_id','input_core_object_id','output_core_object_id','distances_um','waist_um')}
        except PortBindingNeeded as error:
            row.update(status='select-bindings',facts=[],reason=str(error))
        except (TypeError,ValueError,KeyError) as error:
            row.update(status='saved-needs-edit' if study else 'preview-rejected',facts=[],reason=_reason(error))
        return row
    for study in saved:items.append(entry(study.settings.study_type,study))
    already={study.settings.study_type for study in saved}
    for kind in ROUTES[quantity]:
        if kind not in already and kind in FACTORIES:items.append(entry(kind))
    order={'saved-admitted':0,'configure':1,'saved-needs-edit':2,'select-bindings':3,'preview-rejected':4}
    items.sort(key=lambda row:order[row['status']])
    return {'quantity':quantity,'routes':items,'solid_count':len(project.geometry['objects']),'solver_started':False}
