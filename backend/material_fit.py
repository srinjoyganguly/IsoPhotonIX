"""Fit bounded passive Lorentz permittivity using training samples only and fixed held-out wavelengths."""
from itertools import combinations, product
from pathlib import Path
from typing import Literal
import hashlib
import math
import json

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .geometry_draft import evaluate_material, validate_material


class OpticalTable(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', allow_inf_nan=False)
    name: str = Field(min_length=1, max_length=64)
    source: str = Field(min_length=1, max_length=900)
    wavelength_um: list[float] = Field(min_length=11, max_length=256)
    n: list[float] = Field(min_length=11, max_length=256)
    k: list[float] = Field(min_length=11, max_length=256)
    temperature_K: float | None = Field(default=None, gt=0, le=3000)
    transcription: str | None = Field(default=None, max_length=1000)
    transcription_sha256: str | None = Field(default=None, pattern=r'^[a-f0-9]{64}$')
    data_license: str | None = Field(default=None, max_length=80)

    @model_validator(mode='after')
    def optical_samples(self):
        w,n,k = (np.asarray(a) for a in (self.wavelength_um,self.n,self.k))
        if n.shape != w.shape or k.shape != w.shape:
            raise ValueError('Every wavelength needs a paired n and k sample.')
        if np.any(np.diff(w)<=0) or w[0]<.2 or w[-1]>5. or np.any(n<=0) or np.any(n>20) or np.any(k<0) or np.any(k>20):
            raise ValueError('Use increasing vacuum wavelengths from 0.2 to 5 µm and finite passive optical constants.')
        return self


class FitLimits(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', allow_inf_nan=False)
    max_abs_n: float = Field(default=.01, gt=0., le=.5)
    max_abs_k: float = Field(default=.0005, gt=0., le=.5)
    max_relative_k: float = Field(default=.15, gt=0., le=1.)


class FitRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', allow_inf_nan=False)
    table: OpticalTable
    limits: FitLimits = Field(default_factory=FitLimits)
    max_poles: int = Field(default=2, ge=1, le=2)
    method: Literal["fixed-dictionary","continuous-variable-projection"] = "fixed-dictionary"
    weighting: Literal["absolute","absolute-and-relative"] = "absolute"


def example_table(dataset='silicon-295K'):
    root = Path(__file__).resolve().parents[1]
    files = {'silicon-295K':'silicon-295K.json', 'green-300K':'green-control.json',
             'jellison-room-temperature':'jellison-room-temperature.json'}
    if dataset not in files:
        raise ValueError('Choose an available optical table.')
    return json.loads((root/'examples/material-fit'/files[dataset]).read_bytes())


def _bounded_fit(matrix, values):
    """Enumerate the faces of a one-to-three-dimensional box; rank only feasible least-squares solutions."""
    count = matrix.shape[1]
    bounds = np.array([(1.,20.), *[(1e-8,20.)]*(count-1)])
    best = None
    for mask in product((0,-1,1),repeat=count):
        free = np.array(mask)==0
        fixed = ~free
        x = np.where(np.array(mask)<0, bounds[:,0], bounds[:,1])
        if free.any():
            rhs = values-matrix[:,fixed]@x[fixed]
            solution,_,rank,_ = np.linalg.lstsq(matrix[:,free],rhs,rcond=None)
            if rank!=int(free.sum()) or np.any(solution<bounds[free,0]) or np.any(solution>bounds[free,1]):
                continue
            x[free]=solution
        residual = matrix@x-values
        score = float(residual@residual)
        if best is None or score<best[0]:
            best=(score,x.copy())
        if not fixed.any() and best is not None:
            # Feasible unconstrained least squares is the constrained optimum on this face set.
            return best
    return best


def fit_table(request):
    spec=FitRequest.model_validate(request)
    table,limits=spec.table,spec.limits
    waves=np.asarray(table.wavelength_um);n=np.asarray(table.n);k=np.asarray(table.k)
    hold=(np.arange(len(waves))%3==1)
    hold[[0,-1]]=False
    train=~hold
    if hold.sum()<3:
        raise ValueError('Provide at least three interior held-out samples.')
    f=1./waves
    optical=(n+1j*k)**2
    # Propagate the chosen numerical tolerances through epsilon=(n+ik)^2. These are residual
    # weights; they are not experimental measurement uncertainties or statistical confidence.
    real_scale=2*np.maximum(n[train],1e-9)*limits.max_abs_n
    imag_scale=2*np.maximum(n[train],1e-9)*limits.max_abs_k
    if spec.weighting == 'absolute-and-relative':
        positive = k[train] > 1e-4
        imag_scale[positive] = 2*n[train][positive]*np.minimum(limits.max_abs_k, limits.max_relative_k*k[train][positive])
    target=np.r_[optical.real[train]/real_scale,optical.imag[train]/imag_scale]
    poles=[(a*f.max(),b*a*f.max()) for a in (1.04,1.12,1.30,1.6,2.,2.6,3.3) for b in (.001,.012,.06)
           if .05<=a*f.max()<=5 and .0001<=b*a*f.max()<=5]
    if not poles:
        raise ValueError('No supported passive oscillator outside this high-frequency edge. Choose another measured band.')
    basis=np.array([p**2/(p**2-f**2-1j*g*f) for p,g in poles])
    best=None
    for size in range(1,spec.max_poles+1):
        for ids in combinations(range(len(poles)),size):
            if len({poles[i][0] for i in ids})!=size:
                continue
            columns=np.column_stack([np.ones(len(f)),*[basis[i] for i in ids]])
            a=np.vstack([columns.real[train]/real_scale[:,None],columns.imag[train]/imag_scale[:,None]])
            cond=float(np.linalg.cond(a / np.linalg.norm(a,axis=0)))
            if not np.isfinite(cond) or cond>1e8:continue
            score,coeff=_bounded_fit(a,target)
            if best is None or score < best[0]-32*np.finfo(float).eps*max(1.,score,best[0]):
                best=(score,ids,coeff,cond)
    if best is None:
        raise ValueError('The measured band cannot identify a well-conditioned passive model from the available poles.')
    score,ids,coeff,cond=best
    fingerprint=hashlib.sha256(json.dumps(table.model_dump(exclude_none=True),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    model_key = json.dumps([fingerprint, spec.weighting, spec.max_poles, coeff.tolist(), [poles[i] for i in ids]],allow_nan=False).encode()
    model_id = hashlib.sha256(model_key).hexdigest()[:16]
    material=validate_material(dict(id='fitted-'+model_id,name=table.name+' fit',model='lorentz',source=table.source,
        reference_wavelength_um=float(waves[len(waves)//2]),epsilon_inf=float(coeff[0]),
        valid_band_um=[float(waves[0]),float(waves[-1])],
        poles=[dict(delta_epsilon=float(v),resonance_per_um=float(poles[i][0]),gamma_per_um=float(poles[i][1])) for i,v in zip(ids,coeff[1:],strict=True)],
        notes='Positive, band-limited Lorentz representation. Original optical table SHA-256 '+fingerprint+'; compare withheld n and k before use.'))
    fitted=[evaluate_material(material,float(w)) for w in waves]
    predicted_n=np.array([x['n'] for x in fitted]);predicted_k=np.array([x['k'] for x in fitted])
    abs_n,abs_k=abs(predicted_n-n),abs(predicted_k-k)
    significant=hold & (k>1e-4)
    relative=float(max(abs_k[significant]/k[significant])) if significant.any() else None
    errors=dict(max_abs_n=float(max(abs_n[hold])),max_abs_k=float(max(abs_k[hold])),max_relative_k=relative)
    checks=dict(abs_n=errors['max_abs_n']<=limits.max_abs_n,abs_k=errors['max_abs_k']<=limits.max_abs_k,
                relative_k=relative<=limits.max_relative_k if relative is not None else None)
    qualified=all(v for v in checks.values() if v is not None)
    return dict(schema='isophotonix-passive-table-fit-v1',material=material,table_sha256=fingerprint,temperature_K=table.temperature_K,
                limits=limits.model_dump(),max_poles=spec.max_poles,weighting=spec.weighting,qualified=qualified,checks=checks,held_out_errors=errors,
                weighted_training_sum_squares=score,normalized_design_condition=cond,relative_k_floor=1e-4,
                samples=[dict(wavelength_um=float(w),n=float(n[i]),k=float(k[i]),fit_n=float(predicted_n[i]),fit_k=float(predicted_k[i]),
                              held_out=bool(hold[i]),relative_k_eligible=bool(significant[i])) for i,w in enumerate(waves)],
                scope='Isotropic passive optical constants within the tabulated band. Fixed candidate poles lie above its highest frequency. Holdouts check interpolation within this table; absorption close to zero requires an absolute error criterion.')


class FitOrigin(BaseModel):
    """Original fit inputs travel with the editable design independently of later geometry edits."""
    model_config = ConfigDict(strict=True, extra='forbid')
    inputs: FitRequest
    material_id: str = Field(min_length=1, max_length=80)
    material_sha256: str = Field(pattern=r'^[a-f0-9]{64}$')
    exploratory_override: bool


def fit_optical_table(request):
    spec = FitRequest.model_validate(request)
    if spec.method == 'continuous-variable-projection':
        from .material_fit_refinement import fit_table_refined
        return fit_table_refined(spec)
    return {**fit_table(spec), 'method':spec.method}


def material_digest(material):
    return hashlib.sha256(json.dumps(material,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def original_material(project,material_id=None):
    origins=([project.material_fit] if project.material_fit else [])+project.material_library
    if not origins:raise ValueError('This project has no measured optical table attached.')
    origin=origins[0] if material_id is None else next((r for r in origins if r.material_id==material_id),None)
    if origin is None:raise ValueError('Choose a material present in the project library.')
    current=next((mat for mat in project.geometry.get('materials',[]) if mat['id']==origin.material_id),None)
    fit=fit_optical_table(origin.inputs)
    saved_match=current is not None and material_digest(current)==origin.material_sha256
    optical_match=False
    if saved_match and current['model']=='lorentz':
        try:
            native=[evaluate_material(current,s['wavelength_um']) for s in fit['samples']]
            optical_match=all(np.allclose([m[key] for m in native],[s['fit_'+key] for s in fit['samples']],
                                          rtol=1e-7,atol=1e-10) for key in ('n','k'))
        except ValueError:
            pass
    match=saved_match and optical_match and origin.exploratory_override==(not fit['qualified'])
    return {'current_material_matches_original':bool(match),'material_present':current is not None,
            'original_material_sha256':origin.material_sha256,'exploratory_override':origin.exploratory_override,
            'fit':fit}


def fitted_record(request,allow_failed_fit):
    if type(allow_failed_fit) is not bool:
        raise ValueError('The exploratory override must be an explicit boolean.')
    spec=FitRequest.model_validate(request)
    result=fit_optical_table(spec)
    if not result['qualified'] and not allow_failed_fit:
        failures = ', '.join(key for key,state in result['checks'].items() if state is False)
        raise ValueError('The held-out fit failed '+failures+'. Inspect the residuals and explicitly select exploratory use to continue.')
    mat = result['material'].copy()
    mat['notes'] += ' Weighting: '+result['weighting']+'. Held-out fit '+('passed.' if result['qualified'] else 'FAILED; exploratory use only.')
    mat['notes'] += ' Held-out errors and criteria: '+json.dumps({'errors':result['held_out_errors'],'limits':result['limits']},sort_keys=True)
    return mat,FitOrigin(inputs=spec,material_id=mat['id'],material_sha256=material_digest(mat),
                         exploratory_override=not result['qualified'])


def assign_fitted_material(project,inputs,object_ids,*,allow_failed_fit=False):
    from .project import normalize_project
    prior=normalize_project(project.model_dump() if hasattr(project,'model_dump') else project)
    if not isinstance(object_ids,(tuple,list)) or not 1<=len(object_ids)<=128 or not all(isinstance(i,str) for i in object_ids):
        raise ValueError('Select one or more existing geometry solids.')
    chosen=set(object_ids)
    if len(chosen)!=len(object_ids) or not chosen<={o['id'] for o in prior.geometry['objects']}:
        raise ValueError('Each selected solid must exist and appear exactly once.')
    mat,origin=fitted_record(inputs,allow_failed_fit)
    value=prior.model_dump();scene=value['geometry'];library=scene.setdefault('materials',[])
    active=next((m for m in library if m['id']==origin.material_id),None)
    if active is None:library.append(mat)
    elif material_digest(active)!=origin.material_sha256:
        raise ValueError('The existing material with this ID was edited. Preserve it under its own material ID first.')
    existing=([prior.material_fit] if prior.material_fit else [])+prior.material_library
    previous=next((r for r in existing if r.material_id==origin.material_id),None)
    if previous is None:value.setdefault('material_library',[]).append(origin.model_dump())
    elif previous!=origin:raise ValueError('The saved origin for this material differs from the imported fit.')
    for component in scene.get('components',[]):
        members=set(component['object_ids'])
        if members & chosen:
            if not members <= chosen:
                raise ValueError('Select every solid in this component or convert it to editable solids before assigning only one member.')
            component['material_id']=mat['id']
    n=evaluate_material(mat,mat['reference_wavelength_um'])['n']
    for obj in scene['objects']:
        if obj['id'] in chosen:obj.update(material_id=mat['id'],refractive_index=n)
    scene['schema_version']=2
    scene.setdefault('components',[])
    value['schema_version']=2
    return normalize_project(value)


def ridge_from_fit(inputs,*,target,wavelength_um=.95,allow_failed_fit=False):
    """Create an editable, finite 550 × 200 × 170 nm ridge with a physical dipole and probe."""
    from .layout_study import LayoutStudy
    from .project import normalize_project
    routes={'meep/cpu':('meep','cpu'),'fdtdx/cpu':('fdtdx','cpu'),'fdtdx/gpu':('fdtdx','gpu')}
    if target not in routes:raise ValueError('Choose an explicit local target for the finite ridge.')
    solver,device=routes[target]
    material,origin=fitted_record(inputs,allow_failed_fit)
    optical=evaluate_material(material,wavelength_um)
    largest_index=max(optical['n'],optical['k'],math.sqrt(material['epsilon_inf']))
    courant=.5 if solver=='meep' else .99/math.sqrt(3)
    fastest_pole=max(max(p['resonance_per_um'],p['gamma_per_um']) for p in material['poles'])
    # Multiples of ten retain the exact box and PML lengths on the native grid.
    resolution=max(40,10*math.ceil(max(largest_index/wavelength_um,fastest_pole*courant)))
    reference=evaluate_material(material,material['reference_wavelength_um'])
    ridge=dict(id='ridge',name='Finite optical ridge',kind='box',visible=True,
               position=dict(x=0.,y=0.,z=0.),size=dict(x=.55,y=.20,z=.17),
               radius=.21,inner_radius=0.,rotation_deg=0.,refractive_index=reference['n'],material_id=material['id'])
    scene=dict(schema='isophotonix-geometry',schema_version=2,units='um',mode='draft-3d',
               name='Measured material ridge',domain=dict(x=2.4,y=2.,z=2.),objects=[ridge],materials=[material],components=[])
    cfg=LayoutStudy(geometry=scene,wavelength_um=wavelength_um,resolution=resolution,duration_fs=15.,
                    pml_um=.5,source_um=dict(x=-.18,y=.02,z=0.),solver=solver,device=device,
                    field_probe_um=dict(x=.18,y=.025,z=.015))
    project=normalize_project(cfg.model_dump()).model_dump()
    project.update(name='Measured material ridge',schema_version=2,material_library=[origin.model_dump()])
    project=normalize_project(project)
    project.compile()
    return project


def film_from_fit(request, *, thickness_um=.35, resolution=128, wavelengths=None, allow_failed_fit=False, interface_sampling='native-block'):
    from .causal_film import FilmStudy,example_film
    from .project import normalize_project
    if wavelengths is not None and (not isinstance(wavelengths,(tuple,list)) or len(wavelengths)!=2):
        raise ValueError('Specify exactly two wavelength bounds.')
    mat,origin=fitted_record(request,allow_failed_fit)
    lo,hi=mat['valid_band_um']
    edges=wavelengths or (lo,hi)
    cfg=example_film().model_dump()
    cfg.update(interface_sampling=interface_sampling,wavelength_min_um=edges[0],wavelength_max_um=edges[1],resolution=resolution)
    geo=cfg['geometry']
    geo['name']='Film with fitted optical constants'
    geo['materials']=[mat]
    solid=geo['objects'][0];solid.update(material_id=mat['id'],refractive_index=evaluate_material(mat,mat['reference_wavelength_um'])['n'])
    solid['size']['z']=thickness_um
    project = normalize_project(FilmStudy.model_validate(cfg).model_dump()).model_dump()
    project['material_fit']=origin.model_dump()
    return normalize_project(project)
