"""Bounded continuous passive poles identified from training wavelengths only. All fitting is local NumPy."""
from itertools import combinations
import hashlib
import json

import numpy as np

from .geometry_draft import evaluate_material, validate_material
from .material_fit import FitRequest, _bounded_fit

CONDITION_LIMIT=1.e8
START_SEPARATION=.18
MAX_ITERATIONS=350
MAX_STARTS=4


def _scaled_condition(matrix):
    norms=np.linalg.norm(matrix,axis=0)
    if np.any(norms==0):return float('inf')
    return float(np.linalg.cond(matrix/norms))


class _TrainingProblem:
    """The optimizer holds training values only. Wavelengths are vacuum µm."""
    def __init__(self,waves,n,k,limits,weighting):
        self.f=1./waves
        self.fmax=float(np.max(self.f))
        self.low=max(.05,1.01*self.fmax)
        self.high=min(5.,4*self.fmax)
        if self.low>=self.high:raise ValueError('No supported continuous pole interval above the training frequency band.')
        self.log0=np.log([self.low,1e-4])
        self.span=np.log([self.high,.3])-self.log0
        self.w_real=1/(2*n*limits.max_abs_n)
        scale=np.full_like(n,limits.max_abs_k)
        if weighting=='absolute-and-relative':
            significant=k>1e-4
            scale[significant]=np.minimum(scale[significant],limits.max_relative_k*k[significant])
        self.w_imag=1/(2*n*scale)
        self.target=self.weight((n+1j*k)**2)[:,0]
        self.evaluations=0

    def weight(self,array):
        x=np.asarray(array)
        if x.ndim==1:x=x[:,None]
        return np.vstack((self.w_real[:,None]*x.real,self.w_imag[:,None]*x.imag))

    def parameters(self,coordinates):
        pairs=np.exp(self.log0+coordinates.reshape(-1,2)*self.span)
        return pairs[:,0],pairs[:,0]*pairs[:,1]

    def evaluate(self,z):
        self.evaluations+=1
        f0,gamma=self.parameters(z)
        if (np.any(gamma<.0001) or np.any(gamma>5) or np.any(np.diff(f0)<.005*self.fmax)):
            return None
        poles=f0**2/(f0**2-self.f[:,None]**2-1j*gamma*self.f[:,None])
        design=self.weight(np.column_stack((np.ones(len(self.f)),poles)))
        condition=_scaled_condition(design)
        if not np.isfinite(condition) or condition>CONDITION_LIMIT:return None
        score,coeff=_bounded_fit(design,self.target)
        return float(score),coeff,condition

    def dictionary(self,count):
        freqs=[k*self.fmax for k in (1.04,1.12,1.30,1.6,2.,2.6,3.3) if self.low<=k*self.fmax<=self.high]
        grid=[(f,g) for f in freqs for g in (.001,.012,.06) if .0001<=f*g<=5.]
        # A narrow admissible interval near the native upper bound can contain no dictionary frequency.
        if not grid:raise ValueError('No registered starting pole fits this wavelength band within native material bounds.')
        candidates=[]
        for seed in combinations(grid,count):
            if len({p[0] for p in seed})!=count:continue
            z=((np.log(seed)-self.log0)/self.span).ravel()
            trial=self.evaluate(z)
            if trial is not None:candidates.append((trial[0],z,trial))
        candidates.sort(key=lambda row:row[0])
        return candidates


def _refine(problem,start):
    # Classical Nelder–Mead. Project trials into the fixed log-parameter box and keep the original seed available.
    vertices=[start.copy()]
    for axis in range(len(start)):
        v=start.copy();v[axis]+=.06 if v[axis]+.06<=1. else -.06;vertices.append(v)
    def value(x):
        point=problem.evaluate(x)
        return point[0] if point is not None else float('inf')
    z=np.asarray(vertices);cost=np.array([value(v) for v in z])
    for _ in range(MAX_ITERATIONS):
        order=np.argsort(cost,kind='stable');z=z[order];cost=cost[order]
        if np.max(np.ptp(z,axis=0))<=1.e-8:break
        center=z[:-1].mean(axis=0)
        reflected=np.clip(center+(center-z[-1]),0.,1.)
        reflected_cost=value(reflected)
        if reflected_cost<cost[0]:
            expanded=np.clip(center+2.*(reflected-center),0.,1.)
            expansion_cost=value(expanded)
            if expansion_cost<reflected_cost:z[-1],cost[-1]=expanded,expansion_cost
            else:z[-1],cost[-1]=reflected,reflected_cost
        elif reflected_cost<cost[-2]:
            z[-1],cost[-1]=reflected,reflected_cost
        else:
            outside=reflected_cost<cost[-1]
            candidate=reflected if outside else z[-1]
            contracted=np.clip(center+.5*(candidate-center),0.,1.)
            contracted_cost=value(contracted)
            if contracted_cost<min(reflected_cost,cost[-1]) or (outside and contracted_cost==reflected_cost):
                z[-1],cost[-1]=contracted,contracted_cost
            else:
                z[1:]=.5*(z[0]+z[1:]);cost[1:]=[value(v) for v in z[1:]]
    best=z[int(np.argmin(cost))]
    return best,problem.evaluate(best)


def _better(proposed,existing):
    return existing is None or proposed<existing-32*np.finfo(float).eps*max(1.,proposed,existing)


def _optimize(problem,limit):
    winner=None;seed_loss=None;starts=0
    for count in range(1,limit+1):
        candidates=problem.dictionary(count)
        if not candidates:continue
        score,z,trial=candidates[0]
        seed_loss=score if seed_loss is None else min(seed_loss,score)
        if _better(score,None if winner is None else winner[0][0]):winner=(trial,z)
        used=[]
        for _,z,_ in candidates:
            if any(np.max(abs(z-prior))<START_SEPARATION for prior in used):continue
            used.append(z);starts+=1
            optimum,trial=_refine(problem,z)
            if trial is not None and _better(trial[0],winner[0][0]):winner=(trial,optimum)
            if len(used)==MAX_STARTS:break
    if winner is None:raise ValueError('No training-only candidate satisfies the bounded passive-model conditions.')
    return *winner,seed_loss,starts


def _sensitivity(problem,z,coeff):
    r,g=problem.parameters(z);f=problem.f[:,None];den=r**2-f**2-1j*g*f
    terms=r**2/den
    jac=[np.ones(len(f))]
    for j,s in enumerate(coeff[1:]):
        jac.extend([terms[:,j],s*(2*r[j]/den[:,j]-2*r[j]**3/den[:,j]**2),s*1j*r[j]**2*f[:,0]/den[:,j]**2])
    matrix=problem.weight(np.column_stack(jac));c=_scaled_condition(matrix)
    active=(np.any(z<=1e-7) or np.any(z>=1-1e-7) or abs(coeff[0]-1)<=1e-7
            or abs(coeff[0]-20)<=1e-7 or np.any(coeff[1:]<=1e-8+1e-7) or np.any(coeff[1:]>=20-1e-7)
            or np.any(g<=.0001*(1.+1e-7)) or np.any(g>=5.*(1.-1e-7))
            or np.any(np.diff(r)<=.005*problem.fmax*(1.+1e-7)))
    return {'normalized_full_jacobian_condition':c if np.isfinite(c) else None,'full_jacobian_rank':int(np.linalg.matrix_rank(matrix)),
            'parameter_count':len(jac),'active_bound':bool(active),
            'local_identifiability_gate':bool(not active and c<=CONDITION_LIMIT and np.linalg.matrix_rank(matrix)==len(jac)),
            'scope':'Local sensitivity of effective parameters. These coefficients do not identify microscopic transitions.'}


def fit_table_refined(request):
    """Fit a canonical material from the established v1 request and grade withheld n and k only after fitting."""
    spec=FitRequest.model_validate(request);t=spec.table;limits=spec.limits
    waves=np.asarray(t.wavelength_um);n=np.asarray(t.n);k=np.asarray(t.k)
    hold=np.arange(len(waves))%3==1;hold[[0,-1]]=False;train=~hold
    if hold.sum()<3:raise ValueError('Provide at least three interior held-out samples.')
    problem=_TrainingProblem(waves[train],n[train],k[train],limits,spec.weighting)
    (score,coeff,condition),z,seed_score,starts=_optimize(problem,spec.max_poles)
    r,g=problem.parameters(z)
    fingerprint=hashlib.sha256(json.dumps(t.model_dump(exclude_none=True),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    # Different weightings and pole budgets on one source table can yield different actual materials.
    coefficients={'source_sha256':fingerprint,'weighting':spec.weighting,'max_poles':spec.max_poles,
                  'epsilon_inf':float(coeff[0]),'resonances':r.tolist(),'dampings':g.tolist(),'strengths':coeff[1:].tolist()}
    model_digest=hashlib.sha256(json.dumps(coefficients,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    material=validate_material(dict(id='continuous-'+model_digest[:12],name=t.name+' fit',model='lorentz',source=t.source,
        reference_wavelength_um=float(waves[len(waves)//2]),epsilon_inf=float(coeff[0]),valid_band_um=[float(waves[0]),float(waves[-1])],
        poles=[dict(delta_epsilon=float(s),resonance_per_um=float(freq),gamma_per_um=float(damp)) for s,freq,damp in zip(coeff[1:],r,g,strict=True)],
        notes='Continuous passive effective poles fitted to training samples. Original optical table SHA-256 '+fingerprint+'.'))
    band=np.linspace(waves[0],waves[-1],257)
    f=(1./band)[:,None];permittivity=coeff[0]+np.sum(coeff[1:]*r**2/(r**2-f**2-1j*g*f),axis=1)
    pole_roots=np.array([root for freq,damp in zip(r,g) for root in np.roots([1.,1j*damp,-freq**2])])
    passive=bool(permittivity.imag.min()>=-1e-12 and np.all(pole_roots.imag<0.) and np.all(np.sqrt(permittivity).imag>=-1e-12))
    readings=[evaluate_material(material,float(w)) for w in waves]
    fitted_n=np.array([x['n'] for x in readings]);fitted_k=np.array([x['k'] for x in readings])
    en=abs(fitted_n-n);ek=abs(fitted_k-k);eligible=hold&(k>1e-4)
    relative=float(np.max(ek[eligible]/k[eligible])) if eligible.any() else None
    errors={'max_abs_n':float(max(en[hold])),'max_abs_k':float(max(ek[hold])),'max_relative_k':relative}
    checks={'abs_n':errors['max_abs_n']<=limits.max_abs_n,'abs_k':errors['max_abs_k']<=limits.max_abs_k,
            'relative_k':relative<=limits.max_relative_k if relative is not None else None,'passivity':passive}
    return {'schema':'isophotonix-passive-table-fit-v1','method':'continuous-variable-projection','material':material,'table_sha256':fingerprint,
            'temperature_K':t.temperature_K,'limits':limits.model_dump(),'max_poles':spec.max_poles,'weighting':spec.weighting,
            'qualified':all(v for v in checks.values() if v is not None),'checks':checks,'held_out_errors':errors,
            'weighted_training_sum_squares':score,'normalized_design_condition':condition,'relative_k_floor':1e-4,
            'refinement':{'initial_dictionary_training_sum_squares':seed_score,'selected_pole_count':len(r),'deterministic_starts':starts,
                'training_evaluations':problem.evaluations,'training_samples':int(np.sum(train)),'held_out_samples':int(np.sum(hold)),
                'passivity_samples':len(band),'minimum_imaginary_epsilon_in_band':float(permittivity.imag.min()),
                'largest_pole_imaginary_frequency_per_um':float(pole_roots.imag.max()),**_sensitivity(problem,z,coeff)},
            'samples':[{'wavelength_um':float(w),'n':float(n[i]),'k':float(k[i]),'fit_n':float(fitted_n[i]),'fit_k':float(fitted_k[i]),
                        'held_out':bool(hold[i]),'relative_k_eligible':bool(eligible[i])} for i,w in enumerate(waves)],
            'scope':'Band-limited passive isotropic interpolation of observational n and k. Individual effective poles have a separate sensitivity gate. No measured-film transmission or temperature dependence is inferred.'}
