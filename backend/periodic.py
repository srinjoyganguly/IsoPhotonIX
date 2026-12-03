"""Fourier-modal scattering of lossless 1D-periodic lamellar stacks under TE or TM incidence.

All lengths are in micrometres; depth increases from the incident to the exit medium.
TE uses the electric field along the bars; TM uses the magnetic field along them. With exp(-i omega t),
positive longitudinal phase represents forward propagation. Input and output waves
are referenced to the two exterior faces of the finite stack.
"""
import math
import time

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing import Literal


class _Strict(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False, strict=True)


class GratingLayer(_Strict):
    thickness_um: float = Field(gt=0, le=25)
    ridge_index: float = Field(ge=1, le=8)
    groove_index: float = Field(ge=1, le=8)
    fill: float = Field(ge=0, le=1)
    centre_fraction: float = Field(default=0, ge=-.5, le=.5)


class PeriodicTE(_Strict):
    study_type: Literal['periodic-te','periodic-tm'] = 'periodic-te'
    schema_version: Literal[9] = 9
    solver: Literal['fourier-modal'] = 'fourier-modal'
    period_um: float = Field(gt=.02, le=50)
    top_index: float = Field(ge=1, le=8)
    bottom_index: float = Field(ge=1, le=8)
    incidence_deg: float = Field(default=0, ge=-80, le=80)
    wavelength_um: list[float] = Field(min_length=1, max_length=65)
    half_orders: int = Field(ge=1, le=63)
    field_wavelength_index: int | None = Field(default=None, ge=0)
    layers: list[GratingLayer] = Field(min_length=1, max_length=64)
    device: Literal['cpu','gpu']

    def layout(self):
        orders=2*self.half_orders+1
        unknowns=2*(len(self.layers)+1)*orders
        cascaded=self.cascaded()
        working_bytes=(32+10*len(self.layers))*16*orders**2 if cascaded else 12*16*unknowns**2
        return {'work_type':'spectral-boundary','orders':orders,'unknowns_per_wavelength':unknowns,
                'boundary_method':'layer-scattering' if cascaded else 'dense-boundary',
                'largest_linear_system':2*orders if cascaded else unknowns,
                'layers':len(self.layers),'wavelengths':len(self.wavelength_um),
                'planning_memory_mib':256+math.ceil(working_bytes/2**20),
                'maximum_field_samples':160000}

    def cascaded(self):
        return len(self.layers)>6 or (2*self.half_orders+1)*(len(self.layers)+1)>512

    @model_validator(mode='after')
    def domain(self):
        if any(not .1 <= x <= 20 for x in self.wavelength_um) or self.wavelength_um != sorted(set(self.wavelength_um)):
            raise ValueError('Use distinct increasing wavelengths from 0.1 to 20 micrometres.')
        if len(self.layers)>10 and len(self.layers)*(2*self.half_orders+1)**3*len(self.wavelength_um)>500_000_000:
            raise ValueError('Split this large multilayer spectrum into smaller wavelength groups.')
        if self.field_wavelength_index is not None and self.field_wavelength_index >= len(self.wavelength_um):
            raise ValueError('The field wavelength index must select a native wavelength.')
        tangential = self.top_index*abs(math.sin(math.radians(self.incidence_deg)))
        required = math.floor((max(self.top_index,self.bottom_index)+tangential)*self.period_um/min(self.wavelength_um))
        if self.half_orders < required:
            raise ValueError('Include every propagating exterior diffraction order in the Fourier basis.')
        return self


def example_periodic():
    return PeriodicTE(period_um=.62, top_index=1.44, bottom_index=1.44, device='cpu',
        wavelength_um=[1.5,1.525,1.55,1.575,1.6], half_orders=15,
        layers=[GratingLayer(thickness_um=.16,ridge_index=3.47,groove_index=1.44,fill=.8),
                GratingLayer(thickness_um=.10,ridge_index=3.47,groove_index=3.47,fill=1.)])


def example_blazed():
    """Published normal-incidence, p-polarized, three-level glass grating."""
    period=1.866
    layers=[GratingLayer(thickness_um=d, ridge_index=1.46847, groove_index=1.,
                         fill=w/period, centre_fraction=(w/period-1)/2)
            for w,d in ((.519,.333),(1.721,.281),(period,1.248))]
    return PeriodicTE(study_type='periodic-tm',period_um=period,top_index=1.,bottom_index=1.,
                      wavelength_um=[.416],half_orders=31,layers=layers,device='cpu')


def dielectric_matrix(layer, orders, *, reciprocal=False):
    """Analytic Toeplitz convolution of epsilon or its pointwise reciprocal."""
    d=orders[:,None]-orders[None,:]
    coefficient=layer.fill*np.sinc(layer.fill*d)*np.exp(-2j*np.pi*d*layer.centre_fraction)
    exponent=-2 if reciprocal else 2
    groove=layer.groove_index**exponent
    return groove*np.eye(len(orders))+(layer.ridge_index**exponent-groove)*coefficient


def field_axes(spec,wavelength):
    """Resolve the fastest retained harmonic, with layer-aligned samples and a bounded payload."""
    transverse_offset=abs(spec.top_index*math.sin(math.radians(spec.incidence_deg)))*spec.period_um/wavelength
    nx=max(97,1+math.ceil(8*(spec.half_orders+transverse_offset)))
    max_kx=(spec.half_orders+transverse_offset)*wavelength/spec.period_um
    segments=[]
    for layer in spec.layers:
        # Hermitian transverse operator lies between min(n²)-max(kx²) and max(n²).
        max_q=max(layer.ridge_index,layer.groove_index,
                  math.sqrt(max(0.,max_kx**2-min(layer.ridge_index,layer.groove_index)**2)))
        if spec.study_type=='periodic-tm' and layer.ridge_index!=layer.groove_index and 0<layer.fill<1:
            # The generalized eigenproblem uses a positive mass matrix with
            # lambda_min(F) >= 1/n_max². Bound oscillation and evanescence.
            high=max(layer.ridge_index,layer.groove_index)
            low=min(layer.ridge_index,layer.groove_index)
            max_q=high*max(1.,math.sqrt(max(0.,(max_kx/low)**2-1)))
        segments.append(max(8,math.ceil(8*max_q*layer.thickness_um/wavelength)))
    if nx*(1+sum(segments))>160_000:
        return None
    faces=np.r_[0.,np.cumsum([l.thickness_um for l in spec.layers])]
    depth=np.r_[np.concatenate([np.linspace(a,b,n,endpoint=False) for a,b,n in zip(faces,faces[1:],segments)]),faces[-1]]
    return np.linspace(-spec.period_um/2,spec.period_um/2,nx),depth


def _root(values,scale,xp):
    # Test the squared eigenvalue before taking the square root. A grazing wave
    # computed by cancellation can have order machine-epsilon error in q².
    tol=64*np.finfo(np.float64).eps*max(1.,float(scale))
    if bool(xp.any(xp.abs(values)<=tol)):
        raise ValueError('A mode is at grazing cutoff; the bidirectional amplitude basis is singular.')
    return xp.sqrt(values.astype(xp.complex128))


def _modes(layer, matrices, kx, xp):
    epsilon, inverse_epsilon=matrices
    tm=inverse_epsilon is not None
    size=len(kx)
    if layer.ridge_index==layer.groove_index or layer.fill in (0.,1.):
        index=layer.groove_index if layer.fill==0. else layer.ridge_index
        vectors=xp.eye(size,dtype=xp.complex128)
        q=_root(index**2-kx**2,max(index**2,float(xp.max(kx**2))),xp)
        return vectors,q,vectors*(q/index**2 if tm else q)
    if not tm:
        values,vectors=xp.linalg.eigh(xp.asarray(epsilon)-xp.diag(kx**2))
        q=_root(values,xp.max(xp.abs(values)),xp)
        return vectors,q,vectors*q
    # For H along the bars, continuity of tangential E at each vertical
    # dielectric wall applies the inverse factorization rule to its normal derivative.
    # F is the convolution of 1/epsilon, distinct from inverse(E).
    f=xp.asarray(inverse_epsilon)
    k=xp.diag(kx)
    c=xp.eye(size)-k@xp.linalg.solve(xp.asarray(epsilon),k)
    lower=xp.linalg.cholesky(f)
    intermediate=xp.linalg.solve(lower,c)
    hermitian=xp.linalg.solve(lower,intermediate.conj().T).conj().T
    values,basis=xp.linalg.eigh((hermitian+hermitian.conj().T)/2)
    vectors=xp.linalg.solve(lower.conj().T,basis)
    q=_root(values,xp.max(xp.abs(values)),xp)
    return vectors,q,(f@vectors)*q


def _dense_boundary(layers,k0,media,eye,adm_top,adm_bottom,incident,xp):
    """Independent all-interface system for small stacks and cascade cross-checks."""
    ends = []
    for layer,(v,q,h) in zip(layers,media):
        d = xp.exp(1j*k0*q*layer.thickness_um)
        ends.append(((v,v*d,h,-h*d),(v*d,v,h*d,-h)))
    blocks = 2*len(ends)+2
    # Unknown blocks are reflected, forward/backward for each layer, and transmitted.
    zero=xp.zeros_like(eye)
    rows=[]
    rhs=[]
    for interface in range(len(ends)+1):
        left = [(0,eye,-eye*adm_top)] if interface == 0 else [
            (2*interface-1,ends[interface-1][1][0],ends[interface-1][1][2]),
            (2*interface,ends[interface-1][1][1],ends[interface-1][1][3])]
        right = [(blocks-1,eye,eye*adm_bottom)] if interface == len(ends) else [
            (2*interface+1,ends[interface][0][0],ends[interface][0][2]),
            (2*interface+2,ends[interface][0][1],ends[interface][0][3])]
        electric,magnetic=[zero]*blocks,[zero]*blocks
        for index,e,h in left:
            electric[index],magnetic[index]=e,h
        for index,e,h in right:
            electric[index],magnetic[index]=-e,-h
        rows.extend([xp.concatenate(electric,axis=1),xp.concatenate(magnetic,axis=1)])
        rhs.extend([-incident,-adm_top*incident] if interface==0 else [xp.zeros_like(incident)]*2)
    matrix=xp.concatenate(rows,axis=0)
    forcing=xp.concatenate(rhs)
    sol=xp.linalg.solve(matrix,forcing)
    return sol,float(xp.linalg.norm(matrix@sol-forcing)/xp.linalg.norm(forcing))


def _one(spec, wavelength, orders, dielectrics, xp, *, capture=False):
    # A forward amplitude is defined at the illuminated face of its layer and
    # a backward amplitude at the opposite face. Evanescent propagation thus decays both ways.
    k0 = 2*np.pi/wavelength
    kx = xp.asarray(spec.top_index*np.sin(np.deg2rad(spec.incidence_deg)) + orders*wavelength/spec.period_um)
    n = len(orders)
    eye = xp.eye(n,dtype=xp.complex128)
    q0 = _root(spec.top_index**2-kx**2,max(spec.top_index**2,float(xp.max(kx**2))),xp)
    qs = _root(spec.bottom_index**2-kx**2,max(spec.bottom_index**2,float(xp.max(kx**2))),xp)
    tm=spec.study_type=='periodic-tm'
    adm_top=q0/spec.top_index**2 if tm else q0
    adm_bottom=qs/spec.bottom_index**2 if tm else qs
    media=[_modes(layer,matrices,kx,xp) for layer,matrices in zip(spec.layers,dielectrics)]
    incident=eye[:,spec.half_orders]
    if spec.cascaded():
        from .periodic_scattering import solve_stack
        advances=[xp.exp(1j*k0*q*layer.thickness_um) for layer,(_,q,_) in zip(spec.layers,media)]
        sol,residual=solve_stack(media,advances,incident,adm_top,adm_bottom,xp)
    else:
        sol,residual=_dense_boundary(spec.layers,k0,media,eye,adm_top,adm_bottom,incident,xp)
    if xp is not np and (len(sol.devices()) != 1 or next(iter(sol.devices())).platform != 'gpu'):
        raise RuntimeError('The spectral solve did not execute on the selected NVIDIA GPU.')
    if not math.isfinite(residual) or residual>1e-9:
        raise ValueError('Boundary solve did not resolve tangential field continuity.')
    r,t=np.asarray(sol[:n]),np.asarray(sol[-n:])
    input_q=float(np.real(np.asarray(adm_top)[spec.half_orders]))
    powers_r=np.asarray(adm_top).real / input_q * abs(r)**2
    powers_t=np.asarray(adm_bottom).real / input_q * abs(t)**2
    row = {'wavelength_um':wavelength, 'valid':True,'r_real':r.real.tolist(),'r_imag':r.imag.tolist(),
            't_real':t.real.tolist(),'t_imag':t.imag.tolist(),'order_R':powers_r.tolist(),'order_T':powers_t.tolist(),
            'propagating_r':(np.asarray(q0).real>0).tolist(),'propagating_t':(np.asarray(qs).real>0).tolist(),
            'R':float(powers_r.sum()),'T':float(powers_t.sum()),
            'lossless_balance_error':float(abs(1-powers_t.sum()-powers_r.sum())), 'continuity_residual':residual}


    if not math.isfinite(row['lossless_balance_error']) or row['lossless_balance_error']>1e-10:
        raise ValueError('The normalized lossless order-power sum differs from unity by more than 1e-10.')
    if capture:
        # Sample the complex eigen-expansion itself. No time-domain or fabricated field rendering.
        axes=field_axes(spec,wavelength)
        if axes is None:
            row['field_reason']='Resolving all retained spatial harmonics would exceed 160,000 field samples.'
            return row
        x,depth=axes
        faces = np.r_[0.,np.cumsum([layer.thickness_um for layer in spec.layers])]
        transverse = xp.exp(1j*k0*xp.asarray(x)[:,None]*kx)
        electric = np.empty((len(depth),len(x)), dtype=complex)
        epsilon = np.empty(electric.shape,dtype=float)
        owning = np.minimum(np.searchsorted(faces,depth,side='right')-1,len(spec.layers)-1)
        for j,(layer,(v,q,_)) in enumerate(zip(spec.layers,media)):
            use = owning == j
            if not np.any(use):
                continue
            local = xp.asarray(depth[use]-faces[j])[:,None]
            a=sol[(1+2*j)*n:(2+2*j)*n]
            b=sol[(2+2*j)*n:(3+2*j)*n]
            harmonics=(xp.exp(1j*k0*local*q)*a + xp.exp(1j*k0*(layer.thickness_um-local)*q)*b)@v.T
            electric[use]=np.asarray(harmonics@transverse.T)
            dist=abs((x/spec.period_um-layer.centre_fraction+.5)%1-.5)
            ridge=np.ones(x.shape,dtype=bool) if layer.fill==1 else dist < layer.fill/2
            epsilon[use]=np.where(ridge,layer.ridge_index**2,layer.groove_index**2)
        quantity='magnetic' if tm else 'electric'
        row['field_profile']={'x_um':x.tolist(),'depth_um':depth.tolist(),quantity+'_real':electric.real.tolist(),
                              quantity+'_imag':electric.imag.tolist(),'epsilon':epsilon.tolist(),
                              'field_component':'Hy' if tm else 'Ey','units':f'{quantity.capitalize()} amplitude relative to unit incident field.'}
    return row


def _run(spec,xp,device_name):
    orders=np.arange(-spec.half_orders,spec.half_orders+1)
    tm=spec.study_type=='periodic-tm'
    matrices=[(dielectric_matrix(layer,orders),dielectric_matrix(layer,orders,reciprocal=True) if tm else None)
              for layer in spec.layers]
    started=time.perf_counter()
    rows=[]
    field_index=spec.field_wavelength_index if spec.field_wavelength_index is not None else len(spec.wavelength_um)//2
    for index,wavelength in enumerate(spec.wavelength_um):
        try:
            rows.append(_one(spec,wavelength,orders,matrices,xp,capture=index==field_index))
        except (ValueError,np.linalg.LinAlgError) as exc:
            rows.append({'wavelength_um':wavelength,'valid':False,'reason':str(exc)})
    return {'schema':'isophotonix-'+spec.study_type+'-result','schema_version':1,'configuration':spec.model_dump(),
            'orders':orders.tolist(),'samples':rows,'actual_device':device_name,'precision':'complex128',
            'elapsed_s':time.perf_counter()-started, 'normalization':('Unit incident magnetic amplitude; order power uses real(q/n²) relative to the incident medium.' if tm else 'Unit incident electric amplitude; order power uses real(q) relative to the incident medium.'),
            'reference_planes':'Complex reflected amplitude at the front face; transmitted amplitude at the rear face.'}


def solve_periodic(config):
    spec=PeriodicTE.model_validate(config)
    if spec.device=='cpu':
        return _run(spec,np,'CPU / NumPy')
    try:
        import jax
        import jax.numpy as jnp
        devices=jax.devices('cuda')
    except (ImportError,RuntimeError) as exc:
        raise RuntimeError('An explicit GPU study requires a registered CUDA JAX environment.') from exc
    if not devices:
        raise RuntimeError('No NVIDIA CUDA target is visible to JAX.')
    # Keep the precision contract local to this calculation.
    from scripts.gpu_timing import _CudaEventClock
    with jax.enable_x64(), jax.default_device(devices[0]):
        clock=_CudaEventClock(devices[0])
        try:
            clock.begin()
            result=_run(spec,jnp,str(devices[0])+' / '+devices[0].device_kind)
            result['cuda_event_elapsed_seconds']=clock.elapsed()
        finally:
            clock.close()
    result['cuda_timing_scope']='Complete synchronized spectral solves and sampled fields, including first-use compilation and host dispatch gaps. Exclusive kernel time is unmeasured.'
    return result

