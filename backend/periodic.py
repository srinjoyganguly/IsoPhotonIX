"""Fourier-modal scattering of lossless 1D-periodic lamellar stacks under TE incidence.

All lengths are in micrometres; depth increases from the incident to the exit medium.
The transverse electric field is along the invariant bars. With exp(-i omega t),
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
    study_type: Literal['periodic-te'] = 'periodic-te'
    schema_version: Literal[1] = 1
    period_um: float = Field(gt=.02, le=50)
    top_index: float = Field(ge=1, le=8)
    bottom_index: float = Field(ge=1, le=8)
    incidence_deg: float = Field(default=0, ge=-80, le=80)
    wavelength_um: list[float] = Field(min_length=1, max_length=65)
    half_orders: int = Field(ge=1, le=63)
    layers: list[GratingLayer] = Field(min_length=1, max_length=10)
    device: Literal['cpu','gpu']

    @model_validator(mode='after')
    def domain(self):
        if any(not .1 <= x <= 20 for x in self.wavelength_um) or self.wavelength_um != sorted(set(self.wavelength_um)):
            raise ValueError('Use distinct increasing wavelengths from 0.1 to 20 micrometres.')
        if (2*self.half_orders+1)*(len(self.layers)+1)>400:
            raise ValueError('This dense boundary-matching solver supports at most 800 complex unknowns.')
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


def dielectric_matrix(layer, orders):
    d = orders[:,None]-orders[None,:]
    coefficient = layer.fill * np.sinc(layer.fill*d) * np.exp(-2j*np.pi*d*layer.centre_fraction)
    return layer.groove_index**2*np.eye(len(orders)) + (layer.ridge_index**2-layer.groove_index**2)*coefficient


def _modes(layer, eps, kx, xp):
    size = len(kx)
    if layer.ridge_index == layer.groove_index or layer.fill in (0.,1.):
        index = layer.groove_index if layer.fill == 0. else layer.ridge_index
        return xp.eye(size,dtype=xp.complex128), xp.sqrt((index**2-kx**2).astype(xp.complex128))
    values, vectors = xp.linalg.eigh(eps-xp.diag(kx**2))
    return vectors, xp.sqrt(values.astype(xp.complex128))


def _one(spec, wavelength, orders, dielectrics, xp):
    # A forward amplitude is defined at the illuminated face of its layer and
    # a backward amplitude at the opposite face. Evanescent propagation thus decays both ways.
    k0 = 2*np.pi/wavelength
    kx = xp.asarray(spec.top_index*np.sin(np.deg2rad(spec.incidence_deg)) + orders*wavelength/spec.period_um)
    n = len(orders)
    eye = xp.eye(n,dtype=xp.complex128)
    q0 = xp.sqrt((spec.top_index**2-kx**2).astype(xp.complex128))
    qs = xp.sqrt((spec.bottom_index**2-kx**2).astype(xp.complex128))
    media = [_modes(layer,xp.asarray(eps),kx,xp) for layer,eps in zip(spec.layers,dielectrics)]
    if min(float(xp.min(xp.abs(q))) for q in [q0,qs,*[m[1] for m in media]]) < 1e-9:
        raise ValueError('A mode is at grazing cutoff; the bidirectional amplitude basis is singular.')
    ends = []
    for layer,(v,q) in zip(spec.layers,media):
        d = xp.exp(1j*k0*q*layer.thickness_um)
        h = v*q
        ends.append(((v,v*d,h,-h*d),(v*d,v,h*d,-h)))
    blocks = 2*len(ends)+2
    # Unknown blocks are reflected, forward/backward for each layer, and transmitted.
    zero=xp.zeros_like(eye)
    rows=[]
    rhs=[]
    incident=eye[:,spec.half_orders]
    for interface in range(len(ends)+1):
        left = [(0,eye,-eye*q0)] if interface == 0 else [
            (2*interface-1,ends[interface-1][1][0],ends[interface-1][1][2]),
            (2*interface,ends[interface-1][1][1],ends[interface-1][1][3])]
        right = [(blocks-1,eye,eye*qs)] if interface == len(ends) else [
            (2*interface+1,ends[interface][0][0],ends[interface][0][2]),
            (2*interface+2,ends[interface][0][1],ends[interface][0][3])]
        electric,magnetic=[zero]*blocks,[zero]*blocks
        for index,e,h in left:
            electric[index],magnetic[index]=e,h
        for index,e,h in right:
            electric[index],magnetic[index]=-e,-h
        rows.extend([xp.concatenate(electric,axis=1),xp.concatenate(magnetic,axis=1)])
        rhs.extend([-incident,-q0*incident] if interface==0 else [xp.zeros_like(incident)]*2)
    matrix=xp.concatenate(rows,axis=0)
    forcing=xp.concatenate(rhs)
    sol=xp.linalg.solve(matrix,forcing)
    residual=float(xp.linalg.norm(matrix@sol-forcing)/xp.linalg.norm(forcing))
    if not math.isfinite(residual) or residual>1e-9:
        raise ValueError('Boundary solve did not resolve tangential field continuity.')
    r,t=np.asarray(sol[:n]),np.asarray(sol[-n:])
    input_q=float(np.real(np.asarray(q0)[spec.half_orders]))
    powers_r=np.asarray(q0).real / input_q * abs(r)**2
    powers_t=np.asarray(qs).real / input_q * abs(t)**2
    return {'wavelength_um':wavelength, 'valid':True,'r_real':r.real.tolist(),'r_imag':r.imag.tolist(),
            't_real':t.real.tolist(),'t_imag':t.imag.tolist(),'order_R':powers_r.tolist(),'order_T':powers_t.tolist(),
            'propagating_r':(np.asarray(q0).real>0).tolist(),'propagating_t':(np.asarray(qs).real>0).tolist(),
            'R':float(powers_r.sum()),'T':float(powers_t.sum()),
            'lossless_balance_error':float(abs(1-powers_t.sum()-powers_r.sum())), 'continuity_residual':residual}


def _run(spec,xp,device_name):
    orders=np.arange(-spec.half_orders,spec.half_orders+1)
    matrices=[dielectric_matrix(layer,orders) for layer in spec.layers]
    started=time.perf_counter()
    rows=[]
    for wavelength in spec.wavelength_um:
        try:
            rows.append(_one(spec,wavelength,orders,matrices,xp))
        except (ValueError,np.linalg.LinAlgError) as exc:
            rows.append({'wavelength_um':wavelength,'valid':False,'reason':str(exc)})
    return {'schema':'isophotonix-periodic-te-result','schema_version':1,'configuration':spec.model_dump(),
            'orders':orders.tolist(),'samples':rows,'actual_device':device_name,'precision':'complex128',
            'elapsed_s':time.perf_counter()-started, 'normalization':'Unit incident tangential electric amplitude; normal power includes the real longitudinal wavevector ratio.',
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
    with jax.enable_x64(), jax.default_device(devices[0]):
        return _run(spec,jnp,str(devices[0])+' / '+devices[0].device_kind)

