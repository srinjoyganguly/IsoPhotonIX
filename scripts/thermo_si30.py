"""Steady, self-consistent normal incidence on the synthetic heat-example film.

Run python -m scripts.thermo_si30 OUTPUT.npz [--irradiance 2e8] [--eta 5e-4].
Irradiance is in W/m², eta in K⁻¹. Vacuum on both sides, faces at 300 K.
H is multiplied by vacuum impedance. E and H are relative to unit incident E.
No measured thermo-optic coefficients or new FDTD acquisition.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from backend.causal_film import example_film_heat
from backend.film_heat import steady_conduction

ETA = 5e-4
I0 = 2e8
NODES,WEIGHTS = np.polynomial.legendre.leggauss(6)


class Film:
    def __init__(self,irradiance=I0,eta=ETA,bin_index=4):
        cfg = example_film_heat().model_dump()
        thermal = cfg["heat_flow"]
        if (type(bin_index)!=int or not 0<=bin_index<cfg["frequency_points"]
                or type(irradiance) not in (int,float) or not 0<=irradiance<=12*I0
                or type(eta) not in (int,float) or not abs(eta)<=ETA):
            raise ValueError("Use bins 0..8, irradiance 0..2.4e9 W/m², |eta| <= 5e-4/K")
        self.power,self.eta = irradiance,eta
        self.conductivity = thermal["conductivity_w_m_k"]
        self.length = cfg["geometry"]["objects"][0]["size"]["z"]*1e-6
        self.material, = cfg["geometry"]["materials"]
        self.wave = 1/np.linspace(1/cfg["wavelength_max_um"],1/cfg["wavelength_min_um"],
                                  cfg["frequency_points"])[bin_index]
        self.phase = 2*np.pi*self.length*1e6/self.wave

    def epsilon(self,temp):
        t = np.asarray(temp)
        if (t.ndim!=1 or not t.size or t.dtype.kind not in "fiu"
                or not np.all((250<=t)&(t<=420))):
            raise ValueError("Use a one-dimensional profile between 250 and 420 K")
        pole, = self.material["poles"]
        f = 1/self.wave
        f0 = pole["resonance_per_um"]*(1-self.eta*(t.astype(float)-300))
        return self.material["epsilon_inf"]+pole["delta_epsilon"]*f0**2/(
            f0**2-f**2-1j*pole["gamma_per_um"]*f)

    def fields(self,temp):
        """Passive reflection recursion followed by a forward transmission pass."""
        eps = self.epsilon(temp)
        index = np.sqrt(eps)
        n = len(index)
        y = np.r_[1,index,1]
        f = (y[:-1]-y[1:])/(y[:-1]+y[1:])
        phase = 1j*self.phase*index/n
        p = np.exp(phase)
        q = np.empty(n,complex)
        r = f[-1]
        for j in reversed(range(n)):
            q[j] = r*p[j]**2
            r = (f[j]+q[j])/(1+f[j]*q[j])
        a = np.cumprod(np.r_[1,p[:-1]]*(1+f[:-1])/(1+f[:-1]*q))
        t = a[-1]*p[-1]*(1+f[-1])
        flux = np.r_[np.real(a*(1+q)*np.conj(index*a*(1-q))),abs(t)**2]

        # Quadrature of local loss, with an independent Poynting flux check.
        v = np.exp(phase[:,None]*(NODES+1)/2)
        e = a[:,None]*(v+q[:,None]/v)
        rho = self.phase*eps.imag*((abs(e)**2)@WEIGHTS)/2
        A = rho.mean()
        closure = max(abs(1-abs(t)**2-abs(r)**2-A),np.max(abs(np.diff(flux)+rho/n)))
        if not (0<A<=1 and np.all(rho>=0) and closure<=1e-10):
            raise ArithmeticError("Optical power closure failed")
        u = np.exp(phase/2)
        return dict(r=r,t=t,absorptance=A,closure=closure,epsilon=eps,E=a*(u+q/u),
                    H=index*a*(u-q/u),face_flux=flux,generation_w_m3=self.power/self.length*rho,
                    mean_density=rho)

    def steady(self,cells=96,start=300.):
        if type(cells)!=int or not 24<=cells<=192:
            raise ValueError("Use 24 through 192 thermal slices")
        temp = np.full(cells,start)
        for step in range(1,101):
            light = self.fields(temp)
            result = steady_conduction(self.length,light["generation_w_m3"],self.conductivity,300,300)
            next_t = result["heat_mid_temperature_k"]
            residual = np.max(abs(next_t-temp))
            if residual<=1e-9:
                break
            temp = next_t
        else:
            raise ArithmeticError(f"Thermal iteration did not converge. Residual {residual:g} K")
        flux = result["heat_flux_plus_z_w_m2"]
        source = self.power*light["absorptance"]
        balance = abs(flux[-1]-flux[0]-source)/(source or 1.)
        if not balance<=1e-10:
            raise ArithmeticError("Thermal balance failed")
        return dict(**light,**result,steps=step,residual_k=residual,heat_balance=balance,
                    temperature_for_fields_k=temp,z_m=self.length*(np.arange(cells)+.5)/cells,
                    wavelength_um=self.wave,length_m=self.length,eta_per_k=self.eta,
                    irradiance_w_m2=self.power,conductivity_w_m_k=self.conductivity,
                    cold_material=json.dumps(self.material,sort_keys=True),
                    convention="exp(-i omega t), complex r,t at entrance and exit, vacuum, "
                               "unit incident E, H scaled by vacuum impedance. Temperatures in K, "
                               "flux along +z. Dimensionless mean_density per normalised depth.")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--irradiance",type=float,default=I0)
    p.add_argument("--eta",type=float,default=ETA)
    p.add_argument("--bin-index",type=int,default=4)
    p.add_argument("--cells",type=int,default=96)
    args = p.parse_args()
    out = Film(args.irradiance,args.eta,args.bin_index).steady(args.cells)
    with args.output.open("xb") as file:
        np.savez_compressed(file,**out)
    peak = max(out["heat_mid_temperature_k"].max(),out["heat_face_temperature_k"].max())
    print("Peak sampled K",peak,"absorptance",out["absorptance"])
