"""Run or compare native optical absorption and one-way film conduction."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
PRIMARY=ROOT/'docs/verification/film-heat-protocol.json'
WEAK=ROOT/'docs/verification/film-heat-resolution-protocol.json'
def read(path):return json.loads(path.read_bytes())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def green_piecewise(positions,edges,q,k,front,rear):
    """Independent Dirichlet Green function integrated exactly in each source cell."""
    L=edges[-1];lo,hi=edges[:-1],edges[1:];values=[]
    for x in positions:
        left=np.maximum(lo,np.minimum(hi,x));right=np.minimum(hi,np.maximum(lo,x))
        qa=np.sum(q*(left**2-lo**2)/2)
        qb=np.sum(q*((L-right)**2-(L-hi)**2)/2)
        values.append(front+(rear-front)*x/L+((1-x/L)*qa+(x/L)*qb)/k)
    return np.asarray(values)


def analytic(config,wave,z_mid,face):
    # Field continuity at the illuminated face gives the forward and backward waves.
    mat=config['geometry']['materials'][0];thickness=config['geometry']['objects'][0]['size']['z']
    f=1/wave;eps=mat['epsilon_inf']+sum(p['delta_epsilon']*p['resonance_per_um']**2/
            (p['resonance_per_um']**2-f*f-1j*p['gamma_per_um']*f) for p in mat['poles'])
    n=np.sqrt(eps);k=2*np.pi*f;r01=(1-n)/(1+n);exp=np.exp(1j*k*n*thickness)
    r=r01*(1-exp*exp)/(1-r01*r01*exp*exp);t=(1-r01*r01)*exp/(1-r01*r01*exp*exp)
    a=(1+r+(1-r)/n)/2;b=(1+r-(1-r)/n)/2
    def density(z):
        return k*eps.imag*abs(a*np.exp(1j*k*n*z)+b*np.exp(-1j*k*n*z))**2
    # Evaluate continuous spatial Green integrals on the two sides of each observation.
    nodes,weights=np.polynomial.legendre.leggauss(40)
    def quad(fun,lo,hi):
        return np.dot(weights,fun((nodes+1)*(hi-lo)/2+lo))*(hi-lo)/2
    params=config['heat_flow'];irr=params['irradiance_w_m2'];cond=params['conductivity_w_m_k']
    def temperature(z):
        x=z+thickness/2
        front,rear=params['front_temperature_k'],params['rear_temperature_k']
        area=(1-x/thickness)*quad(lambda s:s*density(s),0,x)
        area+=(x/thickness)*quad(lambda s:(thickness-s)*density(s),x,thickness)
        return front+(rear-front)*x/thickness+irr/cond*1e-6*area
    return {'density':density(z_mid+thickness/2),'temp':np.array([temperature(z) for z in face]),'mid_temp':np.array([temperature(z) for z in z_mid]),
        'absorptance':float(1-abs(r)**2-abs(t)**2),'power_integral':float(quad(density,0,thickness))}


def analyze(state,receipt):
    from backend.film_results import film_response
    from backend.film_heat import steady_conduction
    protocol=read(PRIMARY);rows=[]
    for marker in [f'r{res}' for res in protocol['optical']['mesh_cells_per_um']]+['weak-r192']:
        job=read(state/(marker+'.json'))['job'];path=state/'runs'/job
        result=film_response(path);m=result['metadata'];cfg=m['config'];h=result['heat_flow'];params=cfg['heat_flow']
        z=np.asarray(h['z_um']);face=np.asarray(h['face_z_um']);rho=np.asarray(h['absorption_per_um'])
        ref=analytic(cfg,h['wavelength_um'],z,face)
        error=dict(spatial_density_l2=float(np.linalg.norm(rho-ref['density'])/np.linalg.norm(ref['density'])),
            integrated_vs_analytical=abs(h['integrated_absorptance']-ref['absorptance']),
            continuous_analytic_integral_vs_powers=abs(ref['absorptance']-ref['power_integral']))
        if h['qualified']:
            edges=(face-face[0])*1e-6;center=(z-face[0])*1e-6;q=np.array(h['generation_w_m3'])
            ref_face=green_piecewise(edges,edges,q,params['conductivity_w_m_k'],params['front_temperature_k'],params['rear_temperature_k'])
            ref_mid=green_piecewise(center,edges,q,params['conductivity_w_m_k'],params['front_temperature_k'],params['rear_temperature_k'])
            error.update(max_temperature_vs_analytic_k=float(max(np.max(abs(np.array(h['face_temperature_k'])-ref['temp'])),np.max(abs(np.array(h['mid_temperature_k'])-ref['mid_temp'])))),
                max_temperature_vs_green_k=float(max(np.max(abs(ref_face-h['face_temperature_k'])),np.max(abs(ref_mid-h['mid_temperature_k'])))),
                relative_heat_balance=abs(h['heat_balance_w_m2'])/h['absorbed_w_m2'])
        record={k:h[k] for k in ('qualified','reasons','wavelength_um','integrated_absorptance','flux_absorptance','absolute_power_residual',
                  'relative_power_residual','spatial_dft_change','absorbed_w_m2')}
        if h['qualified']:
            record.update(outward_face_flux_w_m2=h['outward_face_flux_w_m2'],max_temperature_k=max(max(h['mid_temperature_k']),max(h['face_temperature_k'])),max_midpoint_temperature_k=max(h['mid_temperature_k']))
        rows.append(dict(marker=marker,job=job,grid_cells=m['grid_cells'],steps_per_stage=m['time_steps'],native_cpu_seconds=m['total_seconds'],
            stage_records=m['stage_records'],valid_bins=sum(result['valid_bin']),errors=error,**record,
            native_harmonic_samples=len(h['native_z_um']),heat_cells=len(z),
            sha256={k:sha(path/k) for k in ('arrays.npz','config.json','project.json','implementation.zip','metadata.json')}))
    g=protocol['acceptance'];fine=rows[-2];weak=rows[-1];err=fine['errors']
    l=5e-7;q=np.full(37,2e14);x=np.linspace(0,l,len(q)+1);tf,tr=310.,294.
    temp=steady_conduction(l,q,1.4,tf,tr)['heat_face_temperature_k']
    exact=tf+(tr-tf)*x/l+q[0]*x*(l-x)/(2*1.4);dark=float(np.max(abs(temp-exact)))
    replay=read(receipt.parent/'film-heat-replay.json')
    gates=dict(qualified_bin=bool(fine['qualified'] and fine['valid_bins']==9),
        dft=fine['spatial_dft_change']<=g['fine_dft_stationarity_max'],
        measured_power_closure=fine['absolute_power_residual']<=g['fine_absorbed_power_closure_max_abs'],
        analytical_absorptance=err['integrated_vs_analytical']<=g['fine_absorbed_power_vs_analytic_max_abs'],
        spatial_density=err['spatial_density_l2']<=g['fine_normalized_spatial_absorption_relative_l2_max'],
        analytic_energy_integral=err['continuous_analytic_integral_vs_powers']<=g['analytic_energy_integral_vs_face_power_max'],
        temperature=err['max_temperature_vs_analytic_k']<=g['fine_temperature_vs_analytic_max_k'],
        flux_balance=err['relative_heat_balance']<=g['conduction_flux_balance_relative_max'],
        independent_green=err['max_temperature_vs_green_k']<=g['conduction_discrete_vs_independent_green_max_k'],
        constant_source_asymmetric=dark<=g['asymmetric_uniform_heating_analytic_max_k'],export=replay['passed'],
        transparent_control_withheld=not weak['qualified'] and any('power floor' in r for r in weak['reasons']))
    report=dict(schema='isophotonix-film-heat-validation-v1',protocol_sha256=sha(PRIMARY),resolution_protocol_sha256=sha(WEAK),
        receipts=rows,uniform_source_asymmetric_max_error_k=dark,gates=gates,replay_sha256=sha(receipt.parent/'film-heat-replay.json'),
        scope='Monochromatic absorption of a passive synthetic film drives one-dimensional steady conduction between prescribed face temperatures.')
    with receipt.open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['acquire','weak','replay','analyze'])
    p.add_argument('--state',required=True,type=Path);p.add_argument('--receipt',type=Path);p.add_argument('--notebook-python',type=Path)
    a=p.parse_args();state=a.state.resolve()
    from verify_causal_film import acquire,replay
    if a.action in ('acquire','weak'):
        weak=a.action=='weak';acquire(state,WEAK if weak else PRIMARY,heat=True,weak=weak)
    elif a.action=='replay':
        replay(state,a.receipt,a.notebook_python,case='heat')
    else:analyze(state,a.receipt)
