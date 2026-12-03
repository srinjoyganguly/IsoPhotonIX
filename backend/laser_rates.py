"""Effective, single-mode carrier/photon sheet densities using measured passive decay rates."""
import math
import numpy as np

C_UM_S=299792458e6
E_CHARGE=1.602176634e-19
PLANCK=6.62607015e-34


def scales(audit,settings):
    if not audit['qualified']:
        raise ValueError('A stable passive pole and qualified escape/absorption balance are required.')
    mid=audit['windows'][1]
    rates={k:float(v*C_UM_S) for k,v in mid['partial_kappa_per_um_c'].items()}
    if min(rates.values())<0 or min(rates['left'],rates['right'])<=0:
        raise ValueError('A positive measured output decay rate is required at both facets.')
    kappa=sum(rates.values());g=settings['sheet_gain_slope_m2_s'];nt=settings['transparency_m2']
    tau=settings['carrier_lifetime_ns']*1e-9
    n_threshold=nt+kappa/g
    j_threshold=E_CHARGE*n_threshold/(settings['injection_efficiency']*tau)
    return {'partial_rates_s':rates,'total_rate_s':kappa,'passive_pole_rate_s':mid['kappa_energy_per_um_c']*C_UM_S,
        'photon_lifetime_s':1/kappa,'frequency_hz':mid['frequency_per_um']*C_UM_S,
        'threshold_sheet_density_m2':n_threshold,'threshold_current_density_a_m2':j_threshold,'carrier_lifetime_s':tau}


def steady(pump,settings,physics,*,beta=None):
    """Positive algebraic roots in dimensionless sheet populations N/Nth and κτS/Nth."""
    P=np.asarray(pump,dtype=float)/physics['threshold_current_density_a_m2']
    if not np.isfinite(P).all() or np.any(P<0):raise ValueError('Current density must be finite and nonnegative.')
    b=settings['spontaneous_fraction'] if beta is None else beta
    if b==0:return np.minimum(P,1),np.maximum(P-1,0)
    D=physics['total_rate_s']/(settings['sheet_gain_slope_m2_s']*physics['threshold_sheet_density_m2'])
    A=1-b;B=A+b*D+P
    root=np.sqrt((A-P)**2+2*b*D*(A+P)+(b*D)**2)
    x=2*P/(B+root)
    c=A-P+b*D
    # Rationalize the small positive photon root below threshold.
    rad=np.sqrt(c*c+4*b*D*P)
    y=np.empty_like(P);pos=c>=0
    np.divide(2*b*D*P,c+rad,out=y,where=pos)
    np.copyto(y,(-c+rad)/2,where=~pos)
    return x,y


def dimensionless_rhs(pump,settings,p):
    k=p['total_rate_s'];tau=p['carrier_lifetime_s'];nt=p['threshold_sheet_density_m2']
    gain=settings['sheet_gain_slope_m2_s'];transparency=settings['transparency_m2'];beta=settings['spontaneous_fraction']
    P=pump/p['threshold_current_density_a_m2']
    def rhs(time,state):
        x,y=state;gain_ratio=gain*(nt*x-transparency)/k
        return (P-x-gain_ratio*y,k*tau*((gain_ratio-1)*y+beta*x))
    def jac(time,state):
        x,y=state;ratio=gain*(nt*x-transparency)/k;slope=gain*nt/k
        return np.asarray([[-1-slope*y,-ratio],[k*tau*(slope*y+beta),k*tau*(ratio-1)]])
    return rhs,jac


def integrate(settings,p,method='Radau'):
    """Solve the stated rate equations in the registered native solver environment."""
    from scipy.integrate import solve_ivp
    tau=p['carrier_lifetime_s'];duration=settings['step_duration_ns']*1e-9/tau
    axis=np.linspace(0,duration,settings['trace_points'])
    rhs,jac=dimensionless_rhs(settings['step_current_density_a_m2'],settings,p)
    sol=solve_ivp(rhs,(0,duration),[0.,0.],t_eval=axis,jac=jac,method=method,rtol=1e-9,atol=[1e-12,1e-13])
    if not sol.success or sol.y.shape!=(2,len(axis)) or not np.isfinite(sol.y).all() or min(sol.y.ravel())<0:
        raise ValueError('Carrier/photon integration did not produce a finite nonnegative physical trace.')
    return {'time_s':axis*tau,'x':sol.y[0],'y':sol.y[1],'rhs_evaluations':int(sol.nfev)}


def measured_model(settings,audit):
    import scipy
    p=scales(audit,settings);n=p['threshold_sheet_density_m2'];s=n/(p['total_rate_s']*p['carrier_lifetime_s'])
    drives=np.asarray(settings['current_density_a_m2']);x,y=steady(drives,settings,p);history=integrate(settings,p)
    arrays={'rate_current_a_m2':drives,'rate_steady_carriers_m2':x*n,'rate_steady_photons_m2':y*s,
        'rate_time_s':history['time_s'],'rate_carriers_m2':history['x']*n,'rate_photons_m2':history['y']*s}
    for port in ('left','right'):
        factor=PLANCK*p['frequency_hz']*p['partial_rates_s'][port]
        arrays['rate_'+port+'_steady_w_m2']=factor*arrays['rate_steady_photons_m2']
        arrays['rate_'+port+'_trace_w_m2']=factor*arrays['rate_photons_m2']
    meta={**p,'integrator':'scipy.solve_ivp Radau, rtol=1e-9 atol=(1e-12,1e-13) on scaled populations',
        'scipy_version':scipy.__version__,'rhs_evaluations':history['rhs_evaluations'],
        'threshold_convention':'Small-spontaneous-fraction gain-equals-loss current density; finite-beta output is smooth.',
        'scope':'Single longitudinal mode with fixed passive losses; gain slope, injection, recombination and transparency are supplied effective parameters. Photon and carrier densities refer to unit transverse area. Lateral loss and thermal feedback are excluded.'}
    return arrays,meta


def validate_rate_arrays(raw,settings,audit,metadata):
    """Recompute steady states and every conversion to physical units without importing SciPy."""
    p=scales(audit,settings)
    for k,v in p.items():
        if isinstance(v,dict):
            equal=all(math.isclose(metadata[k][port],rate,rel_tol=1e-9) for port,rate in v.items())
        else:equal=math.isclose(metadata[k],v,rel_tol=1e-9)
        if not equal:raise ValueError('Active model normalization differs from the measured passive cavity.')
    n=p['threshold_sheet_density_m2'];s=n/(p['total_rate_s']*p['carrier_lifetime_s'])
    j=np.asarray(settings['current_density_a_m2']);x,y=steady(j,settings,p)
    t=np.linspace(0,settings['step_duration_ns']*1e-9,settings['trace_points'])
    expected={'rate_current_a_m2':j,'rate_steady_carriers_m2':x*n,'rate_steady_photons_m2':y*s,'rate_time_s':t}
    for key in ('rate_carriers_m2','rate_photons_m2'):
        v=raw[key]
        if v.shape!=t.shape or v[0]!=0 or not np.isfinite(v).all() or np.any(v<0):
            raise ValueError('Invalid source-free initial state or negative transient sheet density.')
    for port in ('left','right'):
        factor=PLANCK*p['frequency_hz']*p['partial_rates_s'][port]
        expected['rate_'+port+'_steady_w_m2']=factor*y*s
        expected['rate_'+port+'_trace_w_m2']=factor*raw['rate_photons_m2']
    for k,v in expected.items():
        if raw[k].shape!=v.shape or not np.allclose(raw[k],v,rtol=1e-9,atol=1e-19):
            raise ValueError('Saved active model differs from its measured inputs or rate equations.')
    return {**metadata,'settings':settings,**{k.removeprefix('rate_'):raw[k].tolist()
        for k in (*expected,'rate_carriers_m2','rate_photons_m2')}}
