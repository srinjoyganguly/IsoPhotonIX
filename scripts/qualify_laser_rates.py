"""Predeclared effective carrier–photon examples driven by real independently qualified passive cavities."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
REG=ROOT/'docs/verification/laser-rates-protocol.json'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def acquire(state):
    from verify_causal_layout import bind
    state.mkdir(parents=True,exist_ok=True)
    reg=state/REG.name
    if reg.exists() and sha(reg)!=sha(REG):raise ValueError('Registration changed.')
    if not reg.exists():reg.write_bytes(REG.read_bytes())
    controls=read(REG)['parameters']['step_currents_a_m2']
    with bind(state) as c:
        for i,j in enumerate(controls):
            r=c.get('/api/cavities/dbr/active-example');r.raise_for_status();p=r.json()
            p['studies'][0]['settings']['active_model']['step_current_density_a_m2']=j
            record=state/f'current-{i}.json'
            if record.exists():job=read(record)['job']
            else:
                r=c.post('/api/projects/cavity-1/jobs',json=p);r.raise_for_status()
                job=r.json()['id'];record.write_text(json.dumps(dict(job=job,step_a_m2=j)))
            for _ in range(300):
                v=c.get('/api/jobs/'+job).json()
                if v['status']=='completed':break
                if v['status'] not in ('queued','running'):raise RuntimeError(v['error'])
                time.sleep(.5)
            else:raise TimeoutError('Carrier model did not finish within its budget.')
            r=c.get('/api/jobs/'+job+'/cavity-loss');r.raise_for_status()
            active=r.json()['active_model'];print(job,j,active['qualified'],active['threshold_current_density_a_m2'],flush=True)
            c.get('/api/jobs/'+job+'/export').raise_for_status()


def audit_native(state,receipt):
    """Independent stiff integration and steady carrier balance using dimensionless test controls."""
    from scipy.integrate import solve_ivp
    from scipy.optimize import brentq
    from backend.laser_rates import steady
    trials=[]
    for i in range(3):
        job=read(state/f'current-{i}.json')['job'];folder=state/'runs'/job
        m=read(folder/'metadata.json');cfg=m['config']['active_model'];p=m['active_model']
        k=p['total_rate_s'];tau=cfg['carrier_lifetime_ns']*1e-9;nt=p['threshold_sheet_density_m2'];scale=nt/(k*tau)
        th=p['threshold_current_density_a_m2'];beta=cfg['spontaneous_fraction'];slope=cfg['sheet_gain_slope_m2_s'];tr=cfg['transparency_m2']
        with np.load(folder/'arrays.npz') as raw:d=dict(raw)
        currents=d['rate_current_a_m2']; xs=d['rate_steady_carriers_m2']/nt;ys=d['rate_steady_photons_m2']/scale
        errors=[];balances=[]
        for J,x,y in zip(currents,xs,ys):
            drive=J/th
            def F(v):return (1-beta)*v+beta*(k/(slope*nt))*v/(1-v)-drive
            xc=brentq(F,0.,1-1e-13,xtol=1e-15,rtol=1e-15)
            yc=drive-(1-beta)*xc
            errors.extend([abs(xc-x),abs(yc-y)]);g=slope*(x*nt-tr)/k
            balances.extend([abs(drive-x-g*y),abs((g-1)*y+beta*x)])
        # Independent implementation integrates SI time rate equations with carrier and
        # photon numbers scaled only to keep the stiff method's tolerances comparable.
        pump=cfg['injection_efficiency']*cfg['step_current_density_a_m2']/1.602176634e-19
        def ode(t,u):
            N,S=u[0]*nt,u[1]*scale;g=slope*(N-tr)
            return [(pump-N/tau-g*S)/nt,((g-k)*S+beta*N/tau)/scale]
        T=d['rate_time_s'];check=solve_ivp(ode,(0.,float(T[-1])),[0.,0.],method='BDF',t_eval=T,rtol=2e-10,atol=[1e-13,1e-14])
        if not check.success:raise RuntimeError(check.message)
        tx=d['rate_carriers_m2']/nt;ty=d['rate_photons_m2']/scale
        xend,yend=steady(np.array([cfg['step_current_density_a_m2']]),cfg,p)
        xzero,yzero=steady(np.array([0.,.5*th,2*th]),cfg,p,beta=0)
        ratio=p['partial_rates_s']['left']/p['partial_rates_s']['right']
        sel=d['rate_right_steady_w_m2']>0
        trials.append(dict(job=job,current_density_a_m2=cfg['step_current_density_a_m2'],current_over_threshold=cfg['step_current_density_a_m2']/th,
          passive_qualified=m['loss_accounting']['qualified'],threshold_current_density_a_m2=th,photon_lifetime_s=p['photon_lifetime_s'],measured_partial_rates_s=p['partial_rates_s'],
          carrier_density_at_threshold_m2=nt,positive=bool(min(tx.min(),ty.min(),ys.min(),xs.min())>=0),
          max_steady_balance=float(max(balances)),max_bracket_vs_steady=float(max(errors)),
          zero_beta_limit=bool(np.allclose(xzero,[0.,.5,1.]) and np.allclose(yzero,[0.,0.,1.])),
          independent_bdf_max_scaled=float(max(np.max(abs(check.y[0]-tx)),np.max(abs(check.y[1]-ty)))),
          endpoint_vs_algebra_scaled=float(max(abs(tx[-1]-xend[0]),abs(ty[-1]-yend[0]))),
          max_port_ratio_error=float(np.max(abs(d['rate_left_steady_w_m2'][sel]/d['rate_right_steady_w_m2'][sel]-ratio))),
          peak_photons_m2=float(np.max(d['rate_photons_m2'])),steady_right_w_m2=d['rate_right_steady_w_m2'].tolist(),
          current_sweep_a_m2=currents.tolist(),passive_meep_seconds=m['wall_seconds'],active_model_seconds=p['compute_seconds'],worker_seconds=m['total_seconds'],versions=m['versions'],
          hashes={key:sha(folder/key) for key in ('config.json','project.json','implementation.zip','metadata.json','arrays.npz')}))
    r=read(receipt.parent/'laser-rates-replay.json')
    gates=dict(passive=all(t['passive_qualified'] for t in trials),nonnegative=all(t['positive'] for t in trials),
        steady_balance=max(t['max_steady_balance'] for t in trials)<=1e-8,independent_steady=max(t['max_bracket_vs_steady'] for t in trials)<=1e-8,
        zero_spontaneous_limit=all(t['zero_beta_limit'] for t in trials),independent_transient=max(t['independent_bdf_max_scaled'] for t in trials)<=1e-5,
        settled_step=max(t['endpoint_vs_algebra_scaled'] for t in trials)<=.001,emission_split=max(t['max_port_ratio_error'] for t in trials)<=1e-10,
        exported_replay=r['passed'])
    report=dict(schema='isophotonix-effective-sheet-laser-qualification-v1',protocol_sha256=sha(REG),cases=trials,gates=gates,
        scope=read(REG)['scope'],replay_sha256=sha(receipt.parent/'laser-rates-replay.json'))
    data=json.dumps(report,indent=2,allow_nan=False)+'\n'
    with receipt.open('x') as f:f.write(data)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['acquire','analyze','replay'])
    p.add_argument('--state',type=Path,required=True);p.add_argument('--receipt',type=Path);p.add_argument('--notebook-python',type=Path)
    a=p.parse_args()
    if a.action=='acquire':acquire(a.state.resolve())
    elif a.action=='analyze':audit_native(a.state.resolve(),a.receipt)
    else:
        from verify_causal_film import replay
        replay(a.state.resolve(),a.receipt,a.notebook_python,case='laser')
