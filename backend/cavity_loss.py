"""Recover passive optical decay rates and port-resolved losses from measured free traces."""
import numpy as np


def measure_window(data,lo,hi):
    t=np.asarray(data['time_after_source_um_c']);keep=(t>=lo)&(t<=hi);t=t[keep]
    y=np.asarray(data['probe_ex'])[keep]
    if len(t)<40 or not np.allclose(np.diff(t),np.diff(t)[0],rtol=1e-8,atol=1e-12):
        raise ValueError('A uniform, source-free, sufficiently long field record is required.')
    if not np.isfinite(y).all() or max(abs(y))<=0:raise ValueError('No finite free cavity field.')
    dt=t[1]-t[0]
    rec=np.linalg.lstsq(np.column_stack((y[1:-1],y[:-2])),y[2:],rcond=None)[0]
    roots=np.roots([1,-rec[0],-rec[1]])
    good=[p for p in roots if p.imag>0 and abs(p)<1]
    if len(good)!=1:raise ValueError('Trace has no identifiable positive-frequency decaying pole.')
    p=good[0];alpha=-np.log(abs(p))/dt;omega=np.angle(p)/dt;q=omega/(2*alpha)
    envelope=np.exp(-alpha*(t-t[0]))
    basis=envelope[:,None]*np.column_stack((np.cos(omega*(t-t[0])),np.sin(omega*(t-t[0]))))
    reconstructed=basis@np.linalg.lstsq(basis,y,rcond=None)[0]
    residual=np.linalg.norm(y-reconstructed)/np.linalg.norm(y)
    def integral(key):
        a=np.asarray(data[key])[keep]
        if not np.isfinite(a).all():raise ValueError('Nonfinite source-free energy or power.')
        return float(np.sum((a[:-1]+a[1:])*.5*np.diff(t)))
    energ=integral('energy')
    if energ<=0:raise ValueError('Source-free integrated energy must be positive.')
    out={key:integral(k) for key,k in [('left','escape_front'),('right','escape_rear'),('absorption','absorbed_core')]}
    u=np.asarray(data['energy'])[keep];du=float(u[0]-u[-1]);total=sum(out.values())
    if min(out.values())<0 or total<=0 or du<=0:raise ValueError('A net source or negative dissipation prevents passive loss separation.')
    partial={name:v/energ for name,v in out.items()};shares={name:v/total for name,v in out.items()}
    return dict(window_um_c=[lo,hi],samples=len(t),frequency_per_um=float(omega/(2*np.pi)),kappa_energy_per_um_c=float(2*alpha),
            q=float(q),single_pole_probe_relative_residual=float(residual),
            integrated_energy_drop=du,integrated_outward_energy=total,integrated_energy_time=energ,
            boundary_balance_relative=abs(du-total)/du,
            poynting_vs_pole_rate_relative=abs(total/energ-2*alpha)/(2*alpha),
            partial_kappa_per_um_c=partial,partial_q={k:float(omega/v) if v>0 else None for k,v in partial.items()},
            energy_loss_fractions=shares,positive_amplitude_decay_per_um_c=float(alpha))
