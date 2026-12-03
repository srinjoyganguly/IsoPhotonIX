"""Give the finite source its complete 6-sigma trailing tail and audit actual staggered waveforms."""
import argparse
from pathlib import Path

import numpy as np

from scripts.differential_bend import (APERTURE_PROTOCOL,LOAD_PROTOCOL,PROTOCOL,VENDORS,
                                      configuration,inverse_material,name,terminal_decay)

SOURCE_PROTOCOL='docs/verification/differential-bend-source-protocol.json'


def _complex(values):
    return np.stack([np.real(values),np.imag(values)],axis=-1).tolist()


def native_waveform(native,sim):
    import fdtdx
    import jax.numpy as jnp
    from scripts.calibrate_loaded_ring3d import LIGHT
    from scripts.curved_ring_coupler import fingerprint
    dt_s=float(sim.time_step_duration)
    dt=dt_s*LIGHT*1e6
    waves=np.asarray([1.5,1.525,1.5483870967741937,1.55,1.575,1.6])
    masks={}
    for cut in (8,12):
        switch=fdtdx.OnOffSwitch(end_time=(cut/.14)*1e-6/LIGHT)
        masks[cut]=np.asarray(switch.calculate_on_list(time_step_duration=dt_s,num_total_time_steps=sim.time_steps_total),dtype=bool)
    if not np.array_equal(np.asarray(native._is_on_at_time_step_arr),masks[12]):
        raise ValueError('Installed source switch differs from the registered 12-sigma mask.')
    index=np.asarray(native._time_step_to_on_idx)
    for mask in masks.values():
        if not np.array_equal(index[mask],np.flatnonzero(mask)):
            raise ValueError('Unexpected discontinuity in native source time mapping.')
    n=int(np.flatnonzero(masks[12])[-1])+1
    t=np.arange(n)*dt
    kernel=np.exp(2j*np.pi*t[None,:]/waves[:,None])*dt
    report={}
    for component,offsets,extra in (('E',native._time_offset_E,.5),('H',native._time_offset_H,0.)):
        # FDTDX updates the magnetic field with the incident E at step+0.5,
        # and the electric field with the incident H at the integer step.
        axis_records={}
        for axis,plane in enumerate(np.asarray(offsets)):
            unique=np.unique(plane)
            if len(unique)>8:
                raise ValueError('Expected an axis-normal guided-mode source with uniform plane time offsets.')
            samples=[]
            for off in unique:
                offset=float(off)+extra
                clock=jnp.asarray(index[:n],dtype=jnp.float32)
                stamp=(clock+extra+jnp.asarray(off,dtype=jnp.float32))*dt_s
                val=np.asarray(native.temporal_profile.get_amplitude(time=stamp,period=native.wave_character.get_period(),
                               phase_shift=native.wave_character.phase_shift),dtype=float)*native.static_amplitude_factor
                shifted=t+offset*dt
                exact=np.exp(-.5*(.14*shifted-6.)**2)*np.cos(2*np.pi*shifted/1.55)*native.static_amplitude_factor
                selected={}
                for cut,mask in masks.items():
                    values=val*mask[:n]
                    spectrum=kernel@values
                    selected[cut]={'on_steps':int(np.count_nonzero(mask)),'signed_dc_integral_um_c':float(np.sum(values)*dt),
                        'dc_over_carrier':float(abs(np.sum(values)*dt/spectrum[3])),'complex_spectrum':_complex(spectrum),
                        'last_enabled_sample':float(val[np.flatnonzero(mask)[-1]])}
                samples.append({'offset_steps':offset,'sites':int((plane==off).sum()),
                                'max_abs_native_minus_analytic':float(np.max(abs(val-exact))),
                                'eight_sigma':selected[8],'twelve_sigma':selected[12]})
            axis_records['xyz'[axis]]=samples
        report[component]=axis_records
    return {'wavelength_um':waves.tolist(),'dt_um_c':dt,'pulse_center_um_c':6/.14,
            'native_mask_sha256':{str(s):fingerprint(a) for s,a in masks.items()},'fields':report}


def run(vendor,mesh,angle,fixture,placement,scale,output):
    from scripts.curved_ring_coupler import acquire_config
    cfg=configuration(vendor,mesh,angle,fixture,placement,scale)
    cfg.update(study='differential-bend-complete-gaussian',pulse_end_um_c=12/.14,
               source_width_per_um=.14,source_peak_sigma=6,source_switch_end_sigma=12)
    # Native source shape and grid are unchanged. Record actual E/H time sampling once
    # for every signed x source at each stack/mesh; vertical modes are measured separately.
    probe=native_waveform if fixture in ('x','y') and placement=='nominal' and scale==1 else None
    return acquire_config(cfg,name(vendor,mesh,angle,fixture,placement,scale)+'-matched-loss',output,inverse_material,
        ('scripts/differential_bend.py','scripts/differential_bend_source.py',PROTOCOL,LOAD_PROTOCOL,APERTURE_PROTOCOL,SOURCE_PROTOCOL),
        terminal_decay=terminal_decay,waveform_probe=probe)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--vendor',choices=VENDORS,required=True);p.add_argument('--mesh',type=int,choices=(20,24),required=True)
    p.add_argument('--angle',type=int,choices=(90,270),required=True);p.add_argument('--fixture',choices=('x','y','isolation','arc'),required=True)
    p.add_argument('--placement',choices=('nominal','moved'),required=True);p.add_argument('--duration-scale',type=int,choices=(1,2),default=1)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    m=run(a.vendor,a.mesh,a.angle,a.fixture,a.placement,a.duration_scale,a.output)
    print(m['device_name'],m['performance'],flush=True)
