"""Summarize the open-straight native field and time-window control without changing curvature gates."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.differential_bend_analysis import WAVES,fingerprint,residual,straight
from scripts.differential_bend_residual import RESIDUAL_PROTOCOL


def late_signal(raw,angle):
    t=raw['time_um_c'];signed=int(angle==270)
    b=int(np.argmin(abs(raw['basis_wavelengths_um']-1.55)))
    p=raw['projections'][:,0,b,signed].astype(float)
    late=t>=t[-1]-40
    samples=p[late];dt=t[1]-t[0];weights=np.hanning(len(samples));c=samples.mean()
    mean_ac_rms=float(np.sqrt(np.mean((samples-c)**2)))
    frequencies=np.fft.rfftfreq(len(samples),dt)
    samples_ft=np.fft.rfft((samples-c)*weights)
    use=(frequencies>=1/1.60)&(frequencies<=1/1.50)
    var=float(np.sum(abs(samples_ft[use])**2)/max(np.sum(abs(samples_ft)**2),np.finfo(float).tiny))
    peak=float(np.max(abs(p)))
    history=raw['field_statistics_step_peak_meansquare']
    htime=history[:,0]*t[-1]/history[-1,0]
    inwindow=(htime>=htime[-1]-40)&(history[:,2]>0)
    slope=np.polyfit(htime[inwindow],np.log(history[inwindow,2]),1)[0]
    return dict(window_um_c=float(t[-1]-t[late][0]),late_mean_over_pulse_peak=float(c/peak),
                late_ac_rms_over_peak=mean_ac_rms/peak,late_demeaned_hann_optical_fft_bin_count=int(np.count_nonzero(use)),
                late_demeaned_hann_optical_fraction=var,first_two_samples_over_peak=(p[:2]/peak).tolist(),
                global_log_norm_slope_per_um_c=float(slope))


def summarize(data,output):
    result={}
    i=int(np.argmin(abs(WAVES-1.55)))
    for angle in (90,270):
        signed=int(angle==270);fixed=f'lumerical-r20-{angle}-x-nominal-t2-matched-loss'
        paired=f'lumerical-r20-{angle}-continuous-null-t2'
        rows={};modes=[];infos=[]
        for method,stem in (('damped',fixed),('continuous',paired)):
            m=json.loads((data/(stem+'.json')).read_bytes())
            if m['arrays_sha256']!=fingerprint(data/(stem+'.npz')):
                raise ValueError('Nonmatching native trace.')
            with np.load(data/(stem+'.npz')) as d:
                z=straight(d,signed,1.);scope=late_signal(d,angle)
                rows[method]={'raw_sha256':m['arrays_sha256'],'whole_field_residual':residual(d),
                              'qualifies_original_1e_minus4_decay_gate':bool(residual(d)<=1e-4),
                              'center_through_power':float(abs(z['through'][i,0])**2),'center_back_amp':float(abs(z['backward'][i])),
                              'spatial':json.loads((data/(stem+'-spatial.json')).read_bytes()),'native_time_trace':scope,
                              'native_performance':m['performance'],'native_wall_s':m['wall_s']}
                modes.append(z);infos.append(m)
        source_match=(infos[0]['source_profile_hash']==infos[1]['source_profile_hash'] and
                      infos[0]['source_material_hash']==infos[1]['source_material_hash'] and
                      infos[0]['plane_material_hash']==infos[1]['plane_material_hash'])
        if not source_match:raise ValueError('Continuous and damped terminal cross section/source mismatch.')
        ratio=rows['damped']['whole_field_residual']/rows['continuous']['whole_field_residual']
        result[str(angle)]={'source_and_aperture_digests_match':True,'stages':rows,'residual_damped_over_continuous':ratio,
                            'preregistered_factor_two_consistency':bool(.5<=ratio<=2.),
                            'abs_center_through_change':float(abs(modes[0]['through'][i,0]-modes[1]['through'][i,0])),
                            'abs_center_backward_change':float(abs(modes[0]['backward'][i]-modes[1]['backward'][i]))}
    receipt={'schema':1,'protocol_sha256':fingerprint(Path(RESIDUAL_PROTOCOL)),'cases':result,
             'scope':'Direct native field measurement on the Ansys r20 straight controls. Whole-volume mean-square uses solver E/H field units without a permittivity weight. The spatial mean-field fraction is the energy of the temporal mean divided by temporal mean-square over the recorded late window. It describes near-static fields at this duration and resolution. No subtraction or refitting enters a bend acceptance gate.'}
    output.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--data',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path);args=parser.parse_args();summarize(args.data,args.output)
