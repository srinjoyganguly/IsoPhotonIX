"""Compare the actual matched 8/12-sigma native stages; track original cutoff exposure."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.differential_bend_analysis import WAVES,angular,dft,fingerprint,read_stage,residual,straight
from scripts.differential_bend import name
from scripts.differential_bend_source import SOURCE_PROTOCOL


def extrema(values):
    return [float(np.min(values)),float(np.max(values))]


def packed(z):
    return [float(z.real),float(z.imag)]


def summarize(old,new,output):
    rows={};pairs={};centers=[int(np.argmin(abs(WAVES-v))) for v in (1.5483870967741937,1.55)]
    old_names=sorted(f.stem for f in old.glob('*-matched-loss.json'))
    for angle in (90,270):
        signed=int(angle==270)
        for placement in ('nominal','moved'):
            for scale in (1,2):
                for role in ('x','y','isolation','arc'):
                    case=('lumerical',20,angle,role,placement,scale)
                    stem=name(*case)+'-matched-loss'
                    if stem not in old_names or not (new/(stem+'.json')).is_file():continue
                    a,ra=read_stage(old,*case);b,rb=read_stage(new,*case)
                    if (a['config']['geometry']!=b['config']['geometry'] or a['config']['ports']!=b['config']['ports']
                            or not all(a[key]==b[key] for key in ('source_material_hash','source_profile_hash','plane_material_hash','material_sha256','versions'))
                            or not np.array_equal(ra['time_um_c'],rb['time_um_c'])):
                        raise ValueError('The source crossover must preserve all spatial and sample identities.')
                    res_a,res_b=residual(ra),residual(rb)
                    rows[stem]={'raw_sha256_8':a['arrays_sha256'],'raw_sha256_12':b['arrays_sha256'],
                                'steps':a['performance']['steps'],'global_field_residual_8':res_a,
                                'global_field_residual_12':res_b,'improvement_factor':res_a/res_b,
                                'decay_hypothesis_pass':bool(res_b<=1e-4 and 10*res_b<=res_a),
                                'cuda_event_s_8':a['performance']['cuda_event_elapsed_seconds'],
                                'cuda_event_s_12':b['performance']['cuda_event_elapsed_seconds']}
                    if role in ('x','y'):
                        v0,v1=straight(ra,signed,1),straight(rb,signed,1)
                        ratio=v1['incident']/v0['incident']
                        rows[stem].update(incident_ratio_magnitude_range=extrema(abs(ratio)),
                            incident_phase_shift_rad_range=extrema(np.angle(ratio)),
                            center=[{'wavelength_um':WAVES[i],'measured_incident_ratio':packed(ratio[i]),
                                'delta_1um_through_abs':abs(v1['through'][i,0]-v0['through'][i,0]),
                                'delta_return_abs':abs(v1['backward'][i]-v0['backward'][i])} for i in centers])
                    if 'source_waveform' in b:
                        samples=[p for orient in b['source_waveform']['fields'].values() for values in orient.values() for p in values]
                        def carrier_amplitude(p,cut):
                            u,v=p[cut+'_sigma']['complex_spectrum'][3]
                            return complex(u,v)
                        ratios=np.asarray([carrier_amplitude(p,'twelve')/carrier_amplitude(p,'eight') for p in samples])
                        rows[stem]['native_yee_source_waveforms']={
                            'carrier_magnitude_ratio_12_over_8_range':extrema(abs(ratios)),
                            'carrier_phase_shift_12_minus_8_rad_range':extrema(np.angle(ratios)),
                            'offset_range_steps':extrema([p['offset_steps'] for p in samples]),
                            'eight_sigma_dc_over_carrier_range':extrema([p['eight_sigma']['dc_over_carrier'] for p in samples]),
                            'twelve_sigma_dc_over_carrier_range':extrema([p['twelve_sigma']['dc_over_carrier'] for p in samples]),
                            'max_abs_native_analytic_waveform_difference':max(p['max_abs_native_minus_analytic'] for p in samples),
                            'native_actual_switch_mask_sha256':b['source_waveform']['native_mask_sha256']}
    for placement in ('nominal','moved'):
        seq=[]
        for folder in (old,new):
            if not all((folder/(name('lumerical',20,angle,role,placement)+'-matched-loss.json')).is_file()
                       for angle in (90,270) for role in ('x','y','isolation','arc')):break
            ordered=[]
            for angle in (90,270):
                stages={role:read_stage(folder,'lumerical',20,angle,role,placement)
                        for role in ('x','y','isolation','arc')}
                ordered.append(angular(stages,angle,1))
            seq.append(ordered)
        if len(seq)!=2:continue
        q8=seq[0][1]['t']/seq[0][0]['t'];q12=seq[1][1]['t']/seq[1][0]['t']
        dp=abs(q12)**2-abs(q8)**2;ph=np.angle(q12*q8.conj())
        arcs={}
        for j,a in enumerate((90,270)):
            a0,a1=seq[0][j],seq[1][j]
            arcs[str(a)]=[{'wavelength_um':WAVES[i],'transmission_power_delta':abs(a1['t'][i])**2-abs(a0['t'][i])**2,
                'through_phase_change_rad':np.angle(a1['t'][i]*a0['t'][i].conj()),
                'return_power_delta':abs(a1['r'][i])**2-abs(a0['r'][i])**2,
                'global_field_gate_8':bool(a0['checks']['finite_time_field_norm'][i]),
                'global_field_gate_12':bool(a1['checks']['finite_time_field_norm'][i])} for i in centers]
        pairs[placement]={'per_angle':arcs,'ratio_delta_power_range':extrema(dp),'ratio_phase_change_rad_range':extrema(ph),
                  'differential_center':[{'wavelength_um':WAVES[i],'8_sigma_ratio':packed(q8[i]),'12_sigma_ratio':packed(q12[i]),
                                         'delta_ratio_power':dp[i],'wrapped_ratio_phase_change_rad':ph[i]} for i in centers]}
    result={'schema':1,'protocol_sha256':fingerprint(Path(SOURCE_PROTOCOL)),'matched_8_and_12_sigma_stage_count':len(rows),
        'original_stages_without_matched_corrected_comparison':sorted(set(old_names)-set(rows)),
        'source_evidence':{'installed_fdtdx_version':'0.6.2','upstream_profile':'https://github.com/ymahlau/fdtdx/blob/v0.6.2/src/fdtdx/objects/sources/profile.py',
            'center_in_sigma':6,'old_cutoff_in_sigma':8,'old_envelope_at_cutoff':float(np.exp(-2)),
            'new_cutoff_in_sigma':12,'new_envelope_at_cutoff':float(np.exp(-18))},
        'exposure':{'potentially_exposed_native_workers':{
             'scripts/calibrate_loaded_ring3d.py':'FDTDX 3D loaded-ring acquisitions use PULSE_END=2*4/.14 um/c and a .14 Gaussian width. Subsequent reciprocal wall, geometry, dispersion and checkpoint wrappers and analyses that consume these native outputs inherit the waveform.',
             'scripts/curved_ring_coupler.py':'Historical 100 nm curved-bus coupler, semicircle bend and straight launch references used the same cutoff. Downstream port/return, registration/fractional cell, temporal-dispersion and historical bridge analyses that read these acquisitions inherit it.',
             'scripts/straight_registration.py':'Matched-axis GPU registration experiments inherit the historical curved worker source by default. An exact source-cutoff sensitivity control on the historical r24 bend and coupler is registered separately.'},
             'outside_that_setting':{'backend/adapters/fdtdx_ports3d_adapter.py':'Native modal project workflow uses 12 sigma; its independently replayed five-bin result used that source.',
             'scripts/calibrate_layout_ports3d.py':'Separate 0.16-width / 62.5 um/c source setting (10 sigma). This experiment does not evaluate that cutoff.',
             'scripts/calibrate_ring.py':'Meep defines its own GaussianSource cutoff convention. Do not assign the FDTDX profile timing to Meep, MPB or the local Tidy3D eigenmode calculations.'},
             'interpretation':'Potential exposure identifies a source convention, not a measured error on every dependent number. Keep historical native spectra and accepted/failed masks as acquired. The measured changes below apply only to checked pairs.'},
        'matched_stages':rows,'differential_cases':pairs}
    output.write_text(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('old','new','output'):p.add_argument('--'+arg,type=Path,required=True)
    a=p.parse_args();summarize(a.old,a.new,a.output)
