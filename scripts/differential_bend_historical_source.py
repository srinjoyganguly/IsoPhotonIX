"""Repeat the matched r24 isolated semicircle and bus-launched junction at the full Gaussian duration."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np

from scripts.differential_bend_analysis import _ranges,fingerprint

PROTOCOL=Path('docs/verification/differential-bend-historical-source-protocol.json')


def original(directory,entry):
    stem=entry['stem'];receipt=directory/(stem+'.json');trace=directory/(stem+'.npz')
    r=json.loads(receipt.read_bytes())
    if (fingerprint(receipt)!=entry['original_receipt_sha256'] or fingerprint(trace)!=entry['original_trace_sha256']
            or r['performance']['acquisition_id']!=entry['original_id']):
        raise ValueError('Historical source identity changed for '+stem)
    return r


def acquire(directory,out,entry):
    from scripts.curved_ring_coupler import acquire_config
    from scripts.isolated_ring_bend_material import half_ring_inverse
    previous=original(directory,entry)
    config=copy.deepcopy(previous['config'])
    config['pulse_end_um_c']=12/.14
    return acquire_config(config,entry['stem'],out,half_ring_inverse,('scripts/differential_bend_historical_source.py',str(PROTOCOL)))


def read_stream(path,stem):
    from scripts.curved_ring_coupler import spectrum
    native=path/(stem+'.json')
    m=json.loads(native.read_bytes());m['receipt_sha256']=fingerprint(native)
    f=path/(stem+'.npz')
    if fingerprint(f)!=m['arrays_sha256']:raise ValueError('Corrupted new stage.')
    with np.load(f,allow_pickle=False) as raw:
        return m,spectrum(raw),spectrum(raw,.8),raw['neff'].copy()


def differences(s,t,p0,p1,q0,q1):
    power=abs(t)**2-abs(s)**2;phase=np.angle(t*s.conj())
    p=p0&p1;q=q0&q1
    return {'power_masks_8_12_joint_ranges':[_ranges(p0),_ranges(p1),_ranges(p)],
            'phase_masks_8_12_joint_ranges':[_ranges(q0),_ranges(q1),_ranges(q)],
            'power_sensitive_ranges':_ranges(p&(abs(power)>.02)),'phase_sensitive_ranges':_ranges(q&(abs(phase)>.10)),
            'joint_power_max_abs_difference':float(np.max(abs(power[p]))) if p.any() else None,
            'joint_phase_max_abs_difference_rad':float(np.max(abs(phase[q]))) if q.any() else None,
            'center_1550':{'eight_s':[float(s[100].real),float(s[100].imag)],'twelve_s':[float(t[100].real),float(t[100].imag)],
                           'eight_power':abs(s[100])**2,'twelve_power':abs(t[100])**2,'power_delta':power[100],
                           'phase_delta_rad':phase[100],'power_valid_both':bool(p[100]),'phase_valid_both':bool(q[100])}}


def summarize(old,new,out):
    from scripts.curved_ring_coupler_analysis import column
    from scripts.isolated_ring_bend import complex_array,measure
    protocol=json.loads(PROTOCOL.read_bytes());stages={};cases={}
    for entry in protocol['raw_inputs']:
        r=original(old,entry);s=read_stream(new,entry['stem'])[0]
        cfg=dict(r['config'],pulse_end_um_c=12/.14)
        if s['config']!=cfg or not all(r[k]==s[k] for k in ('material_sha256','plane_material_hash','source_profile_hash','source_material_hash','versions','device_name')):
            raise ValueError('Unmatched boundary, aperture, version or source on '+entry['stem'])
        if not all(r['performance'][k]==s['performance'][k] for k in ('grid_shape','steps','dt_seconds')):
            raise ValueError('Unequal sampling.')
        stages[entry['stem']]={'original_id':entry['original_id'],'corrected_id':s['performance']['acquisition_id'],
            'new_trace_sha256':s['arrays_sha256'],'new_receipt_sha256':fingerprint(new/(entry['stem']+'.json')),
            'original_cuda_event_s':r['performance']['cuda_event_elapsed_seconds'],'new_timing':s['performance'],'new_wall_s':s['wall_s']}
    rules=json.loads(Path('docs/verification/isolated-ring-bend-protocol.json').read_bytes())['gates']
    for vendor in ('lumerical','tidy3d'):
        bends=[];columns=[];incident=[]
        for path in (old,new):
            bend=measure(path,vendor,24,rules)['spectrum'];bends.append(bend)
            ref=read_stream(path,f'{vendor}-r24-bus-reference-bus')
            dev=read_stream(path,f'{vendor}-r24-coupler-bus')
            columns.append(column(ref,dev)['channels'])
            leg=read_stream(path,f'{vendor}-r24-leg-reference-leg')
            incident.append((ref[1][:,0,0],leg[1][:,0,1]))
        bands={}
        for name,amplitude,power_mask,phase_mask in (('bend_through','t_tangent','channel_only_transmission_power','channel_only_transmission_phase'),
                                                     ('bend_return','r_tangent','channel_only_return_power','channel_only_return_phase')):
            a,b=bends
            bands[name]=differences(complex_array(a[amplitude]),complex_array(b[amplitude]),
                    np.asarray(a[power_mask],bool),np.asarray(b[power_mask],bool),
                    np.asarray(a[phase_mask],bool),np.asarray(b[phase_mask],bool))
        for port in columns[0]:
            a,b=[c[port] for c in columns]
            bands['coupler_bus_launch_'+port]=differences(np.asarray(a['re'])+1j*np.asarray(a['im']),
                np.asarray(b['re'])+1j*np.asarray(b['im']),np.asarray(a['power_valid'],bool),np.asarray(b['power_valid'],bool),
                np.asarray(a['phase_valid'],bool),np.asarray(b['phase_valid'],bool))
        ratios={}
        for i,axis in enumerate(('bus','leg')):
            value=incident[1][i]/incident[0][i]
            ratios[axis]={'center_magnitude_ratio':abs(value[100]),'center_phase_change_rad':np.angle(value[100]),
                          'band_max_fractional_magnitude_change':float(np.max(abs(abs(value)-1))),
                          'band_max_abs_phase_change_rad':float(np.max(abs(np.angle(value))))}
        cases[vendor]={'normalized_channels':bands,'incident_source_spectral_ratio':ratios}
    result={'schema':1,'protocol_sha256':fingerprint(PROTOCOL),'samples':201,'band_um':[1.5,1.6],'stages':stages,'cases':cases,
            'scope':'Locked r24 half-bend and single forward bus-launch column, with matched native dielectric tensors, port apertures, and spatial source. Short and long Gaussian switches refer to the same 6-sigma-centered temporal Gaussian. Full rings remain outside this control.'}
    out.write_text(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('acquire','summarize'))
    p.add_argument('--archive',type=Path,required=True);p.add_argument('--new',type=Path,required=True)
    p.add_argument('--stem');p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.action=='acquire':
        e=next(x for x in json.loads(PROTOCOL.read_bytes())['raw_inputs'] if x['stem']==a.stem)
        m=acquire(a.archive,a.new,e);print(m['device_name'],m['performance'],flush=True)
    else:summarize(a.archive,a.new,a.output)
