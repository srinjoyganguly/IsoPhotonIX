"""Compute matched straight and bend transfer, uncertainty masks and finite-gate receipts from native CUDA traces."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.differential_bend import BASIS, VENDORS, WAVES, configuration, name


def fingerprint(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read_stage(directory,vendor,r,angle,fixture,placement,scale=1):
    stem=name(vendor,r,angle,fixture,placement,scale)+'-matched-loss'
    native=directory/(stem+'.json')
    receipt=json.loads(native.read_bytes())
    values=native.with_suffix('.npz')
    if fingerprint(values)!=receipt['arrays_sha256']:
        raise ValueError(f'Native time trace checksum mismatch for {stem}.')
    config=receipt['config']
    expected=configuration(vendor,r,angle,fixture,placement,scale)
    if config.get('source_switch_end_sigma')==12:
        expected.update(study='differential-bend-complete-gaussian',pulse_end_um_c=12/.14,
                        source_width_per_um=.14,source_peak_sigma=6,source_switch_end_sigma=12)
    if config!=json.loads(json.dumps(expected)):
        raise ValueError(f'Physical configuration differs from registration in {stem}.')
    g=config['geometry']
    if ((g['vendor'],g['resolution'],g['angle_deg'],g['fixture'],g['terminal_placement'])!=(vendor,r,angle,fixture,placement)
            or g['termination']!='matched-loss' or receipt['performance']['platform']!='gpu'
            or 'NVIDIA' not in receipt['device_name']):
        raise ValueError(f'Identity mismatch for {stem}.')
    with np.load(values,allow_pickle=False) as a:
        data=dict(a)
    return receipt,data


def dft(data,fraction):
    t=data['time_um_c']
    n=int(len(t)*fraction)
    samples=data['projections'][:n]
    frequencies=2*np.pi/WAVES
    kernel=np.exp(1j*frequencies[:,None]*t[:n])*(t[1]-t[0])
    signal=(kernel@samples.reshape(n,-1)).reshape(len(WAVES),*samples.shape[1:])
    basis=data['basis_wavelengths_um']
    if not np.array_equal(basis,BASIS):
        raise ValueError('Unregistered modal basis.')
    ix=np.clip(np.searchsorted(basis,WAVES,side='right')-1,0,len(basis)-2)
    weight=(WAVES-basis[ix])/(basis[ix+1]-basis[ix])
    rows=np.arange(len(WAVES))
    return (1-weight[:,None,None])*signal[rows,:,ix]+weight[:,None,None]*signal[rows,:,ix+1]


def guided_beta(transfer,wavelength,index,length):
    k=2*np.pi/wavelength
    phi=np.angle(transfer)
    winding=np.rint((k*index*length-phi)/(2*np.pi))
    return (phi+2*np.pi*winding)/length


def straight(data,signed,frac):
    s=dft(data,frac)
    incident=s[:,0,signed]
    through=s[:,1:,signed]/incident[:,None]
    n=np.interp(WAVES,BASIS,data['neff'][0])
    beta1=guided_beta(through[:,0],WAVES,n,1)
    beta2=guided_beta(through[:,1]/through[:,0],WAVES,n,1)
    beta=guided_beta(through[:,1],WAVES,n,2)
    backward=s[:,0,1-signed]/incident
    relative=abs(incident)/np.max(abs(incident))
    return {'incident':incident,'relative':relative,'through':through,'beta':beta,
            'backward':backward,'plane_phase':np.maximum(abs(beta1-beta),abs(beta2-beta)),
            'power_error':np.max(abs(abs(through)**2-1),axis=1)}


def pulse_centroid(data,port,signed,filtered):
    t=data['time_um_c']
    index=list(data['basis_wavelengths_um']).index(1.55)
    a=data['projections'][:,port,index,signed].astype(float)
    if filtered:
        m=4*len(t)
        f=np.abs(np.fft.fftfreq(m,d=t[1]-t[0]))
        u=np.clip((f-1/1.60)/(1/1.50-1/1.60),0,1)
        band=np.sin(np.pi*u)**2
        band[(u<=0)|(u>=1)]=0
        padded=np.pad(a,(len(t),m-2*len(t)))
        a=np.fft.ifft(np.fft.fft(padded)*band).real
        t=t[0]+(np.arange(m)-len(t))*(t[1]-t[0])
    weights=a**2
    if np.sum(weights)<=0:
        raise ValueError('Missing independent temporal signal.')
    return float(np.sum(t*weights)/np.sum(weights))


def residual(data):
    history=data['field_statistics_step_peak_meansquare']
    if not np.isfinite(history).all() or np.any(history[:,1:]<0):
        raise ValueError('Whole-volume field stability diagnostic is invalid.')
    return float(history[-1,2]/max(history[:,2]))


def angular(stages,angle,frac):
    signed=int(angle==270)
    x=straight(stages['x'][1],signed,frac)
    y=straight(stages['y'][1],signed,frac)
    arc=dft(stages['arc'][1],frac)
    iso=dft(stages['isolation'][1],frac)
    incident=x['incident']
    loading=arc[:,0,signed]/incident
    transmission=arc[:,1,signed]/incident
    reflection=arc[:,0,1-signed]/incident-x['backward']
    tangent=transmission*np.exp(-.75j*(x['beta']+y['beta']))
    iso_f=iso[:,0,signed]/incident-1
    iso_r=iso[:,0,1-signed]/incident-x['backward']
    dark=iso[:,1,signed]/incident
    native,iso_meta=stages['arc'][0],stages['isolation'][0]
    x_meta,y_meta=(stages[a][0] for a in ('x','y'))
    matching=(native['source_profile_hash']==x_meta['source_profile_hash']==iso_meta['source_profile_hash']
              and native['source_material_hash']==x_meta['source_material_hash']==iso_meta['source_material_hash']
              and native['plane_material_hash']==iso_meta['plane_material_hash']
              and all(h==native['plane_material_hash'][0] for h in x_meta['plane_material_hash'])
              and all(h==native['plane_material_hash'][1] for h in y_meta['plane_material_hash']))
    edge=max(float(np.max(m['mode_edge_fraction'])) for m,d in stages.values())
    stable=max(residual(d) for m,d in stages.values())
    checks={
        'registered_source_planes':np.full(len(WAVES),matching),
        'finite_time_field_norm':np.full(len(WAVES),stable<=1e-4),
        'modal_edge':np.full(len(WAVES),edge<=.05),
        'incident_signal':(x['relative']>=.03)&(y['relative']>=.03),
        'reference_power':(x['power_error']<=.02)&(y['power_error']<=.02),
        'reference_backward':(abs(x['backward'])<=.03)&(abs(y['backward'])<=.03),
        'reference_phase':(x['plane_phase']<=.04)&(y['plane_phase']<=.04),
        'matched_incident':(abs(abs(loading)-1)<=.05)&(abs(np.angle(loading))<=.06),
        'no_arc_leakage':abs(dark)<.01,
        'no_arc_incident':(abs(iso_f)<.02)&(abs(iso_r)<.02),
        'collected_power':abs(transmission)**2+abs(reflection)**2<=1.05,
        'transmission_floor':abs(transmission)>=.10}
    return {'x':x,'y':y,'t':tangent,'r':reflection,'forward':transmission,'loading':loading,'dark':dark,
            'joint_load_input_deviation':np.maximum(abs(iso_f),abs(iso_r)),'checks':checks,
            'worst_sampled_field_residual':stable,'max_aperture_edge_fraction':edge,
            'reference_backward':np.maximum(abs(x['backward']),abs(y['backward']))}


def extra_delay(full):
    k=2*np.pi/WAVES
    region=np.flatnonzero(abs(WAVES-1.55)<=.002000000000001)
    order=region[np.argsort(k[region])]
    phi=np.unwrap(np.angle(full[order]))
    return float(np.polyfit(k[order],phi,1)[0])


def _masks(checks):
    return np.logical_and.reduce(list(checks.values()))


def _ranges(mask):
    padded=np.r_[False,mask,False].astype(int)
    a,b=np.flatnonzero(np.diff(padded)==1),np.flatnonzero(np.diff(padded)==-1)
    return [[int(i),int(j-1)] for i,j in zip(a,b)]


def _sample(arr,i):
    v=np.asarray(arr)[i]
    if np.iscomplexobj(v):
        return [float(v.real),float(v.imag)]
    return float(v)


def evaluate(directory,vendor,r,placement,scales=None):
    stages={};angles={};curves={};measurements={}
    for angle in (90,270):
        stages[angle]={f:read_stage(directory,vendor,r,angle,f,placement,(scales or {}).get((angle,f),1))
                       for f in ('x','y','isolation','arc')}
        curves[angle]=[angular(stages[angle],angle,frac) for frac in (.8,.9,1.)]
        final=curves[angle][-1]
        dt=np.maximum.reduce([abs(e['t']-final['t']) for e in curves[angle][:-1]])
        dr=np.maximum.reduce([abs(e['r']-final['r']) for e in curves[angle][:-1]])
        checks={**final['checks'],'transmission_time':dt<=.02}
        refl_floor=np.maximum.reduce([np.full(len(WAVES),.01),3*final['reference_backward'],3*dr])
        angles[angle]={'valid_t':_masks(checks),'checks':checks,'r_phase':_masks(checks)&(dr<=.02)&(abs(final['r'])>refl_floor),
                       'final':final,'dt':dt,'dr':dr}
        measurements[angle]={f:{'json':name(vendor,r,angle,f,placement,(scales or {}).get((angle,f),1))+'-matched-loss.json',
                              'arrays_sha256':m['arrays_sha256'],'cpu_wall_s':m['wall_s'],'performance':m['performance'],
                              'field_norm_residual':residual(data),'material_hash':m['material_sha256'],
                              'plane_hashes':m['plane_material_hash'],'source_hash':m['source_profile_hash']}
                      for f,(m,data) in stages[angle].items()}
    ratios=[b['t']/a['t'] for a,b in zip(curves[90],curves[270])]
    window_beta=[np.mean([curves[a][i][axis]['beta'] for a in (90,270) for axis in ('x','y')],axis=0)
                 for i in range(len(ratios))]
    window_samples=[{'ratio':ratio,'straight_beta':beta,'delay_um_c':extra_delay(ratio)}
                    for ratio,beta in zip(ratios,window_beta)]
    q=ratios[-1];radius=VENDORS[vendor][0];length=np.pi*radius
    window=np.maximum.reduce([abs(np.angle(v*q.conj())) for v in ratios[:-1]])
    dphi=extra_delay(q)
    td={}
    for filtered in (False,True):
        delays=[]
        for angle in (90,270):
            s=int(angle==270)
            dat=stages[angle]['arc'][1]
            delays.append(pulse_centroid(dat,1,s,filtered)-pulse_centroid(dat,0,s,filtered))
        td['common_band' if filtered else 'raw']=delays[1]-delays[0]
    rel=abs(td['common_band']-dphi)/max(abs(dphi),1e-15)
    beta_prior=np.mean([curves[a][-1][axis]['beta'] for a in (90,270) for axis in ('x','y')],axis=0)
    wrapped=np.angle(q)
    orders=np.rint((beta_prior*length-wrapped)/(2*np.pi)).astype(int)
    phases=wrapped+orders*2*np.pi
    nojump=np.max(abs(np.diff(np.unwrap(wrapped))))<np.pi/2
    branch=(abs(phases-beta_prior*length)<=np.pi/2)&nojump&(dphi>0)&(rel<=.15)
    checks={'both_angles':angles[90]['valid_t']&angles[270]['valid_t'],'duration_ratio_phase':window<=.05,
            'centroid_group_consistent':np.full(len(WAVES),rel<=.15 and dphi>0)}
    return {'q':q,'valid':_masks(checks),'checks':checks,'angles':angles,'conditional_branch':branch,
            'conditional_phase':phases,'winding':orders,'ng':dphi/length,'group_delay_um_c':dphi,
            'centroid_delay_um_c':td,'centroid_relative_error':rel,'window_phase':window,'window_samples':window_samples,'measurements':measurements}


def report_case(e):
    centers={}
    for wavelength in (1.5483870967741937,1.55):
        i=int(np.argmin(abs(WAVES-wavelength)))
        arcs={}
        for a,v in e['angles'].items():
            f=v['final'];arcs[str(a)]={
                'tangent_t':_sample(f['t'],i),'physical_t':_sample(f['forward'],i),
                't_power':abs(f['forward'][i])**2,'r':_sample(f['r'],i),'r_power':abs(f['r'][i])**2,
                'r_phase_valid':bool(v['r_phase'][i]),'window_dt':_sample(v['dt'],i),'window_dr':_sample(v['dr'],i),
                'x_ref_power_error':_sample(f['x']['power_error'],i),'y_ref_power_error':_sample(f['y']['power_error'],i),
                'straight_neff_x':_sample(f['x']['beta'],i)*wavelength/(2*np.pi),
                'straight_neff_y':_sample(f['y']['beta'],i)*wavelength/(2*np.pi),
                'ref_backward':_sample(f['reference_backward'],i),'dark_amplitude':abs(f['dark'][i]),
                'joint_load_input_deviation':_sample(f['joint_load_input_deviation'],i),
                'source_loading':_sample(f['loading'],i),'failed_checks':[s for s,m in v['checks'].items() if not m[i]]}
        centers[str(wavelength)]={'q':_sample(e['q'],i),'power_ratio':abs(e['q'][i])**2,
            'signed_phase_rad':np.angle(e['q'][i]),'window_phase_rad':_sample(e['window_phase'],i),
            'conditional_winding':int(e['winding'][i]),'conditional_winding_gate':bool(e['conditional_branch'][i]),
            'conditional_extra_phase_rad':_sample(e['conditional_phase'],i),'qualified':bool(e['valid'][i]),'angles':arcs}
    return {'center':centers,'group_delay_um_c':e['group_delay_um_c'],'group_index':e['ng'],
            'centroid_delay_um_c':e['centroid_delay_um_c'],'centroid_relative_error':e['centroid_relative_error'],
            'valid_bin_ranges':_ranges(e['valid']),'valid_count':int(e['valid'].sum()),
            'angle_failed_bin_ranges':{str(a):{k:_ranges(~m) for k,m in v['checks'].items() if not m.all()} for a,v in e['angles'].items()},
            'acquisitions':e['measurements']}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True);parser.add_argument('--vendor',choices=VENDORS,required=True)
    parser.add_argument('--mesh',type=int,choices=(20,24),required=True);parser.add_argument('--placement',choices=('nominal','moved'),required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.write_text(json.dumps(report_case(evaluate(args.data,args.vendor,args.mesh,args.placement)),indent=2,allow_nan=False)+'\n')
