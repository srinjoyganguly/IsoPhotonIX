"""Cross-check passive loaded-ring poles with measured linewidths on the very same device."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import numpy as np

from scripts.loaded_ring_poles import (
    BAND_UM,CHANNELS,PROTOCOL,SPECTRAL_WAVES,common_poles,field_observations,linewidth)
from scripts.loaded_ring_x_registration import digest,key,read
from scripts.loaded_ring_x_spectra import FRACTIONS,WAVES,extract,native,straight


def read_signals(path):
    with np.load(path,allow_pickle=False) as ar:
        t=ar['time_um_c']; basis=ar.get('projection_wavelengths_um',np.array([1.49,1.52,1.55,1.58,1.61]))
        p=ar['projections'];center=np.flatnonzero(np.isclose(basis,1.55,rtol=0,atol=1e-12))
        if len(center)!=1:raise ValueError('Physical 1550 nm port basis absent.')
        probes=ar['ring_Hz']; guided=p[:,2,center[0],1]
        signals=np.column_stack((probes,guided))
        return dict(t=t,signals=signals,basis=basis,drop=p[:,2,:,1],incident=p[:,0,:,0],probes=ar['probe_xyz_grid'])


def positive_dft_channels(record, quantity):
    t=record['t'];p=record[quantity];basis=record['basis']
    out=np.empty((len(FRACTIONS),len(SPECTRAL_WAVES)),complex)
    cuts=[0]+[int(f*len(t)) for f in FRACTIONS];dt=t[1]-t[0]
    for k in range(0,len(SPECTRAL_WAVES),48):
        sl=slice(k,min(k+48,len(SPECTRAL_WAVES)));waves=SPECTRAL_WAVES[sl]
        j=np.searchsorted(basis,waves)-1;alpha=(waves-basis[j])/(basis[j+1]-basis[j])
        total=np.zeros((len(waves),len(basis)),complex);idx=np.arange(len(waves))
        for n,(lo,hi) in enumerate(zip(cuts,cuts[1:])):
            phasor=np.exp(2j*np.pi*t[None,lo:hi]/waves[:,None])
            total+=phasor@p[lo:hi]*dt
            out[n,sl]=(1-alpha)*total[idx,j]+alpha*total[idx,j+1]
    return out


def reference(public):
    manifest=json.loads(Path('docs/verification/isolated-ring-vendor-references.json').read_bytes())
    path=public/'ansys-four-port.txt';expected=manifest['files_fetched_and_verified']['s_parameters']
    if digest(path)!=expected['sha256']:raise ValueError('Public Ansys S attachment mismatch.')
    lines=path.read_text().splitlines()
    header='("port2","TE",1,"port1",1,"transmission")'
    i=next(k for k,line in enumerate(lines) if line.replace(' ','')==header)
    n=int(re.fullmatch(r'\((\d+),\s*3\)',lines[i+1]).group(1))
    freq,mag,_=np.loadtxt(lines[i+2:i+2+n]).T;w=299792458e6/freq;p=mag**2
    o=np.argsort(w);width=linewidth(w[o],p[o]);width['halfpower_Q_previously_reported']=manifest['references']['lumerical']['loaded_ring']['published_half_maximum'][0]['loaded_q_half_max']
    width['power_data_sha256']=expected['sha256'];width['source_url']=expected['url']
    width['scope']='Direct published S21 magnitude squared, with no fit, curve shift or measured decay traces.'
    return width


def finite_json(obj):
    if isinstance(obj,dict):return {k:finite_json(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [finite_json(v) for v in obj]
    if isinstance(obj,(np.bool_,bool)):return bool(obj)
    if isinstance(obj,(np.integer,int)):return int(obj)
    if isinstance(obj,(np.floating,float)):
        if not np.isfinite(obj):return None
        return float(obj)
    if isinstance(obj,np.ndarray):return finite_json(obj.tolist())
    return obj


def details_file(path,record):
    serialized=(json.dumps(finite_json(record),allow_nan=False,separators=(',',':'))+'\n').encode()
    if path.exists() and path.read_bytes()!=serialized:
        raise FileExistsError('Preserve existing analysis of a different numerical definition: '+str(path))
    if not path.exists():path.write_bytes(serialized)
    return {'name':path.name,'bytes':len(serialized),'sha256':hashlib.sha256(serialized).hexdigest()}


def case(data,outdir,mesh,pos,scale):
    import meep as mp
    started=time.monotonic()
    name=key(mesh,pos,scale);m,device_path=read(data,name);lo,lower_path=read(data,key(mesh,'bottom-reference'))
    lower=native(data,mesh,'bottom-reference');upper=native(data,mesh,'top-reference')
    dev=native(data,mesh,pos,scale)
    eligibility=extract(dev,straight(lower),straight(upper))
    device,straight_record=read_signals(device_path),read_signals(lower_path)
    if not np.array_equal(device['probes'],straight_record['probes']):raise ValueError('Straight noise probes changed coordinates.')
    groups=field_observations(device['t'],device['signals'])
    single,consensus,attempts=common_poles(groups,device['t'],device['signals'],straight_record['t'],straight_record['signals'],include_diagnostics=True)
    stages={'device':m['arrays_sha256'],'straight':lo['arrays_sha256'],
            'top_straight':upper['receipt']['arrays_sha256']}
    rank_raw=details_file(outdir/(name+'-roots.json'),dict(raw_sha256=stages,root_lists=groups))
    drop=positive_dft_channels(device,'drop')/positive_dft_channels(straight_record,'incident')
    power=abs(drop)**2;measurements=[linewidth(SPECTRAL_WAVES,p) for p in power]
    spectral_raw=outdir/(name+'-spectra.npz')
    if spectral_raw.is_file():
        with np.load(spectral_raw,allow_pickle=False) as orig:
            if not np.array_equal(orig['drop'],drop) or not np.array_equal(orig['wavelength_um'],SPECTRAL_WAVES):
                raise ValueError('Existing independent ring spectrum differs.')
    else:
        np.savez_compressed(spectral_raw,wavelength_um=SPECTRAL_WAVES,window_fraction=FRACTIONS,drop=drop)
    final=measurements[-1];peak_nm=1000*final['peak_um']
    close=[v for v in consensus if abs(v['wavelength_nm']-peak_nm)<=.30]
    width_samples=[v['q'] for v in measurements]
    common_peak=int(np.argmin(abs(WAVES-final['peak_um'])))
    peak_valid=bool(eligibility['power_valid'][common_peak,2])
    q_drift=None if any(v is None for v in width_samples) else np.ptp(width_samples)/np.median(width_samples)
    native_resolution=1/device['t'][-1]
    width_resolved=(final['q'] is not None and (1/final['peak_um'])/final['q']>=2*native_resolution)
    spectral_checks={'independent_halfmax_in_all_windows':all(v['eligible'] for v in measurements),
                     'time_stability':q_drift is not None and q_drift<=.15,
                     'sampling_shift':np.ptp([v['peak_um'] for v in measurements])*1000<=.3,
                     'registered_power_at_peak':peak_valid,'true_temporal_resolution':width_resolved}
    qualified_width=all(spectral_checks.values())
    q_agrees=None if len(close)!=1 or final['q'] is None else abs(close[0]['q']/final['q']-1)
    return finite_json(dict(name=name,scale=scale,mesh=mesh,position=pos,acquisition_id=m['native']['performance']['acquisition_id'],
        native_raw_sha256=stages,pole_protocol_sha256=digest(PROTOCOL),solver_versions={'meep':mp.__version__,
        'harminv':str(next(iter(sorted((Path(sys.prefix)/'conda-meta').glob('harminv-*.json')))).name.split('-')[1])},
        code_sha256={f:digest(f) for f in ('scripts/loaded_ring_poles.py','scripts/qualify_loaded_ring_poles.py')},
        temporal_intervals_um_c=[float(device['t'][0]),float(device['t'][-1])],probe_grid_indices=device['probes'],
        native_angular_frequency_sign='Time envelope exp(-i*2*pi*(f_r+i*f_i)*t), f_i<0 for passive poles.',
        full_root_lists=rank_raw,root_counts_by_channel={ch:{'returned':sum(len(v) for v in cases.values()),
             'eligible':sum(sum(bool(entry['eligible']) for entry in v) for v in cases.values())} for ch,cases in groups.items()},
        individual_signal_clusters=single,cross_signal_cluster_attempts=attempts,all_cross_probe_clusters=consensus,central_candidates=close,
        window_DFT_half_max=measurements,raw_spectra={'name':spectral_raw.name,'bytes':spectral_raw.stat().st_size,'sha256':digest(spectral_raw)},
        local_power_gates_nearest_wavelength_um=WAVES[common_peak],linewidth_checks=spectral_checks,
        fourier_bin_cycles_per_um=native_resolution,approx_fourier_wavelength_nm=final['peak_um']**2*native_resolution*1000,
        ratio_FWHM_to_one_Fourier_bin=None if final['q'] is None else (1/final['peak_um'])/(final['q']*native_resolution),
        verified_single_temporal_pole=len(close)==1 and peak_valid,measured_Q_FWHM_over_windows_relative_span=q_drift,
        relative_Q_pole_to_linewidth_residual=q_agrees,standalone_FWHM_qualified=qualified_width,
        loaded_Q_optical_time_and_frequency_qualified=bool(qualified_width and len(close)==1 and q_agrees<=.15),
        analysis_wall_s=time.monotonic()-started))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for arg in ('data','public','outdir','output'):ap.add_argument('--'+arg,type=Path,required=True)
    ap.add_argument('--mesh',type=int,choices=(20,24,28))
    ap.add_argument('--position',choices=('zero','plus-half','minus-half'))
    ap.add_argument('--scale',type=int,choices=(1,2),default=1)
    a=ap.parse_args();a.outdir.mkdir(parents=True,exist_ok=True)
    if (a.mesh is None)!=(a.position is None):raise ValueError('Pass mesh and position together for one completed case.')
    if a.mesh is not None:
        name=key(a.mesh,a.position,a.scale)
        target=a.outdir/(name+'-case.json')
        if target.exists():raise FileExistsError('Existing analyzed case: '+name)
        target.write_text(json.dumps(case(a.data,a.outdir,a.mesh,a.position,a.scale),allow_nan=False,separators=(',',':'))+'\n')
    rows={p.name[:-10]:json.loads(p.read_bytes()) for p in sorted(a.outdir.glob('*-case.json'))}
    for name,record in rows.items():
        for item in ('full_root_lists','raw_spectra'):
            if digest(a.outdir/record[item]['name'])!=record[item]['sha256']:raise ValueError(name+' raw output mismatch')
    if a.mesh is None:
        if not all(key(m,p) in rows for m in (20,24) for p in ('zero','plus-half','minus-half')):
            raise ValueError('All primary native devices are required before publishing the combined Q receipt.')
        registered={p.stem for p in a.data.glob('r*-t*.json') if 'reference' not in p.name and p.stem.endswith(('-t1','-t2'))}
        if registered!=set(rows):raise ValueError('Missing or unexpected native device analyses.')
        report={'schema':1,'protocol_sha256':digest(PROTOCOL),'cases':rows,'commercial_native':reference(a.public),
                'physics':'All extracted damping describes the loaded, passive cavity. Multiple poles, modal interference, the finite time record, radiation into unobserved channels and unequal external couplings can invalidate a single-line rate interpretation. These acquisitions do not identify a unique intrinsic loss or the two external coupling rates. Raw harmonic-inversion roots and independent direct spectra are checksum-addressed at the stated local paths.'}
        a.output.write_text(json.dumps(report,separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':main()
