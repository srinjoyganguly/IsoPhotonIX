"""Separate wavelength sampling from waveform changes using the same historical native fields."""
import argparse
import json
from pathlib import Path
import numpy as np
from backend.dataset_catalog import analysis_archive
from scripts.loaded_ring_poles import BAND_UM,SPECTRAL_WAVES,linewidth
from scripts.loaded_ring_x_registration import archive,digest,key,read
from scripts.qualify_loaded_ring_poles import finite_json,positive_dft_channels,read_signals

PROTOCOL=Path('docs/verification/loaded-ring-sampling-control-protocol.json')


def evaluate(data,mesh):
    meta,old_json=archive(mesh);raw=analysis_archive(old_json.with_name(meta['arrays_file']))
    if digest(raw)!=meta['arrays_sha256']:raise ValueError('Historical raw archive digest mismatch.')
    dm,dp=read(data,key(mesh,'zero'));rm,rp=read(data,key(mesh,'bottom-reference'))
    matched={}
    for role,new in [('reference',rm),('device',dm)]:
        matched[role]={field:new['native'][field]==meta['stages'][role][field]
                       for field in ('material_sha256','source_E_sha256','source_H_sha256')}
    if not all(all(v.values()) for v in matched.values()):raise ValueError('Historical and corrected spatial controls differ.')
    with np.load(raw,allow_pickle=False) as z:
        b=z['basis_wavelength_um'];w=z['wavelength_um']
        archival=max((p for p in meta['qualified_peaks'] if BAND_UM[0]<=p['wavelength_um']<=BAND_UM[1]),key=lambda p:p['drop_power'])
        within=np.where((w>=BAND_UM[0])&(w<=BAND_UM[1]))[0]
        old_coarse=abs(z['s'][:,2])**2;idx=within[np.argmax(old_coarse[within])]
        if abs(w[idx]-archival['wavelength_um'])>1e-9 or abs(old_coarse[idx]-archival['drop_power'])>1e-9:
            raise ValueError('Archive and directly read coarse grid disagree.')
        r={'t':z['reference_time_um_c'],'incident':z['reference_projections'][:,0,:,0],'basis':b}
        d={'t':z['device_time_um_c'],'drop':z['device_projections'][:,2,:,1],'basis':b}
        old=abs(positive_dft_channels(d,'drop')/positive_dft_channels(r,'incident'))**2
    new=abs(positive_dft_channels(read_signals(dp),'drop')/positive_dft_channels(read_signals(rp),'incident'))**2
    original=[linewidth(SPECTRAL_WAVES,p) for p in old];corrected=[linewidth(SPECTRAL_WAVES,p) for p in new]
    cstep=np.max(np.diff(w[within]))*1000
    return finite_json(dict(source_archives=dict(historical_native=digest(raw),historical_record=digest(old_json),
                corrected_native=dm['arrays_sha256'],corrected_incident=rm['arrays_sha256']),
                independent_spatial_matches=matched,old_published_and_raw_coarse=archival,
                old_max_coarse_spacing_nm=cstep,matched_dense_spacing_nm=1000*np.max(np.diff(SPECTRAL_WAVES)),
                old_8sigma_dense_windows=original,new_12sigma_dense_windows=corrected,
                old_dense_minus_coarse_peak_height=original[-1]['peak_power']-archival['drop_power'],
                corrected_minus_old_dense_peak_height=corrected[-1]['peak_power']-original[-1]['peak_power'],
                corrected_minus_old_dense_peak_position_nm=1000*(corrected[-1]['peak_um']-original[-1]['peak_um']),
                max_dense_absolute_power_difference_by_window=np.max(abs(new-old),axis=1),
                matched_final_max_height_and_position_below_sensitivity=(abs(corrected[-1]['peak_power']-original[-1]['peak_power'])<.02 and
                                1000*abs(corrected[-1]['peak_um']-original[-1]['peak_um'])<.30)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--mesh',type=int,choices=(20,24),nargs='+',default=[20,24])
    a=p.parse_args();out={'schema':1,'protocol_sha256':digest(PROTOCOL),'meshes':{m:evaluate(a.data,m) for m in a.mesh},
                         'scope':'Unshifted devices only. Sampling effect holds the exact same historical raw field fixed. The matched-grid difference is the entire old/new numerical difference; shared spatial identities alone cannot establish a unique temporal cause.'}
    a.output.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
