"""Cross-check sampled optical linewidths against SciPy, exact passive lines and native runs."""
import argparse
from hashlib import sha256
import json
import re
from pathlib import Path

import numpy as np
import scipy
from scipy.signal import find_peaks, peak_widths

from backend.dataset_catalog import analysis_archive
from backend.resonance import C_UM_THZ, SKIND, inspect_spectrum, normalize_spectrum
from backend.resonance_io import recorded_catalog, recorded_spectrum
from scripts.loaded_ring_poles import BAND_UM, SPECTRAL_WAVES
from scripts.loaded_ring_x_registration import archive, digest as registration_digest
from scripts.qualify_loaded_ring_poles import positive_dft_channels

PROTOCOL = Path('docs/verification/resonance-inspector-protocol.json')
HISTORICAL = Path('docs/verification/loaded-ring-sampling-control.json')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def trace(wavelength, power, mask, label):
    document = {'schema':SKIND,'schema_version':1,'wavelength_um':wavelength.tolist(),
                'power':power.tolist(),'source':{'label':label}}
    if mask is not None:
        document['valid_bin'] = mask.tolist()
    return document


def independent(doc, kind):
    """Independent SciPy contour and fractional sample-index crossing converted to vacuum wavelengths."""
    data = normalize_spectrum(doc)
    x = np.array(data['wavelength_um'])
    p = np.array([0. if v is None else v for v in data['power']])
    good = np.array([v is not False for v in data['valid_bin']])
    groups = np.split(np.flatnonzero(good), np.flatnonzero(np.diff(np.flatnonzero(good)) != 1)+1)
    found = {}
    for g in groups:
        if len(g) < 3:
            continue
        y = p[g] if kind=='peak' else -p[g]
        ids, properties = find_peaks(y, prominence=(None,None))
        if len(ids) == 0:
            continue
        info = tuple(properties[k] for k in ('prominences','left_bases','right_bases'))
        _,_,a,b = peak_widths(y,ids,rel_height=.5,prominence_data=info)
        left,right = np.interp(a,np.arange(len(g)),x[g]),np.interp(b,np.arange(len(g)),x[g])
        for pt,lp,rp,pr in zip(ids,left,right,info[0],strict=True):
            found[int(g[pt])] = (float(lp),float(rp),float(pr))
    return found


def compare(doc, kind='peak'):
    result = inspect_spectrum(doc,kind)
    sc = independent(doc,kind)
    measured = {f['index']:f for f in result['features'] if f['width']}
    if set(measured)!=set(sc):
        raise ValueError('SciPy and the measured inspector disagree on interior extrema.')
    err_w,err_p = 0.,0.
    for index,f in measured.items():
        a,b,pr = sc[index]
        err_w = max(err_w,abs(f['width']['left']['wavelength_um']-a),
                          abs(f['width']['right']['wavelength_um']-b))
        err_p = max(err_p,abs(f['prominence']-pr))
    if err_w>3e-13 or err_p>1e-12:
        raise ValueError('Independent contour/physical crossings disagree.')
    best = max(result['features'],key=lambda f:f['prominence'] or 0, default=None)
    return {'count': result['sample_count'], 'valid':result['valid_samples'], 'unknown':result['unverified_samples'],
            'extrema':len(result['features']), 'interior_features_checked':len(measured),
            'maximum_scipy_crossing_difference_um':err_w,'maximum_scipy_prominence_difference':err_p,
            'principal_feature': best}


def analytic():
    rows=[]
    for irregular in (False,True):
        f0,gamma=192.97123,.18879
        u=np.linspace(-31.24,29.87,2501)
        if irregular:u+=.008*np.sin(.71*np.arange(len(u)))
        freq=f0+gamma*u
        power=.045+.890/(1+4*u*u)
        for kind in ('peak','dip'):
            doc=trace(C_UM_THZ/freq,power if kind=='peak' else 1-power,np.ones(len(freq),bool),'Passive Lorentzian power')
            row=compare(doc,kind)
            f=row['principal_feature']
            row.update(kind=kind,irregular=irregular,analytic_f0_thz=f0,analytic_gamma_thz=gamma,
                       analytic_q=f0/gamma,relative_q_error=f['qualified_q']/(f0/gamma)-1,
                       relative_width_error=f['width']['frequency_thz']/gamma-1)
            if abs(row['relative_q_error'])>.01 or abs(row['relative_width_error'])>.01:
                raise ValueError('Passive reference failed a registered 1% gate.')
            rows.append(row)
    return rows


def measured_history(mesh, historical):
    record, receipt = archive(mesh)
    source = analysis_archive(receipt.with_name(record['arrays_file']))
    if digest(source)!=record['arrays_sha256']:
        raise ValueError('Historical field archive SHA differs from the original receipt.')
    with np.load(source, allow_pickle=False) as s:
        waves=s['wavelength_um']
        inside=(waves>=BAND_UM[0]) & (waves<=BAND_UM[1])
        coarse=trace(waves[inside],abs(s['s'][inside,2])**2,s['valid_bins'][inside],f'Historical r{mesh} original drop')
        basis=s['basis_wavelength_um']
        ref={'t':s['reference_time_um_c'],'incident':s['reference_projections'][:,0,:,0],'basis':basis}
        dev={'t':s['device_time_um_c'],'drop':s['device_projections'][:,2,:,1],'basis':basis}
        full=abs(positive_dft_channels(dev,'drop')[-1]/positive_dft_channels(ref,'incident')[-1])**2
    dense=trace(SPECTRAL_WAVES,full,None,f'Historical r{mesh} dense DFT of the same stored fields')
    old, new = compare(coarse), compare(dense)
    for row, saved in [(old,historical['old_published_and_raw_coarse']['wavelength_um']),
                       (new,historical['old_8sigma_dense_windows'][-1]['peak_um'])]:
        if abs(row['principal_feature']['wavelength_um']-saved)>1e-9:
            raise ValueError('Previously registered spectral extremum mismatch.')
    return {'native_archive_sha256':digest(source),'native_record_sha256':registration_digest(receipt),
            'coarse_8sigma':old,'same_fields_dense_8sigma':new}


def corrected(folder, key):
    case=folder/(key+'-case.json')
    record=json.loads(case.read_bytes())
    raw=folder/record['raw_spectra']['name']
    if digest(raw)!=record['raw_spectra']['sha256'] or raw.stat().st_size!=record['raw_spectra']['bytes']:
        raise ValueError('Native corrected spectrum identity mismatch.')
    with np.load(raw,allow_pickle=False) as s:
        if list(s['window_fraction'])!=[.8,.9,1.]:raise ValueError('Unexpected source observation windows.')
        row=compare(trace(s['wavelength_um'],abs(s['drop'][-1])**2,None,'Corrected pulse '+key))
    f=row['principal_feature']
    registered=record['window_DFT_half_max'][-1]
    if abs(f['wavelength_um']-registered['peak_um'])>1e-9 or abs(f['power']-registered['peak_power'])>1e-9:
        raise ValueError('Corrected temporal-window peak changed.')
    return {'raw_spectra_sha256':digest(raw),'native_record_sha256':digest(case),'measurement':row,
            'whole_time_record_um_c':record['temporal_intervals_um_c'],
            'original_absolute_half_maximum_width_nm':registered['fwhm_nm'],
            'finite_record_fourier_spacing_nm':record['approx_fourier_wavelength_nm'],
            'producer_native_nearest_peak_mask_wavelength_um':record['local_power_gates_nearest_wavelength_um'],
            'producer_temporal_pole_qualified':record['verified_single_temporal_pole'],
            'producer_standalone_width_qualified':record['standalone_FWHM_qualified']}


def commercial(attachment):
    manifest = json.loads(Path('docs/verification/isolated-ring-vendor-references.json').read_bytes())
    source = manifest['files_fetched_and_verified']['s_parameters']
    if digest(attachment)!=source['sha256'] or attachment.stat().st_size!=source['bytes']:
        raise ValueError('Published Ansys attachment does not match the checked public source.')
    lines = attachment.read_text().splitlines()
    marker = '("port2","TE",1,"port1",1,"transmission")'
    pos = next(i for i,line in enumerate(lines) if line.replace(' ','')==marker)
    count = int(re.fullmatch(r'[(]([0-9]+),[ ]*3[)]',lines[pos+1]).group(1))
    freq_hz, magnitude, _ = np.loadtxt(lines[pos+2:pos+2+count]).T
    waves = C_UM_THZ/(freq_hz*1e-12)
    use = (waves>=BAND_UM[0])&(waves<=BAND_UM[1])
    doc = trace(waves[use],magnitude[use]**2,None,'Ansys published TE port2 from port1 magnitude squared')
    q = compare(doc)
    tidy = manifest['references']['tidy3d']
    return {'ansys':{'published_source':source,'quantity':'Published magnitude squared on the vendor frequency grid, inside the same vacuum-wavelength band as our dense data. No vendor phase is compared. The attachment provides no per-sample qualification mask.',
                      'measurement':q},
            'tidy3d':{'article':tidy['add_drop_article'],'power_provenance':tidy['power_provenance']['kind'],
                      'notebook_sha256':tidy['power_provenance']['notebook_sha256'],
                      'figure_wavelength_per_pixel_nm':tidy['power_provenance']['horizontal_pixel_nm'],
                      'recorded_figure_peak_um':tidy['loaded_ring']['central_peak_um'],
                      'qualified_width':None,'reason':'The pinned notebook figure supplies a digitized power trace only. Pixels are not native frequency samples. The separately bundled IsoPhotonIX run on this geometry uses its own measured wavelengths and masks.'}}


def run(folder,attachment):
    historic=json.loads(HISTORICAL.read_bytes())['meshes']
    return {'schema_version':1,'protocol_sha256':digest(PROTOCOL),'sampling_control_sha256':digest(HISTORICAL),
            'implementation_sha256':digest(Path('backend/resonance.py')),'scipy_version':scipy.__version__,
            'method':'Scipy peak prominence and half-width in sample coordinates, independently mapped onto the native wavelength grid. Classical 3 dB linewidth is distinct when local background is finite.',
            'native_scope':'These are native IsoPhotonIX FDTDX GPU outputs at public geometries. Fine frequency evaluation on an existing finite time record increases only the sampling density. Missing per-bin masks remain unknown; the producer has separate nearest-peak and duration gates.',
            'commercial_power_evidence':commercial(attachment), 'analytic':analytic(),'historical':{m:measured_history(m,historic[str(m)]) for m in (20,24)},
            'corrected':{k:corrected(folder,k) for k in ('r20-zero-t1','r20-plus-half-t1','r24-zero-t1')},
            'bundled_native':{r['id']:{'peak':compare(recorded_spectrum(r['id'])),
                                       'dip':compare(recorded_spectrum(r['id'],'through'),'dip') if 'through' in r['channels'] else None}
                              for r in recorded_catalog()}}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('datasets/loaded-ring-poles'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--ansys-attachment',type=Path,default=Path('datasets/loaded-ring-x-registration-preflight/ansys-four-port.txt'))
    args=parser.parse_args()
    args.output.write_text(json.dumps(run(args.data,args.ansys_attachment),indent=2,ensure_ascii=False,allow_nan=False)+'\n')
