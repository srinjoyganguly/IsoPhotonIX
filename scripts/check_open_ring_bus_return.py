"""Measure the coherent change to a saved open semicircle's return when its bus is present."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts.loaded_ring_direction import WAVELENGTHS,configuration as monitored,material
from scripts.loaded_ring_direction_analysis import modes
from scripts.loaded_ring_x_registration import ROOT,digest
from scripts.qualify_ring_upper_response import serial

PROTOCOL=ROOT/'docs/verification/open-ring-return-intervention-protocol.json'
TYPES=('leg-reference-leg','bend-leg','coupler-leg')
DIRECTORIES={'8sigma':'ring-substructures-20261202','8sigma-duration-x2':'ring-substructures-20261202/duration-x2',
             '12sigma':'differential-bend-historical-source'}


def load(case,root):
    records=[];raws=[];hashes={}
    for kind in TYPES:
        f=root/(case+'-'+kind+'.json');npz=f.with_suffix('.npz')
        if not f.is_file() or not npz.is_file():return None
        m=json.loads(f.read_bytes())
        if m['performance']['platform']!='gpu' or 'NVIDIA' not in m['device_name'] or not m['performance']['cuda_event_elapsed_seconds']:
            raise ValueError('The historic comparison requires real native CUDA traces.')
        if digest(npz)!=m['arrays_sha256']:raise ValueError('Native open-ring fields failed the checksum.')
        with np.load(npz,allow_pickle=False) as src:a=dict(src)
        if not np.isfinite(a['projections']).all():raise ValueError('Nonfinite historic port traces.')
        hashes[kind]=[digest(f),m['arrays_sha256'],m['performance']['acquisition_id']]
        records.append(m);raws.append(a)
    same=('geometry','duration_um_c','pulse_end_um_c','basis_um','wavelength_um','launch')
    first=records[0]
    for m,a in zip(records,raws):
        if any(m['config'][k]!=first['config'][k] for k in same):raise ValueError('Mismatched open device, source or duration.')
        if any(m[k]!=first[k] for k in ('source_profile_hash','source_material_hash','sources','versions','device_name')):
            raise ValueError('Source fields, source aperture or native implementation differ.')
        if not np.array_equal(a['time_um_c'],raws[0]['time_um_c']):raise ValueError('Native time axes differ.')
        j=next(i for i,p in enumerate(m['config']['ports']) if p['name']=='leg_left')
        if m['plane_material_hash'][j]!=first['plane_material_hash'][0] or m['config']['ports'][j]!=first['config']['ports'][0]:
            raise ValueError('Physical return port and modal material differ.')
    return records,raws,hashes


def measure(case,root):
    prepared=load(case,root)
    if prepared is None:
        return dict(available=False,missing=[case+'-'+k for k in TYPES if not (root/(case+'-'+k+'.json')).is_file()])
    rec,raw,hashes=prepared
    base=modes(raw[0],WAVELENGTHS);inc=base[:,:,0,1];unwanted=base[:,:,0,0]
    if np.min(abs(inc))<=1e-20:raise ValueError('Insufficient reference for native normalization.')
    maxinc=np.max(abs(modes(raw[0],np.linspace(1.5,1.6,201))[:,:,0,1]),axis=1)
    trans=base[:,:,1,1]/inc;reflection=unwanted/inc;values=[];checks=[];raw_values=[]
    for m,a in zip(rec[1:],raw[1:]):
        q=modes(a,WAVELENGTHS);ports=m['config']['ports'];i=next(j for j,p in enumerate(ports) if p['name']=='leg_left')
        channels={}
        for j,p in enumerate(ports):
            out=0 if p['inward_sign']==-1 else 1
            measured=q[:,:,j,out]-(unwanted if j==i else 0)
            channels[p['name']]=measured/inc
        ratio=q[:,:,i,1]/inc
        total=sum(abs(v)**2 for v in channels.values())
        edges=max(np.max(m['mode_edge_fraction']),np.max(rec[0]['mode_edge_fraction']))
        passed=(abs(inc)/maxinc[:,None]>=.03)&(abs(trans)**2>=.90)&(abs(trans)**2<=1.1)&(abs(reflection)**2<=.0025)
        passed&=(abs(ratio)>=.9)&(abs(ratio)<=1.1)&(abs(np.angle(ratio))<=.06)&(total<=1.05)&(edges<=.05)
        checks.append(passed);values.append(channels['leg_left'])
        raw_values.append(dict(incident_ratio=ratio,total_guided_power=total,mode_edge_max=edges))
    bare,attached=values;delta=attached-bare;reports=[]
    for i,w in enumerate(WAVELENGTHS):
        drift=max(np.max(abs(v[:,None,i]-v[None,:,i])) for v in (bare,attached,delta))
        rows=[{k:v[:,i] if isinstance(v,np.ndarray) else v for k,v in entry.items()} for entry in raw_values]
        b=bare[-1,i];l=attached[-1,i];d=delta[-1,i]
        reports.append(dict(wavelength_nm=1000*w,bare=b,with_bus=l,delta=d,bare_return_power=abs(b)**2,
            with_bus_return_power=abs(l)**2,delta_squared=abs(d)**2,interference=2*np.real(b.conj()*d),
            same_record_controls=bool(all(np.all(v[:,i]) for v in checks)),window_drift=drift,
            reference=trans[:,i],reference_return=reflection[:,i],devices=rows))
    g=rec[0]['config']['geometry'];r=rec[0]['config']
    return dict(available=True,hashes=hashes,geometry=dict(mesh=g['resolution'],radius_um=g['radius_um'],gap_um=g['edge_gap_um'],
        aperture_um=g['aperture_um'],origin_um=g['origin_um'],pml_um=g['pml_um'],leg_plane=r['ports'][0]),
        pulse_end_um_c=r['pulse_end_um_c'],duration_um_c=r['duration_um_c'],wavelengths=reports)


def check_planes(data):
    from scripts.calibrate_loaded_ring3d import fingerprint
    from scripts.isolated_ring_bend_material import half_ring_inverse
    from scripts.reciprocal_ring_wall import reciprocal_links
    stem='lumerical-r20-coupler-leg';old_meta=json.loads((data/DIRECTORIES['8sigma']/(stem+'.json')).read_bytes())
    old=old_meta['config']['geometry'];current=monitored('ring');full=current['geometry'];orig=material(full,'coupler')
    legacy=half_ring_inverse(old,'coupler')
    if fingerprint(legacy)!=old_meta['material_sha256']:raise ValueError('Historic open coupler reconstruction differs.')
    current_sha=json.loads((ROOT/'docs/verification/loaded-ring-direction-geometry.json').read_bytes())['native_full_tensor_sha256']
    if fingerprint(orig)!=current_sha:raise ValueError('Native full ring reconstruction differs.')
    old_links=reciprocal_links(legacy,1/3.48**2,1.)[0];links=reciprocal_links(orig,1/3.48**2,1.)[0]
    offset=20*(np.array(full['origin_um'])-np.array(old['origin_um']))
    if not np.allclose(offset,np.rint(offset),atol=1e-12,rtol=0):raise ValueError('Legacy cutouts are not registered on the same lattice.')
    diff=offset.round().astype(int);entries={}
    for y in (-.25,0.,.25,.75):
        sides={}
        for side,s in [('east',1),('west',-1)]:
            # Common centered 1.8-um aperture and a one-cell Yee interpolation halo on all axes.
            xyz=(np.array([s*3.1,y,0])-np.array(full['origin_um']))*20
            j=xyz.round().astype(int)-np.array([18,0,18])
            n=[36,1,36]
            sl=lambda start:(slice(None),*(slice(i-1,i+extent+1) for i,extent in zip(start,n)))
            d1=orig[sl(j)]-legacy[sl(j+diff)];d2=links[sl(j)]-old_links[sl(j+diff)]
            sides[side]=dict(max_inverse=float(np.max(abs(d1))),max_link=float(np.max(abs(d2))),
                             inverse_sites_over_1e_minus5=int(np.count_nonzero(abs(d1)>1e-5)),samples=int(d1.size))
        entries[str(y)]=sides
    return dict(full_material_sha256=current_sha,legacy_material_sha256=old_meta['material_sha256'],common_xz_aperture_um=1.8,
        open_native_aperture_um=old['aperture_um'],native_curved_aperture_um=full['aperture_um'],open_bus_plane_um=old['bus_plane_um'],
        closed_bus_plane_um=abs(current['ports'][0]['start'][0]/20+full['origin_um'][0]),offset_in_native_cells=diff,
        same_world_neighborhoods_both_unmirrored_lower_halves=entries,
        embedded_complex_substitution_eligible=False,
        reason='The matching lower portion opens into straight extensions at y=0. Legacy y=+0.75 um measurements contain the physical curved/straight transition and use a different aperture. The legacy two left drives do not supply two complete, independently observed incoming/outgoing vectors at the curved y=0 planes.')


def run(data,output):
    results={};details={}
    for label,directory in DIRECTORIES.items():
        results[label]={}
        for vendor in ('lumerical','tidy3d'):
            for mesh in (20,24):
                case=f'{vendor}-r{mesh}'
                results[label][case]=measure(case,data/directory)
    for label,study in results.items():
        for case,summary in study.items():
            if not summary['available']:continue
            other=results['8sigma-duration-x2' if label=='8sigma' else '8sigma'][case]
            for i,row in enumerate(summary['wavelengths']):
                duration=None
                if label.startswith('8sigma') and other['available']:
                    duration=max(abs(row[k]-other['wavelengths'][i][k]) for k in ('bare','with_bus','delta'))
                bound=max(.005,row['window_drift'],duration or 0)
                stable=row['same_record_controls'] and row['window_drift']<=.02 and (duration is None or duration<=.02)
                row.update(matched_duration_complex_drift=duration,resolution_amplitude=3*bound,
                    differential_resolved=bool(stable and abs(row['delta'])>3*bound))
                details[f'{label}-{case}-{i}']={s:row.pop(s) for s in ('devices','reference','reference_return')}
    audit=gzip.decompress((ROOT/'docs/verification/ring-substructure-native-audit.json.gz').read_bytes())
    audit_sha=sha256(audit).hexdigest()
    if audit_sha!='43417f85fe5692545403c7b3dd980727329ef8bb4b2baae2e9deaa7cb30192c6':
        raise ValueError('Changed independent 1550 nm audit.')
    by_receipt={r['receipt_sha256']:r for r in json.loads(audit)['centre_checks']}
    maximum_independent_error=0.
    columns=['wavelength_nm','bare','with_bus','delta','bare_return_power','with_bus_return_power','delta_squared','interference',
             'same_record_controls','window_drift','matched_duration_complex_drift','resolution_amplitude','differential_resolved']
    for study in results.values():
        for summary in study.values():
            if not summary['available']:continue
            target=next(r for r in summary['wavelengths'] if r['wavelength_nm']==1550.)
            for stage,field,entry in [('bend-leg','s11_physical','bare'),('coupler-leg','leg_left','with_bus')]:
                previous=by_receipt[summary['hashes'][stage][0]]['native_values'][field]
                residual=abs(complex(*previous)-target[entry])
                maximum_independent_error=max(maximum_independent_error,float(residual))
                if residual>1e-10:raise ValueError('Independent native 1550 nm coefficient disagrees.')
            summary['rows']=[[r[k] for k in columns] for r in summary.pop('wavelengths')]
    dfile=data/'ring-upper-response'/'historic-open-return-constraints.json';dfile.parent.mkdir(parents=True,exist_ok=True)
    dfile.write_text(json.dumps(serial(details),separators=(',',':'),allow_nan=False)+'\n')
    output.write_text(json.dumps(serial(dict(protocol_sha256=digest(PROTOCOL),script_sha256=digest(__file__),cases=results,
        spectral_columns=columns,independent_1550_audit_sha256=audit_sha,independent_1550_max_complex_residual=maximum_independent_error,
        plane_eligibility=check_planes(data),local_diagnostics_sha256=digest(dfile),local_diagnostics_name=dfile.name,
        note='Computed from historic GPU fields; no additional Maxwell integration. The source cutoff and saved time windows are physical experiment settings. Complex coefficients use [real,imaginary].')),separators=(',',':'),allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,default=ROOT/'datasets');p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.data,a.output)
