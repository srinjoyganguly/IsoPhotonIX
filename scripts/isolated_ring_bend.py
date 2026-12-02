"""Reproject the saved isolated-bend and straight-leg CUDA traces at matched planes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT/'docs/verification/isolated-ring-bend-protocol.json'
VENDORS = ('lumerical','tidy3d')
MESHES = (20,24)
C_UM_PER_FS = 0.299792458


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def packed(value):
    value = np.asarray(value)
    if np.iscomplexobj(value):
        value = np.stack([value.real, value.imag], axis=-1)
    if np.issubdtype(value.dtype, np.floating):
        if not np.isfinite(value).all():
            raise ValueError('Non-finite numerical result.')
        value = np.round(value, 10)
    return value.tolist()


def complex_array(values):
    values = np.asarray(values)
    return values[...,0] + 1j*values[...,1]


def stage(directory, vendor, mesh, role):
    path = directory/f'{vendor}-r{mesh}-{role}-leg.json'
    meta = json.loads(path.read_text())
    cfg = meta['config']
    if (cfg['role'], cfg['launch'], cfg['geometry']['vendor'], cfg['geometry']['resolution']) != (role,'leg',vendor,mesh):
        raise ValueError('Acquisition identity differs from the requested setup.')
    data = path.with_suffix('.npz')
    if meta['arrays_sha256'] != sha(data):
        raise ValueError(f'Trace checksum mismatch for {data.name}.')
    if meta['performance']['platform'] != 'gpu' or 'NVIDIA' not in meta['device_name']:
        raise ValueError('Missing measured NVIDIA execution.')
    with np.load(data, allow_pickle=False) as stream:
        raw = dict(stream)
    return cfg, raw, meta, {'trace_file':data.name, 'trace_sha256':meta['arrays_sha256'],
                           'receipt_file':path.name,'receipt_sha256':sha(path),
                           'actual_device':meta['device'],'device_name':meta['device_name'],
                           'wall_seconds':meta['wall_s'],'performance':meta['performance']}


def coefficient(ref, dev, beta_prior, waves, length, lead_length):
    from scripts.phase_component_comparison import measured_beta
    incident = ref[:,0,1]
    if np.any(abs(incident)<=np.finfo(float).tiny):
        raise ValueError('No guided incident reference.')
    straight = ref[:,1,1]/incident
    beta = measured_beta(straight,waves,beta_prior,length)
    phase = np.exp(-1j*beta*lead_length)
    s21 = dev[:,1,0]/incident
    s11 = (dev[:,0,0]-ref[:,0,0])/incident
    return dict(incident=incident, straight=straight, beta_straight_rad_per_um=beta,
                incident_ratio=dev[:,0,1]/incident, reference_return=ref[:,0,0]/incident,
                s21_physical=s21,s11_physical=s11,t_tangent=s21*phase,r_tangent=s11*phase)


def group_index(wavelength, t, radius):
    """Linear fit to unwrapped phase vs vacuum wavenumber over 1548–1552 nm."""
    fit = abs(wavelength-1.55) < .00201
    k0 = 2*np.pi/wavelength[fit]
    slope, _ = np.polyfit(k0, np.unwrap(np.angle(t[fit])), 1)
    return float(slope/(np.pi*radius))


def measure(directory,vendor,mesh,rules):
    from scripts.curved_ring_coupler import spectrum, WAVES
    c_ref,ref,m_ref,receipt_ref = stage(directory,vendor,mesh,'leg-reference')
    cfg,dev,m_dev,receipt_dev = stage(directory,vendor,mesh,'bend')
    if c_ref['geometry'] != cfg['geometry'] or c_ref['duration_um_c'] != cfg['duration_um_c']:
        raise ValueError('Straight and bend geometry grid or observation duration differ.')
    for name in ('sources','versions','source_profile_hash','source_material_hash'):
        if m_ref[name] != m_dev[name]:
            raise ValueError(f'Different reference and bend {name}.')
    if m_ref['plane_material_hash'][0] != m_dev['plane_material_hash'][0]:
        raise ValueError('Incident reference material section differs from the bend.')
    p0,p1 = [p['native_um'] for p in c_ref['ports']]
    q0,q1 = [p['native_um'] for p in cfg['ports']]
    if not (q0==p0 and np.isclose(q0[1],.75) and q0[1]==q1[1] and np.isclose(p1[1],-.25)):
        raise ValueError('Unmatched reference planes or straight calibration length.')
    # The r24 Lumerical guide centers fall between lateral samples; mirrored pointwise
    # permittivity differs at the two apertures. Independently check both modal indices.
    leg_neff_difference=float(np.max(abs(dev['neff'][0]-dev['neff'][1])))
    if not np.allclose(dev['neff'][0],dev['neff'][1],atol=1e-6,rtol=0):
        raise ValueError('Straight-leg propagation constants are not equivalent.')
    if not np.array_equal(ref['time_um_c'],dev['time_um_c']):
        raise ValueError('Straight and bend sampling times differ.')
    np.testing.assert_array_equal(WAVES,cfg['wavelength_um'])
    beta_prior = np.interp(WAVES,ref['basis_wavelengths_um'],ref['neff'][0])
    def project(fraction):
        return coefficient(spectrum(ref,fraction),spectrum(dev,fraction),beta_prior,WAVES,
                           p0[1]-p1[1],q0[1]+q1[1])
    full = project(1.)
    early = project(rules['partial_window_fraction'])
    incident_ratio = full['incident_ratio']
    t, refl = full['s21_physical'], full['s11_physical']
    dt = np.abs(t-early['s21_physical'])
    dr = np.abs(refl-early['s11_physical'])
    common = ((abs(full['incident']) > rules['min_incident_amplitude_relative_to_peak']*abs(full['incident']).max())
             & (abs(abs(full['straight'])**2-1) <= rules['straight_power_absolute_difference_from_one'])
             & (abs(abs(incident_ratio)-1) <= rules['device_incident_magnitude_difference_from_one'])
             & (abs(np.angle(incident_ratio)) <= rules['device_incident_phase_rad'])
             & ((abs(t)**2+abs(refl)**2) <= rules['max_collected_power']))
    edge=max(float(np.max(m_dev['mode_edge_fraction'])),float(np.max(m_ref['mode_edge_fraction'])))
    common &= edge<=cfg['gates']['modal_edge_max']
    tvalid = common & (dt <= rules['max_absolute_complex_change_partial_to_full'])
    rvalid = common & (dr <= rules['max_absolute_complex_change_partial_to_full'])
    valid = tvalid & rvalid
    scale = rules['phase_floor_multiple_of_window_or_straight_backscatter']
    amp = rules['phase_amplitude_floor']
    tphase = valid & (abs(t) > np.maximum(amp,scale*dt))
    r_floor = np.maximum(amp,scale*np.maximum(abs(full['reference_return']),dr))
    rphase = valid & (abs(refl)>r_floor)
    radius = cfg['geometry']['radius_um']
    mid = np.argmin(abs(WAVES-1.55))
    ng = group_index(WAVES,full['t_tangent'],radius)
    ng_early = group_index(WAVES,early['t_tangent'],radius)
    series = {k:packed(full[k]) for k in ('s21_physical','s11_physical','t_tangent','r_tangent',
                                          'beta_straight_rad_per_um','straight','reference_return','incident_ratio')}
    series.update(channel_only_transmission_power=packed(tvalid),channel_only_return_power=packed(rvalid),
                  channel_only_transmission_phase=packed(tvalid & (abs(t)>np.maximum(amp,scale*dt))),
                  channel_only_return_phase=packed(rvalid & (abs(refl)>r_floor)),
                  valid_power=packed(valid),valid_transmission_phase=packed(tphase),valid_return_phase=packed(rphase),
                  window_delta_t=packed(dt),window_delta_r=packed(dr),return_phase_floor=packed(r_floor),
                  incident_amplitude_relative=packed(abs(full['incident'])/abs(full['incident']).max()))
    center=dict(transmitted_power=float(abs(t[mid])**2), reflected_power=float(abs(refl[mid])**2),
                collected_power=float(abs(t[mid])**2+abs(refl[mid])**2),
                transmission_phase_physical_rad=float(np.angle(t[mid])),
                transmission_phase_tangent_rad=float(np.angle(full['t_tangent'][mid])),
                return_phase_tangent_rad=float(np.angle(full['r_tangent'][mid])) if rphase[mid] else None,
                straight_beta_rad_per_um=float(full['beta_straight_rad_per_um'][mid]),
                effective_bend_group_index=ng, effective_bend_group_index_80pct=ng_early,
                effective_group_delay_fs=ng*np.pi*radius/C_UM_PER_FS,
                group_delay_fit_all_phase_bins_valid=bool(np.all(tphase[abs(WAVES-1.55)<.00201])),
                power_valid=bool(valid[mid]),t_phase_valid=bool(tphase[mid]),r_phase_valid=bool(rphase[mid]))
    return dict(duration_um_c=cfg['duration_um_c'],geometry=cfg['geometry'],max_mode_edge_fraction=edge,
                max_left_right_leg_mode_index_difference=leg_neff_difference,
                mode_edge_limit=cfg['gates']['modal_edge_max'],plane_coordinates_um={'input':q0,'output':q1,'reference_downstream':p1},
                credible_power_bins=int(valid.sum()),credible_transmission_phase_bins=int(tphase.sum()),
                credible_return_phase_bins=int(rphase.sum()),center_1550=center,spectrum=series,
                material_sha256=m_dev['material_sha256'],source_versions=m_dev['versions'],
                native_receipts=[receipt_ref,receipt_dev],source_hashes=m_dev['sources'])


def compare(old,new,rules,waves):
    a,b=old['spectrum'],new['spectrum']
    both=np.array(a['valid_power']) & np.array(b['valid_power'])
    mid=np.argmin(abs(waves-1.55))
    result={}
    for key,gate in [('t_tangent','valid_transmission_phase'),('r_tangent','valid_return_phase')]:
        ta,tb=complex_array(a[key]),complex_array(b[key])
        phase_ok=np.array(a[gate]) & np.array(b[gate])
        dp = abs(tb)**2-abs(ta)**2
        phase = np.angle(tb*ta.conj())
        passed=both & (abs(dp)<=rules['mesh_power_difference_absolute'])
        phase_passed=phase_ok & (abs(phase)<=rules['mesh_wrapped_phase_difference_rad'])
        result[key]=dict(power_delta_fine_minus_coarse=packed(dp),wrapped_phase_fine_minus_coarse_rad=packed(phase),
             phase_qualified_both=packed(phase_ok),power_within_tolerance=packed(passed),
             phase_within_tolerance=packed(phase_passed),qualified_both_count=int(phase_ok.sum()),
             power_pass_count=int(passed.sum()),phase_pass_count=int(phase_passed.sum()),
             phase_delta_1550_rad=float(phase[mid]) if phase_ok[mid] else None,
             power_delta_1550=float(dp[mid]) if both[mid] else None)
    return result


def compare_to_bent_mode(cases, waves, reference_path):
    catalog=json.loads(reference_path.read_text())['independent_bent_mode_prediction']
    wavelengths=np.array([1.548,1.549,1.55,1.551,1.552])
    index=np.array([np.argmin(abs(waves-w)) for w in wavelengths])
    np.testing.assert_allclose(waves[index],wavelengths,atol=1e-12,rtol=0)
    comparison={}
    for vendor in VENDORS:
        for mesh in MESHES:
            key=f'{vendor}-r{mesh}'
            case=cases[key]
            native=complex_array(case['spectrum']['t_tangent'])[index]
            group=case['center_1550']['effective_group_delay_fs']
            radius=case['geometry']['radius_um']
            beta=np.array(case['spectrum']['beta_straight_rad_per_um'])[index]
            length=np.pi*radius
            curvature_excess=-native*np.exp(-1j*beta*length)
            mode_samples=catalog['cases'][vendor]['samples']
            straight={(m['mesh'],m['window_um']):np.asarray(m['n_eff']) for m in mode_samples if m['signed_R_um'] is None}
            rows=[]
            finest=max(straight)
            for mode in mode_samples:
                grid=(mode['mesh'],mode['window_um'])
                if grid not in ((mesh,2.5),finest) or mode['signed_R_um'] is None or abs(mode['signed_R_um'])!=radius:
                    continue
                prediction=np.array(mode['phase_rad_fixed_gauge_wrapped'])
                excess=2*np.pi/wavelengths*(np.array(mode['n_eff'])-straight[grid])*length
                rows.append(dict(mesh=grid[0],window_um=grid[1],signed_radius_um=mode['signed_R_um'],
                                 mode_phase_rad=prediction.tolist(),mode_straight_neff=packed(straight[grid]),
                                 fdtd_minus_mode_phase_rad=packed(np.angle(native*np.exp(-1j*prediction))),
                                 mode_curvature_excess_rad=packed(np.angle(np.exp(1j*excess))),
                                 fdtd_minus_mode_curvature_excess_rad=packed(np.angle(curvature_excess*np.exp(-1j*excess))),
                                 mode_group_delay_fs=mode['group_delay_fs'],
                                 fdtd_minus_mode_group_delay_fs=group-mode['group_delay_fs']))
            if len(rows)!=4: raise ValueError('Expected both curvature signs at native and finest independent mode meshes.')
            qualified=np.array(case['spectrum']['valid_transmission_phase'])[index]
            comparison[key]=dict(wavelength_um=wavelengths.tolist(),fdtd_qualified=packed(qualified),
                                 group_delay_qualified=case['center_1550']['group_delay_fit_all_phase_bins_valid'],
                                 fdtd_phase_rad=packed(np.angle(native)),fdtd_straight_measured_neff=packed(beta*wavelengths/(2*np.pi)),
                                 fdtd_curvature_excess_rad=packed(np.angle(curvature_excess)),
                                 fdtd_group_delay_fs=group,models=rows)
    return dict(source_file=reference_path.name,source_sha256=sha(reference_path),comparisons=comparison,
                scope='Independent local Tidy3D vector eigenmode calculation for each vendor geometry. '
                      'It models a uniform bent mode, with no straight-to-curved junctions or FDTD mesh dispersion. '
                      'Phase uses the same nominal tangencies and fixed transverse-polarization gauge. '
                      'Curvature excess removes pi gauge and the phase of a length pi*R of each pipeline own straight guide. '
                      'Compare matched-grid and finest stored mode results separately; their interface discretizations differ. '
                      'Neither vendor publishes an isolated half-bend two-port trace for this setup.')


def return_arrivals(ref, dev, original_count):
    """Signed modal return after straight-reference subtraction, in physical time windows."""
    time = np.asarray(dev['time_um_c'])
    np.testing.assert_array_equal(time, ref['time_um_c'])
    basis = np.asarray(ref['basis_wavelengths_um'])
    np.testing.assert_array_equal(basis, dev['basis_wavelengths_um'])
    index, = np.flatnonzero(np.isclose(basis, 1.55))
    incident = ref['projections'][:, 0, index, 1]
    backward = dev['projections'][:, 0, index, 0] - ref['projections'][:, 0, index, 0]
    peak = float(np.max(abs(incident)))
    wt = np.exp(2j*np.pi*time/1.55)
    normalization = wt @ incident
    if peak == 0 or abs(normalization) == 0:
        raise ValueError('Zero incident pulse at 1550 nm.')
    # Same integer sample limits as the spectrum extractor for both durations.
    segments = [0, int(.8*original_count), original_count, int(.8*len(time)), len(time)]
    records = []
    for first, last in zip(segments[:-1], segments[1:]):
        sl = slice(first, last)
        if last<=first:
            raise ValueError('Extended observation must contain separate late windows.')
        local = int(np.argmax(abs(backward[sl])))
        contribution = wt[sl] @ backward[sl] / normalization
        records.append(dict(first_time_um_c=float(time[first]), last_time_um_c=float(time[last-1]),
                            time_of_peak_return_um_c=float(time[first+local]),
                            peak_relative_to_incident_time_domain=float(abs(backward[first+local])/peak),
                            s11_physical_contribution_1550=packed(contribution)))
    return dict(wavelength_um=1.55, windows=records, total_s11_physical=packed(wt @ backward / normalization),
                interpretation='Port return after subtraction of the matched straight trace. Each complex contribution uses the entire extended reference incident spectrum. Arrival time alone cannot identify the scatterer.')


def common_windows(directory, extended, vendor, mesh):
    """Re-evaluate the exact original sample windows, independent of extended-window drift."""
    from scripts.curved_ring_coupler import spectrum
    checks={}
    extended_raw={}
    for role in ('leg-reference','bend'):
        old, a, m1, _=stage(directory,vendor,mesh,role)
        new, b, m2, _=stage(extended,vendor,mesh,role)
        oc, nc=dict(old),dict(new)
        t1,t2=oc.pop('duration_um_c'),nc.pop('duration_um_c')
        if oc!=nc or t2!=2*t1:
            raise ValueError('Extended physical setup differs beyond twofold duration.')
        worker='scripts/curved_ring_coupler.py'
        before={name:digest for name,digest in m1['sources'].items() if name!=worker}
        after={name:digest for name,digest in m2['sources'].items() if name!=worker}
        if before!=after:
            raise ValueError('Extended acquisition changed the underlying numerical operators.')
        for name in ('material_sha256','source_material_hash','source_profile_hash','plane_material_hash','versions'):
            if m1[name]!=m2[name]:
                raise ValueError(f'Extended acquisition changed {name}.')
        extended_raw[role]=b
        n=len(a['time_um_c'])
        if len(b['time_um_c'])<=n or not np.array_equal(a['time_um_c'],b['time_um_c'][:n]):
            raise ValueError('Cannot align extended trace on original native samples.')
        prefix=dict(b,time_um_c=b['time_um_c'][:n],projections=b['projections'][:n])
        delta=np.asarray(a['projections'])-prefix['projections']
        checks[role]=dict(original_sample_count=n,extended_sample_count=len(b['time_um_c']),
                          original_end_um_c=float(a['time_um_c'][-1]),extended_end_um_c=float(b['time_um_c'][-1]),
                          native_projection_max_absolute_difference=float(abs(delta).max()),
                          native_projection_byte_identical=bool(np.array_equal(a['projections'],prefix['projections'])),
                          windows={})
        for frac in (.8,1.):
            left,right=spectrum(a,frac),spectrum(prefix,frac)
            checks[role]['windows'][str(frac)]=dict(sample_count=int(n*frac),
                    largest_relative_complex_difference=float(abs(left-right).max()/max(abs(left).max(),1e-30)))
    checks['measured_return_arrivals']=return_arrivals(extended_raw['leg-reference'],extended_raw['bend'],n)
    return checks


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace_directory',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    protocol=json.loads(PROTOCOL.read_text())
    waves=np.linspace(*protocol['band_um'],protocol['samples'])
    nominal={}
    cases={}
    checks={}
    extended=args.trace_directory/'duration-x2'
    for v in VENDORS:
        for r in MESHES:
            key=f'{v}-r{r}'
            original=measure(args.trace_directory,v,r,protocol['gates'])
            if original['credible_power_bins']==len(waves):
                cases[key]=original
                continue
            nominal[key]=original
            checks[key]=common_windows(args.trace_directory,extended,v,r)
            cases[key]=measure(extended,v,r,protocol['gates'])
            for receipt in cases[key]['native_receipts']:
                receipt['trace_file']='duration-x2/'+receipt['trace_file']
                receipt['receipt_file']='duration-x2/'+receipt['receipt_file']
    meshes={v:compare(cases[f'{v}-r20'],cases[f'{v}-r24'],protocol['gates'],waves) for v in VENDORS}
    result=dict(schema=1,protocol=PROTOCOL.name,protocol_sha256=sha(PROTOCOL),wavelength_um=packed(waves),
                complex_encoding='last axis [real,imaginary]',cases=cases,meshes=meshes,
                time_extension_protocol_sha256=sha(PROTOCOL.with_name('isolated-ring-bend-duration-protocol.json')),
                original_cases_followed_by_extension=nominal,common_window_checks=checks,
                independent_mode_comparison=compare_to_bent_mode(cases,waves,
                    ROOT/'docs/verification/isolated-ring-vendor-references.json'))
    with args.output.open('x') as out:
        json.dump(result,out,separators=(',',':'),allow_nan=False);out.write('\n')


if __name__=='__main__':
    main()
