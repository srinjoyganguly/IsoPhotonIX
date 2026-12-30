"""Close two independently measured half-rings at their physical arc tangencies.

All fields use a positive-exponent Fourier transform and positive forward beta.
These are real-frequency phase crossings of a reduced travelling-wave circuit.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from backend.dataset_catalog import historical_report_bytes

MESH_POWER_LIMIT = .02
MESH_PHASE_LIMIT = .10
PHASE_POWER_FLOOR = .01
CENTER_LIMIT_NM = 1.


def tangent_transfer(measured, beta_rad_um, input_lead_um, output_lead_um):
    """Remove phase accumulated between the two physical ports and arc ends."""
    if min(input_lead_um, output_lead_um) < 0:
        raise ValueError('Tangent lead lengths must be nonnegative.')
    beta = np.asarray(beta_rad_um, dtype=float)
    measured = np.asarray(measured, dtype=complex)
    if beta.shape != measured.shape or not np.all(np.isfinite(beta)):
        raise ValueError('Measured propagation is required at every wavelength.')
    return measured * np.exp(-1j * beta * (input_lead_um + output_lead_um))


def phase_crossings(wavelength_um, round_trip, valid):
    """Solve arg(round_trip)=0 on individual qualified intervals, without a fit."""
    wave = np.asarray(wavelength_um, float)
    rt = np.asarray(round_trip, complex)
    mask = np.asarray(valid, bool)
    if wave.ndim != 1 or len(wave) < 2 or wave.shape != rt.shape or wave.shape != mask.shape:
        raise ValueError('One common one-dimensional wavelength grid is required.')
    if not np.all(np.isfinite(wave)) or np.any(np.diff(wave) <= 0):
        raise ValueError('Wavelengths must be finite and strictly increasing.')
    mask = mask & np.isfinite(rt) & (np.abs(rt) > 0)
    roots = []
    for index in range(len(wave)-1):
        if not (mask[index] and mask[index+1]):
            continue
        a = np.angle(rt[index])
        step = np.angle(rt[index+1] * rt[index].conjugate())
        if abs(step) < 1e-12 or abs(step) >= np.pi/2:
            continue
        # Only a crossing of the positive real axis is a resonance candidate.
        # Crossings of the negative real axis are phase branch cuts.
        fraction = -a / step
        if -1e-10 <= fraction <= 1 + 1e-10:
            value = wave[index] + np.clip(fraction, 0., 1.) * (wave[index+1]-wave[index])
            if not roots or abs(value - roots[-1]['wavelength_um']) > 1e-10:
                roots.append(dict(wavelength_um=float(value), bracket_um=wave[index:index+2].tolist(),
                                  dphase_rad_per_um=float(step/(wave[index+1]-wave[index]))))
    return roots


def drop_estimate(half_self, bus_to_ring, ring_to_bus):
    """Unit-power two-junction model; bypass, backscatter and higher modes omitted."""
    denominator = np.abs(1 - np.asarray(half_self, complex)**2)**2
    numerator = np.abs(bus_to_ring)**2 * np.abs(ring_to_bus)**2
    return np.divide(numerator, denominator, out=np.full(denominator.shape, np.nan),
                     where=denominator > 1e-20)


def compare_meshes(coarse, fine, mask):
    coarse, fine = np.asarray(coarse, complex), np.asarray(fine, complex)
    if coarse.shape != fine.shape or np.shape(mask) != coarse.shape:
        raise ValueError('Coarse and fine arrays must share a registered wavelength grid.')
    mask = np.asarray(mask, bool) & np.isfinite(coarse) & np.isfinite(fine)
    p0, p1 = np.abs(coarse)**2, np.abs(fine)**2
    phase_mask = mask & (p0 > PHASE_POWER_FLOOR) & (p1 > PHASE_POWER_FLOOR)
    power_change = np.abs(p1-p0)[mask]
    phase_change = np.abs(np.angle(fine[phase_mask] * coarse[phase_mask].conjugate()))
    return dict(common_power_samples=int(mask.sum()), common_phase_samples=int(phase_mask.sum()),
                max_abs_power_change=float(power_change.max()) if power_change.size else None,
                max_abs_phase_change_rad=float(phase_change.max()) if phase_change.size else None,
                all_power_within_limit=bool(np.all(power_change <= MESH_POWER_LIMIT)) if power_change.size else None,
                all_resolved_phase_within_limit=bool(np.all(phase_change <= MESH_PHASE_LIMIT)) if phase_change.size else None)


def reflection_sensitivity(half, reflected, power_valid):
    """Magnitude bound on the change of round-trip eigenvalue for a symmetric pair."""
    delta = 2*np.abs(half)*np.abs(reflected) + np.abs(reflected)**2
    distance = np.abs(1-half**2)
    ratio = np.divide(delta, distance, out=np.full(distance.shape,np.nan), where=distance>0)
    return delta, distance, np.asarray(power_valid, bool) & np.isfinite(ratio), ratio


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def nearest(roots, target, max_distance):
    if not roots:
        return None
    chosen = min(roots, key=lambda x: abs(x['wavelength_um']-target))
    error = chosen['wavelength_um']-target
    if abs(error) > max_distance:
        return None
    return {'predicted_nm':1000*chosen['wavelength_um'], 'target_nm':1000*target,
            'error_nm':1000*error, 'within_1nm':abs(1000*error) <= CENTER_LIMIT_NM}


def phase_deficit_at_reference(wave, half, mask, reference_um, radius_um):
    """Signed round-trip phase required for the nearest order at the vendor line."""
    index = np.searchsorted(wave,reference_um,side='right')-1
    if index < 0 or index+1 >= len(wave) or not np.all(mask[index:index+2]):
        return None
    a,b = half[index:index+2]**2
    delta = np.angle(b*a.conjugate())
    if abs(delta) >= np.pi/2:
        return None
    fraction = (reference_um-wave[index])/(wave[index+1]-wave[index])
    deficit = -np.angle(np.exp(1j*(np.angle(a)+fraction*delta)))
    return dict(needed_round_trip_rad=float(deficit),
                equivalent_uniform_effective_index_change=float(deficit*reference_um/(4*np.pi**2*radius_um)),
                meaning='Diagnostic only. The signed smallest phase required for phase closure at the published peak. Its equivalent index assumes a uniform perturbation over the circular circumference; neither quantity was used in the prediction.')


def power_at_phase_crossing(wave, half, cross_in, cross_out, mask, crossing):
    """Interpolate magnitudes at zero round-trip phase on its two qualifying samples."""
    if crossing is None:
        return None
    target = crossing['predicted_nm'] / 1000
    exact = np.flatnonzero(np.isclose(wave,target,rtol=0,atol=1e-13))
    if len(exact):
        j = exact.item()
        denominator = (1-abs(half[j])**2)**2
        if mask[j] and denominator > 1e-20:
            return float(abs(cross_in[j]*cross_out[j])**2/denominator)
        return None
    index = np.clip(np.searchsorted(wave, target, side='right')-1, 0, len(wave)-2)
    left, right = wave[index:index+2]
    if not np.all(mask[index:index+2]) or not left-1e-12 <= target <= right+1e-12:
        return None
    weights = np.clip((target-left) / (right-left), 0, 1)
    def magnitude(field):
        return (1-weights)*abs(field[index]) + weights*abs(field[index+1])
    t, kin, kout = (magnitude(a) for a in (half,cross_in,cross_out))
    denominator = (1-t**2)**2
    return float((kin*kout)**2/denominator) if denominator > 1e-20 else None


def half_delay_fs(wave, values, mask, index):
    """Two-sided derivative of phase with respect to angular frequency."""
    if index < 1 or index+1 >= len(wave) or not np.all(mask[index-1:index+2]):
        return None
    step = np.angle(values[index]*values[index-1].conjugate()) + np.angle(values[index+1]*values[index].conjugate())
    dw = 2*np.pi*.299792458*(1/wave[index+1]-1/wave[index-1])
    return float(step/dw)


def _complex(column):
    return np.asarray(column['re']) + 1j*np.asarray(column['im'])


def compare_case(coupler, bend, wave, published, analytic, historical, history_matches_mesh):
    ring_self = coupler['columns']['leg']['channels']['leg_right']
    cross_in = coupler['columns']['bus']['channels']['leg_right']
    cross_out = coupler['columns']['leg']['channels']['bus_right']
    ret = coupler['columns']['leg']['channels']['leg_left']
    bare = np.asarray(bend['spectrum']['t_tangent'], dtype=float)
    if bare.shape != (len(wave), 2):
        raise ValueError('Isolated bend data do not share the required spectral axis.')
    bare = bare[:,0]+1j*bare[:,1]
    bspec = bend['spectrum']
    leg_ref = coupler['columns']['leg']
    beta = np.asarray(leg_ref['reference_beta_rad_um'])
    half = tangent_transfer(_complex(ring_self), beta, .75, .75)
    bare_valid = np.asarray(bspec['valid_transmission_phase'], bool)
    # The bend reference validates the common leg phase transport. Excluding a
    # bin failed by the bend control is conservative even if the coupler passes.
    valid = (np.asarray(ring_self['phase_valid'], bool) & bare_valid
             & np.asarray(leg_ref['reference_beta_valid'], bool)
             & (np.abs(half)**2 > PHASE_POWER_FLOOR))
    power_ok = valid & cross_in['power_valid'] & np.asarray(cross_out['power_valid'], bool)
    bare_roots = phase_crossings(wave, bare**2, bare_valid)
    roots = phase_crossings(wave, half**2, valid)
    model = drop_estimate(half, _complex(cross_in), _complex(cross_out))
    center = np.flatnonzero(np.isclose(wave, 1.55, rtol=0, atol=1e-12)).item()
    power_ok &= np.isfinite(model)
    vend = published['loaded_ring']
    observations = historical['vendor_comparison']['published_drop_resonances']
    ref = min(observations, key=lambda p: abs(p['read_peak_um']-vend['central_peak_um']))
    wave_target = ref['read_peak_um']
    maximum_distance = min(vend['neighbor_FSR_nm_lower_and_upper'])*.0005
    native = None
    if history_matches_mesh:
        peaks = [p['wavelength_um'] for p in historical['qualified_peaks']]
        if peaks:
            native = min(peaks, key=lambda w: abs(w-wave_target))
    pairs = historical['vendor_comparison']['channels']['drop']['paired_spectrum']
    published_samples = {round(w,8):(p,s) for w,p,s in zip(
        pairs['wavelength_um'], pairs['published_power'], pairs['local_power'], strict=True)}
    pc, nc, residual = [], [], []
    for i,w in enumerate(wave):
        pair = published_samples.get(round(float(w),8))
        if pair is not None and power_ok[i]:
            pc.append(pair[0])
            nc.append(pair[1])
            residual.append(model[i])
    delta, distance, reflect_valid, reflect_ratio = reflection_sensitivity(
        half, _complex(ret), valid & np.asarray(ret['power_valid'], bool))
    root = nearest(roots,wave_target,maximum_distance)
    bare_root = nearest(bare_roots,wave_target,maximum_distance)
    aligned_drop = power_at_phase_crossing(wave,half,_complex(cross_in),_complex(cross_out),power_ok,root)
    point = bool(valid[center])
    def val(array, allowed):
        return float(array[center]) if allowed else None
    return dict(
        sampling_um=wave.tolist(), valid_pole_bins=int(valid.sum()), valid_drop_bins=int(power_ok.sum()),
        pole_phase_valid=valid.tolist(), drop_valid=power_ok.tolist(),
        drop_power_model=[float(x) if ok else None for x,ok in zip(model,power_ok,strict=True)],
        bare_phase_centers=bare_roots, coupled_phase_centers=roots,
        vendor_comparison=dict(central_paired_prediction=root, bare_central_prediction=bare_root,
            central_shift_coupled_minus_bare_nm=root['predicted_nm']-bare_root['predicted_nm'] if root and bare_root else None,
            predicted_drop_power_at_central_phase_crossing=aligned_drop,
            vendor_sampled_central_peak_power=ref['read_peak_power'],
            phase_deficit_at_vendor_peak=phase_deficit_at_reference(wave,half,valid,wave_target,bend['geometry']['radius_um']),
            nominal_nm=1000*vend['central_peak_um'], read_peak_nm=wave_target*1000,
            nominal_minus_read_nm=1000*(vend['central_peak_um']-wave_target),
            measured_centers=[nearest(roots,p['read_peak_um'],maximum_distance) for p in observations],
            full_ring_drop_power_1550=vend['power_at_1550nm']['drop'], exact_common_power_samples=len(pc),
            drop_mean_absolute_error=float(np.mean(np.abs(np.subtract(residual,pc)))) if pc else None),
        previous_native_comparison=dict(mesh_matched=history_matches_mesh, central_paired_prediction=
            nearest(roots,native,maximum_distance) if native is not None else None,
            previous_native_center_nm=1000*native if native is not None else None,
            full_ring_drop_power_1550=published_samples[1.55][1] if history_matches_mesh and 1.55 in published_samples else None,
            drop_mean_absolute_error=float(np.mean(np.abs(np.subtract(residual,nc)))) if nc and history_matches_mesh else None,
            interface=historical['physical_model']['ring_interface'] if history_matches_mesh else None),
        backscatter_sensitivity=dict(
            eligible_bins=int(reflect_valid.sum()), bins_bound_larger_than_detuning=int(np.count_nonzero(
                reflect_valid & (reflect_ratio >= 1.))),
            largest_eigenvalue_bound_to_detuning=float(reflect_ratio[reflect_valid].max()) if reflect_valid.any() else None,
            central_eigenvalue_bound=float(delta[center]) if reflect_valid[center] else None,
            central_detuning_denominator=float(distance[center]) if valid[center] else None,
            central_ratio=float(reflect_ratio[center]) if reflect_valid[center] else None,
            condition='Symmetric reciprocal two-mode ring-leg block. The perturbation of t² to (t±r)² has magnitude at most 2|t||r|+|r|². Compared to |1−t²|, this diagnoses sensitivity, not a guaranteed bound on drop power.'),
        center_1550=dict(pole_phase_valid=point, drop_valid=bool(power_ok[center]),
            predicted_drop_power=val(model,power_ok[center]), half_round_trip_power=val(np.abs(half)**2,point),
            bus_to_ring_power=val(np.abs(_complex(cross_in))**2,cross_in['power_valid'][center]),
            ring_to_bus_power=val(np.abs(_complex(cross_out))**2,cross_out['power_valid'][center]),
            ring_return_power=val(np.abs(_complex(ret))**2,ret['power_valid'][center]),
            circulating_phase_due_to_bus_rad=val(np.angle(half*np.conj(bare)),point),
            bare_half_group_delay_fs=half_delay_fs(wave,bare,bare_valid,center),
            coupled_half_group_delay_fs=half_delay_fs(wave,half,valid,center),
            tidy3d_local_bent_mode_half_delay_fs=[x['group_delay_fs'] for x in analytic['samples']
                if x['mesh']==coupler['resolution'] and abs(x['signed_R_um'] or 0)>0],
            leg_beta_rad_per_um=float(beta[center]),
            bend_reference_beta_minus_coupler_reference_rad_per_um=float(bspec['beta_straight_rad_per_um'][center]-beta[center])),
        bus_to_ring_power=[float(p) if ok else None for p,ok in zip(cross_in['power'],cross_in['power_valid'],strict=True)],
        deembedded_self=[[float(h.real),float(h.imag)] for h in half])


def load_and_compare(directory):
    names=['isolated-ring-bend.json','curved-ring-coupler-spectrum.json','isolated-ring-vendor-references.json']
    names.append('curved-ring-coupler-duration.json')
    bend,coupler,refs,extension=[json.loads((directory/n).read_bytes()) for n in names]
    extended = {(row['vendor'], row['resolution'], row['launch']): row for row in extension['runs']}
    if len(extended) != len(extension['runs']):
        raise ValueError('Repeated extended launch column.')
    nominal_summary = {}
    wave=np.asarray(bend['wavelength_um'])
    identity={n:file_sha(directory/n) for n in names}
    rows={}
    for run in coupler['runs']:
        vendor,mesh=run['vendor'],run['resolution']
        key=f'{vendor}-r{mesh}'
        if key in rows or vendor not in ('lumerical','tidy3d') or mesh not in (20,24):
            raise ValueError('Unexpected or repeated geometry / mesh in the coupler receipt.')
        np.testing.assert_allclose(run['wavelength_um'],wave,atol=1e-12,rtol=0)
        name=(f'v014-ring3d-lumerical-r{mesh}-t3200-reciprocal-wall.json' if vendor=='lumerical'
              else 'v014-ring3d-tidy3d-r20-t4800-wall-tensor.json')
        path=directory/name
        control=historical_report_bytes(path)
        identity[name]=hashlib.sha256(control).hexdigest()
        inputs = (wave, refs['references'][vendor], refs['independent_bent_mode_prediction']['cases'][vendor],
                  json.loads(control), vendor=='lumerical' or mesh==20)
        selected_bend = bend['cases'][key]
        nominal_bend = bend['original_cases_followed_by_extension'].get(key, selected_bend)
        nominal_result = compare_case(run, nominal_bend, *inputs)
        nominal_summary[key] = {k: nominal_result[k] for k in
                                ('valid_pole_bins', 'valid_drop_bins', 'center_1550', 'coupled_phase_centers')}
        columns = dict(run['columns'])
        durations = {'isolated_bend_um_c': selected_bend['duration_um_c']}
        for launch in ('bus', 'leg'):
            supplement = extended.get((vendor, mesh, launch))
            if supplement is not None:
                columns[launch] = supplement['full_duration_column']
                durations[launch + '_source_um_c'] = supplement['duration_um_c']
            else:
                durations[launch + '_source_um_c'] = nominal_bend['duration_um_c']
        rows[key] = compare_case(dict(run, columns=columns), selected_bend, *inputs)
        rows[key]['selected_durations'] = durations
    if len(rows) != 4:
        raise ValueError('Two meshes of each physical design are required.')
    declared = {(run['vendor'],run['resolution'],launch)
                for run in coupler['runs'] for launch in ('bus','leg')}
    if not set(extended).issubset(declared):
        raise ValueError('Unexpected geometry, mesh or launch in the extension receipt.')
    comparisons={}
    for vendor in ('lumerical','tidy3d'):
        low,high=[rows[f'{vendor}-r{r}'] for r in (20,24)]
        def as_complex(x):
            a=np.asarray(x['deembedded_self']);return a[:,0]+1j*a[:,1]
        valid=np.asarray(low['pole_phase_valid']) & np.asarray(high['pole_phase_valid'])
        comparisons[vendor]=compare_meshes(as_complex(low),as_complex(high),valid)
    return dict(input_sha256=identity, cases=rows, nominal_window_control=nominal_summary, mesh_comparison_ring_self=comparisons,
        criteria=dict(central_line_absolute_error_nm=CENTER_LIMIT_NM, mesh_absolute_power=MESH_POWER_LIMIT,
                      mesh_wrapped_phase_rad=MESH_PHASE_LIMIT, mesh_phase_minimum_power=PHASE_POWER_FLOOR),
        interpretation=dict(central_peak_height='For the two-half model, interpolate the three component magnitudes across the phase crossing and evaluate at zero round-trip phase. The vendor number is the sampled peak height, with finite spectral resolution.',
            phase='Positive-exponent Fourier transform. Remove both 0.75 µm tangent leads using the measured straight-leg beta from the same circulating launch and time window. No fitted phase. The open port planes are matched between our meshes; the filed full-device bus ports are a separate fixture.',
            uncertainty='Two grids and paired observation times test sensitivity. They do not provide a continuum error interval. Power comparisons use like channels from the corresponding full-ring examples. Weak return phase is masked by the native analyses.'),
        scope='Real-frequency pole-phase diagnostic. Two identical half-sections, fundamental travelling mode, physical arc-end planes, no fitted offset. Junction transition, omitted backward/radiative coupling, material and voxelization differences limit the prediction. Paired nearest interior peaks do not identify absolute angular order. Tidy3D published power is digitized; its existing 20-cell native full ring used a different wall operator and no 24-cell reciprocal full-ring run exists.')


def plot_comparison(result, directory, output):
    """Plot qualified spectra with gaps and a separately sourced full-ring baseline."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.5), sharex=True, sharey='row', layout='constrained')
    for col,(vendor,title) in enumerate((('lumerical','Ansys Lumerical geometry · 3.1 µm radius'),
                                         ('tidy3d','Tidy3D geometry · 5.0 µm radius'))):
        axes[0,col].set_title(title,loc='left',fontsize=12,weight='bold',pad=9)
        for mesh,color,style in ((20,'#225ea8','--'),(24,'#d44e15','-')):
            item = result['cases'][f'{vendor}-r{mesh}']
            x = 1000*np.array(item['sampling_um'])
            for axis,quantity in ((axes[0,col],'bus_to_ring_power'),(axes[1,col],'drop_power_model')):
                axis.plot(x,100*np.asarray(item[quantity],float),style,color=color,
                          linewidth=1.65,label=f'{mesh} cells/µm')
        source = ('v014-ring3d-lumerical-r20-t3200-reciprocal-wall.json' if vendor=='lumerical'
                  else 'v014-ring3d-tidy3d-r20-t4800-wall-tensor.json')
        reference = json.loads(historical_report_bytes(directory/source))['vendor_comparison']['channels']['drop']['paired_spectrum']
        wx = 1000*np.asarray(reference['wavelength_um'])
        inside = (wx >= x[0]-1e-7) & (wx <= x[-1]+1e-7)
        axes[1,col].plot(wx[inside],100*np.asarray(reference['published_power'])[inside],color='#202830',
                         linewidth=1.15,label='Published full ring' if vendor=='lumerical' else 'Published full ring (digitized)')
        for axis in axes[:,col]:
            axis.grid(True,color='#dce2e7',linewidth=.6)
            axis.set_axisbelow(True)
            axis.set_xlim(x[0],x[-1])
            axis.spines[['top','right']].set_visible(False)
            axis.axvline(1550,color='#98a1aa',linewidth=.8,zorder=0)
        axes[1,col].set_xlabel('Vacuum wavelength (nm)')
    for row in axes:
        peaks = [np.nanmax(curve.get_ydata()) for panel in row for curve in panel.get_lines()
                 if len(curve.get_xdata()) > 2 and np.any(np.isfinite(curve.get_ydata()))]
        row[0].set_ylim(0, 1.06*max(peaks))
    handles,_ = axes[1,0].get_legend_handles_labels()
    fig.legend(handles,['20 cells/µm','24 cells/µm','Published full ring (Tidy3D digitized)'],
               loc='outside lower center',ncols=3,frameon=False,fontsize=9)
    axes[0,0].set_ylabel('Open bus → ring power (%)')
    axes[1,0].set_ylabel('Closed-ring drop power (%)')
    fig.suptitle('Measured junction transfer and the two-half-ring prediction',fontsize=15,weight='bold')
    fig.savefig(output,dpi=160,metadata={'Software':'IsoPhotonIX'})
    plt.close(fig)


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,default=Path('docs/verification'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--plot',type=Path,help='Plot the measured junction and reduced full-ring spectra.')
    args=parser.parse_args()
    result=load_and_compare(args.directory)
    with args.output.open('x') as out:
        json.dump(result,out,separators=(',',':'),allow_nan=False)
        out.write('\n')
    if args.plot:
        plot_comparison(result,args.directory,args.plot)
