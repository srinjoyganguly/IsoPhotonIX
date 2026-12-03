"""Compare independent time-domain receiver data with Fourier-modal native grating orders."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.periodic import example_blazed, solve_periodic
from periodic_receipt import check_periodic_receiver, require_finite, TE_RECEIVER, VECTOR_RECEIVER


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def coefficients(data, key):
    return np.asarray(data[key+'_real']) + 1j*np.asarray(data[key+'_imag'])


def max_abs(values):
    return float(np.max(np.abs(values)))


def measure_basis(config):
    result = solve_periodic(config)
    if not all(row['valid'] for row in result['samples']):
        raise ValueError([row.get('reason') for row in result['samples']])
    return np.array(result['orders']), result['samples']


def compare(actual, reference, phase_floor):
    """Compare at signed orders and common native wavelengths; never interpolate a phase."""
    orders, rows = actual
    ids = np.array([np.flatnonzero(orders==order).item() for order in reference['orders']])
    values = {}
    for key in ('r','t'):
        c = np.array([coefficients(row,key)[ids] for row in rows])
        p = np.array([np.asarray(row['order_'+key.upper()])[ids] for row in rows])
        other = coefficients(reference,key)
        measured = np.asarray(reference['order_'+key.upper()])
        for label, value in [('computed fields',c),('native fields',other),('computed power',p),('native power',measured)]:
            require_finite(value, (len(rows), len(ids)), key+' '+label)
        mask=(p > phase_floor) & (measured > phase_floor)
        phase=np.angle(c*other.conj())
        values[key]=dict(order_power_error=(p-measured).tolist(),
                         maximum_order_power_error=max_abs(p-measured),
                         eligible_phases=mask.tolist(),
                         phase_difference_rad=[[float(v) if eligible else None for v,eligible in zip(bin_values, bin_mask)]
                                               for bin_values,bin_mask in zip(phase,mask)],
                         maximum_eligible_phase_error_rad=max_abs(phase[mask]) if mask.any() else None)
    return values


def reference_record(path):
    data=read(path)
    return dict(file=path.name,sha256=digest(path),source_sha256=data['implementation_sha256'],
                protocol_sha256=data['protocol_sha256'],dimensions=data['grid_xy'],cells_per_period=data['cells_per_period'],
                windows_um_c=data['settling_windows_um_c'],applied_period_um=data['actual_period_um'],
                planes_um=data['physical_planes_um'],stages=data['stages'],meep_version=data['meep_version'],
                actual_device=data['device'],total_wall_seconds=data['total_wall_s'],
                max_dft_drift=max(max(v['dft_drift']) for v in data['stages'].values()),
                flux_closure=max_abs(1-np.asarray(data['flux_R'])-data['flux_T']),
                maximum_spurious_reference_backward_amplitude=max_abs(data['reference_backward_to_forward']))


def as_reference(solved,orders):
    positions, rows=solved
    ids=[np.flatnonzero(positions==order).item() for order in orders]
    result={'orders':orders}
    for key in ('r_real','r_imag','t_real','t_imag','order_R','order_T'):
        result[key]=[np.asarray(row[key])[ids] for row in rows]
    return result


def te_qualification(directory):
    protocol_path=ROOT/'docs/verification/periodic-te-protocol.json'
    protocol=read(protocol_path)
    gates=protocol['gates']
    studies={}
    for case in protocol['cases']:
        config={k:case[k] for k in ('top_index','bottom_index','period_um')}
        layers=[dict(thickness_um=case['etch_um'],ridge_index=case['ridge_index'],
                     groove_index=case['groove_index'],fill=case['fill'])]
        if case['residual_um']:
            layers.append(dict(thickness_um=case['residual_um'],ridge_index=case['ridge_index'],
                               groove_index=case['ridge_index'],fill=1.))
        config.update(device='cpu',layers=layers,wavelength_um=protocol['wavelength_um'])
        series={}
        for count in protocol['fourier_half_orders']:
            series[count]=measure_basis({**config,'half_orders':count})
        native=[]
        for mesh in (16,32,64):
            path=directory/'eh'/f"{case['id']}-nx{mesh}.json"
            data=read(path)
            check_periodic_receiver(data,digest(protocol_path),case=case['id'],wavelength_um=config['wavelength_um'],
                period_um=case['period_um'],thickness_um=case['etch_um']+case['residual_um'],top_index=case['top_index'],
                polarization='TE',mesh=mesh,windows=([160,40],[320,80]),implementation=TE_RECEIVER)
            comparison=compare(series[31],data,gates['phase_min_power'])
            details=reference_record(path)
            details.update(signed_orders=data['orders'],comparisons=comparison)
            for key in ('R','T'):
                predicted=[row[key] for row in series[31][1]]
                details['maximum_integrated_'+key+'_error']=max_abs(np.array(predicted)-data['flux_'+key])
            eligible=[q for band in comparison.values() for band_values in band['phase_difference_rad']
                      for q in band_values if q is not None]
            details['checks']=dict(separate_integrated_flux=all(details['maximum_integrated_'+k+'_error']<=gates['meep_finest_total_R_and_T_absolute'] for k in ('R','T')),
                signed_orders=all(v['maximum_order_power_error']<=gates['meep_finest_order_power_absolute'] for v in comparison.values()),
                qualified_phases=bool(eligible) and max_abs(eligible)<=gates['meep_finest_phase_rad'],
                flux_closure=details['flux_closure']<=gates['meep_independent_flux_closure_absolute'],
                temporal_drift=details['max_dft_drift']<=gates['meep_max_final_dft_relative_change'])
            native.append(details)
        orders=native[-1]['signed_orders']
        successive=[]
        for smaller,larger in zip((3,7,15),(7,15,31)):
            comparison=compare(series[larger],as_reference(series[smaller],orders),gates['phase_min_power'])
            successive.append(dict(half_orders=[smaller,larger],maximum_power=max(v['maximum_order_power_error'] for v in comparison.values()),
                maximum_eligible_phase_rad=max(v['maximum_eligible_phase_error_rad'] or 0. for v in comparison.values())))
        finest=successive[-1]
        balance=max(row['lossless_balance_error'] for rows in series.values() for row in rows[1])
        checks={**native[-1]['checks'],'basis_power':finest['maximum_power']<=gates['fourier_15_to_31_power_absolute'],
                'basis_phase':finest['maximum_eligible_phase_rad']<=gates['fourier_15_to_31_phase_rad'],
                'fourier_normal_power_balance':balance<=gates['continuum_energy_balance_absolute']}
        studies[case['id']]=dict(physical_scope=case['scope'],vendor_geometry_source=case.get('source'),
            basis_refinements=successive,maximum_normal_power_residual=balance,native_meshes=native,finest_checks=checks,passed=all(checks.values()))
        if case['id']=='multiorder' and (directory/'multiorder-fine/multiorder-nx256.json').is_file():
            refined_basis={}
            for h in (31,47,63):
                refined_basis[h]=series[31] if h==31 else measure_basis({**config,'half_orders':h})
            refined=[]
            for mesh in (128,256):
                path=directory/'multiorder-fine'/f'multiorder-nx{mesh}.json'
                d=read(path)
                check_periodic_receiver(d,digest(protocol_path),case=case['id'],wavelength_um=config['wavelength_um'],
                    period_um=case['period_um'],thickness_um=case['etch_um']+case['residual_um'],top_index=case['top_index'],
                    polarization='TE',mesh=mesh,windows=([160,40],),implementation=VECTOR_RECEIVER)
                compared=compare(refined_basis[63],d,gates['phase_min_power'])
                receipt=reference_record(path)
                receipt.update(comparisons=compared,orders=d['orders'],
                    maximum_modal_power_error=max(v['maximum_order_power_error'] for v in compared.values()),
                    maximum_eligible_phase_error_rad=max(v['maximum_eligible_phase_error_rad'] or 0. for v in compared.values()),
                    maximum_integrated_power_error=max(max_abs(np.array([row[k] for row in refined_basis[63][1]])-d['flux_'+k]) for k in ('T','R')))
                refined.append(receipt)
            pairs=[]
            for a,b in ((31,47),(47,63)):
                diff=compare(refined_basis[b],as_reference(refined_basis[a],orders),gates['phase_min_power'])
                pairs.append(dict(half_orders=[a,b],power=max(v['maximum_order_power_error'] for v in diff.values()),
                                  phase_rad=max(v['maximum_eligible_phase_error_rad'] or 0. for v in diff.values())))
            r=refined[-1]
            check=dict(time_window=r['max_dft_drift']<=gates['meep_max_final_dft_relative_change'],
                       native_flux_closure=r['flux_closure']<=gates['meep_independent_flux_closure_absolute'],
                       native_order_power=r['maximum_modal_power_error']<=gates['meep_finest_order_power_absolute'],
                       native_phase=r['maximum_eligible_phase_error_rad']<=gates['meep_finest_phase_rad'],
                       integrated_native_power=r['maximum_integrated_power_error']<=gates['meep_finest_total_R_and_T_absolute'],
                       basis_power=pairs[-1]['power']<=gates['fourier_15_to_31_power_absolute'],
                       basis_phase=pairs[-1]['phase_rad']<=gates['fourier_15_to_31_phase_rad'])
            studies[case['id']]['registered_refinement']=dict(native=refined,bases=pairs,checks=check,passed=all(check.values()))
    return dict(schema='isophotonix-periodic-te-qualification-results',protocol_sha256=digest(protocol_path),
                solver_source_sha256=digest(ROOT/'backend/periodic.py'),gates=gates,studies=studies)


def uniform_tm():
    """Closed-form oblique asymmetric film in magnetic-field amplitudes."""
    c=example_blazed().model_dump()
    n0,n1,ns=1.18,2.05,1.51
    theta,w,d=29.,.83,.31
    c.update(period_um=.63,top_index=n0,bottom_index=ns,incidence_deg=theta,half_orders=5,wavelength_um=[w],
             layers=[dict(thickness_um=d,ridge_index=n1,groove_index=n1,fill=1.)])
    _,rows=measure_basis(c)
    kx=n0*np.sin(np.deg2rad(theta))
    q=np.sqrt(np.array([n0,n1,ns])**2-kx**2)
    a,b,e=q/np.array([n0,n1,ns])**2
    r01=(a-b)/(a+b)
    r12=(b-e)/(b+e)
    step=np.exp(2j*np.pi*q[1]*d/w)
    denominator=1+r01*r12*step**2
    r=(r01+r12*step**2)/denominator
    t=4*a*b/(a+b)/(b+e)*step/denominator
    return max(abs(r-coefficients(rows[0],'r')[5]),abs(t-coefficients(rows[0],'t')[5]))


def tm_qualification(directory):
    protocol_path=ROOT/'docs/verification/periodic-tm-blazed-protocol.json'
    protocol=read(protocol_path)
    config=example_blazed().model_dump()
    gates=protocol['gates']
    solved={}
    bases=[]
    for size in protocol['basis_half_orders']:
        response=measure_basis({**config,'half_orders':size})
        solved[size]=response
        row=response[1][0]
        order_t=np.array(row['order_T'][size-4:size+5])
        comparisons=[]
        for source in protocol['sources']:
            measured=source['T_p_measured']
            delta=order_t-measured
            comparisons.append(dict(reference_sha256=source.get('sha256') or source['html_sha256'],
                measured_power=measured,order_difference=delta.tolist(),max_abs=max_abs(delta),rms=float(np.sqrt(np.mean(delta**2)))))
        bases.append(dict(half_orders=size,signed_orders=list(range(-4,5)),order_T=order_t.tolist(),
            R=row['R'],T=row['T'],lossless_balance_error=row['lossless_balance_error'],vendor_comparisons=comparisons))
    native=[]
    for name in ('blazed-native','blazed-long','blazed-extended'):
        for path in sorted((directory/name).glob('tidy-blazed-tm-nx*.json')):
            data=read(path)
            mesh=int(path.stem.rsplit('nx',1)[1])
            if mesh not in (128,256,384):
                raise ValueError('Unregistered mesh in the three-mesh TM comparison.')
            window={'blazed-native':[160,40],'blazed-long':[320,80],'blazed-extended':[640,160]}[name]
            check_periodic_receiver(data,digest(protocol_path),case='tidy-blazed-tm',wavelength_um=config['wavelength_um'],
                period_um=config['period_um'],thickness_um=sum(l['thickness_um'] for l in config['layers']),
                top_index=config['top_index'],polarization='TM',mesh=mesh,windows=(window,),implementation=VECTOR_RECEIVER)
            details=reference_record(path)
            details['independent_comparison']=compare(solved[63],data,.01)
            details['order_T']=data['order_T'][0]
            details['scope']=name
            native.append(details)
    finest_measured=max(r['cells_per_period'] for r in native)
    best=max((r for r in native if r['cells_per_period']==finest_measured),key=lambda r:r['windows_um_c'])
    primary=bases[-1]['vendor_comparisons'][0]
    basis_shift=max_abs(np.array(bases[-1]['order_T'])-bases[-2]['order_T'])
    uniform=float(uniform_tm())
    checks=dict(all_nine_orders=primary['max_abs']<=gates['all_nine_propagating_order_power_errors_vs_primary_le'],
                rms=primary['rms']<=gates['order_power_rms_error_vs_primary_le'],
                basis_convergence=basis_shift<=gates['31_to_63_order_power_change_le'],
                power_balance=max(r['lossless_balance_error'] for r in bases)<=gates['lossless_normal_power_balance_le'],
                unpatterned_oblique=uniform<=gates['unpatterned_oblique_TM_complex_analytic_le'],
                independent_time_domain=max(v['maximum_order_power_error'] for v in best['independent_comparison'].values())<=gates['independent_Meep_order_power_error_le'],
                finest_preregistered_mesh=best['cells_per_period']==384,temporal_drift=best['max_dft_drift']<=1e-4,
                independent_flux_closure=best['flux_closure']<=.005)
    return dict(schema='isophotonix-full-blazed-grating-tm-results',protocol_sha256=digest(protocol_path),
        solver_source_sha256=digest(ROOT/'backend/periodic.py'),scope=protocol['example'],reference_phase_scope=protocol['basis_note'],
        uniform_film_maximum_amplitude_error=uniform,maximum_31_to_63_order_change=basis_shift,bases=bases,native_meshes=native,
        finest_native_conditions=[best['cells_per_period'],best['windows_um_c']],checks=checks,passed=all(checks.values()))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data',type=Path,required=True)
    cli.add_argument('--polarization',choices=('te','tm'),required=True)
    cli.add_argument('--output',type=Path,required=True)
    args=cli.parse_args()
    result=(te_qualification if args.polarization=='te' else tm_qualification)(args.data)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    if args.polarization=='te':
        print({name:study['finest_checks'] for name,study in result['studies'].items()})
    else:
        print(result['checks'])
