"""Test the fixed physical current, its predicted native linearity factor and the independent Meep receiver."""
import argparse
from pathlib import Path
import numpy as np
from analyze_fdtdx_lorentz import find,late,fdtdx_checks,C
from analyze_periodic_fdfd import compact_save
from qualify_fdtdx_lorentz import ROOT,PROTOCOL,sha,load


def native_stock_factor(coeff,epsilon,omega_dt):
    # The stock source reconstructs the continuous pole parameters from its rounded
    # native recurrence before evaluating its real inverse epsilon at the driving frequency.
    chi=0j
    for c1,c2,c3 in np.asarray(coeff,dtype=float):
        if c3==0:continue
        gamma_dt=2*(1+c2)/(1-c2)
        denominator=1+gamma_dt/2
        omega_squared=2-c1*denominator
        chi+=c3*denominator/(omega_squared-omega_dt**2-1j*gamma_dt*omega_dt)
    return (epsilon+chi.real)/epsilon


def run(state,stock,out):
    spec=PROTOCOL.with_name('fdtdx-fixed-current-protocol.json')
    assert sha(spec)=='cc2926b3a7de44e4b87f95205a273bfc8c1058e7a3f5d7005aa4650252f7a298'
    cases={};gates={};comparisons={};ratios={}
    for n in (16,24):
        phasors={};admitted=[]
        for role in ('full','weak'):
            f,m=find(state,'fdtdx','cpu',n,90,role);o,om=find(stock,'fdtdx','cpu',n,90,role)
            nf,nm=find(stock,'meep','cpu',n,90,role)
            with np.load(f/'arrays.npz') as a,np.load(o/'arrays.npz') as b,np.load(nf/'arrays.npz') as native:
                physics=fdtdx_checks(a,m,n)
                direct=late(a['probe_times_fs'],a['probe_electric'][:,1],1.55,90);reference=late(native['probe_times_fs'],native['probe_electric'][:,1],1.55,90)
                phasors[role]=(complex(*direct['phasor_re_im'][-1]),complex(*reference['phasor_re_im'][-1]))
                admitted.extend([direct['qualified'],reference['qualified']])
                current=m['source']['current_check'];dt=m['dispersive_update']['time_step_seconds']*1e15
                label=current['source_label'];eps=float(a['design_epsilon'].transpose(2,1,0)[tuple(m['geometry_translation']['source_grid_index'])])
                factor=native_stock_factor(b['ade_c1_c2_c3_by_label'][label],eps,2*np.pi*C/1.55*dt)
                raw={}
                for key in ('probe_electric','raw_fields','fields'):
                    reference_arr=factor*b[key].astype(float);actual=a[key].astype(float)
                    raw[key]=float(np.linalg.norm(actual-reference_arr)/np.linalg.norm(reference_arr))
                fixed=float(current['actual_zero_field_delta_Ey'])
                expected=float(current['expected_zero_field_delta_Ey'])
                checks={**physics['checks'],'fixed_injection':abs(fixed/expected-1)<=2e-6,
                    'same_staggered_geometry':all(np.array_equal(a[key],b[key]) for key in ('raw_epsilon','ade_c1_c2_c3_by_label','design_object_labels','x_um','y_um','z_um','probe_times_fs')),
                    'entire_time_and_field_source_linearity':max(raw.values())<=5e-4,'late_windows':direct['qualified'] and reference['qualified']}
                case=f'r{n}-{role}'
                cases[case]={'job':f.name,'native_source_job':o.name,'meep_job':nf.name,'actual_device':m['actual_device'],'native_versions':m['versions'],
                    'arrays_sha256':sha(f/'arrays.npz'),'implementation_sha256':sha(f/'implementation.zip'),'config_sha256':sha(f/'config.json'),
                    'checks':checks,'physics':physics,'time_steps':m['time_steps'],'grid_xyz':m['grid_shape'],'timings':m['timings'],'performance':m['performance'],
                    'current':current,'expected_fixed_to_stock_scale':factor,'full_native_linearity_relative_L2':raw,'late_fdtdx':direct,'late_meep':reference}
                gates[case]=all(checks.values())
        ratio,native_ratio=(phasors['full'][i]/phasors['weak'][i] for i in (0,1))
        ratios[n]=ratio
        magnitude=abs(abs(ratio)-abs(native_ratio));phase=float(np.angle(ratio/native_ratio))
        comparisons[str(n)]={'fdtdx_complex_ratio':[ratio.real,ratio.imag],'fdtdx_magnitude':abs(ratio),'fdtdx_phase_rad':float(np.angle(ratio)),
            'meep_complex_ratio':[native_ratio.real,native_ratio.imag],'meep_magnitude':abs(native_ratio),'meep_phase_rad':float(np.angle(native_ratio)),
            'absolute_magnitude_difference':magnitude,'signed_phase_difference_rad':phase,'all_time_windows_qualified':all(admitted)}
        gates[f'r{n}_Meep_magnitude']=all(admitted) and magnitude<=.15
        gates[f'r{n}_Meep_phase']=all(admitted) and abs(phase)<=.18
    q=ratios[16]/ratios[24]
    comparisons['mesh']={'fractional_magnitude_difference':abs(abs(q)-1),'signed_phase_difference_rad':float(np.angle(q))}
    gates['mesh']=bool(abs(abs(q)-1)<=.15 and abs(np.angle(q))<=.18)
    doc={'schema':'isophotonix-fdtdx-fixed-current-qualification','version':1,'protocol_sha256':sha(spec),'primary_protocol_sha256':sha(PROTOCOL),
        'passed_all':all(gates.values()),'checks':gates,'source_physics':'Matched impressed soft electric current, no impedance-related retuning against the receiver or any phase offset.',
        'cases':cases,'comparisons':comparisons}
    compact_save(out,doc);print(gates,comparisons,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--state',required=True,type=Path);p.add_argument('--stock',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();run(a.state,a.stock,a.output)
