"""Compare a converging sliced Fourier grating with two exact native prisms and filed Ansys powers."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.periodic import solve_periodic
from backend.slanted_grating import SlantedGrating
from periodic_receipt import check_slant_receiver, source_digest


def compact(row,h):
    keep=np.arange(h-1,h+2)
    return {k:np.asarray(row[k])[keep].tolist() for k in
            ('r_real','r_imag','t_real','t_imag','order_R','order_T')}


def diff(first,second,floor):
    maximum_power=0.
    maximum_phase=0.
    qualified=0
    detail={}
    for port in ('r','t'):
        p1,p2=(np.array(x['order_'+port.upper()]) for x in (first,second))
        amp=lambda r:np.asarray(r[port+'_real'])+1j*np.asarray(r[port+'_imag'])
        phase=np.angle(amp(first)*amp(second).conj())
        mask=(p1>floor)&(p2>floor)
        maximum_power=max(maximum_power,float(np.max(abs(p1-p2))))
        if mask.any():
            maximum_phase=max(maximum_phase,float(np.max(abs(phase[mask]))))
        qualified+=int(mask.sum())
        detail[port]={'signed_power_differences':(p1-p2).tolist(),'eligible_phase_rad':[float(v) if ok else None for v,ok in zip(phase,mask)]}
    return dict(maximum_power=maximum_power,maximum_eligible_phase_rad=maximum_phase,eligible_phases=qualified,by_port=detail)


def measure(spec,data,protocol_hash):
    gates=spec['gates']
    result={}
    half_orders=spec['spectral']['half_orders']
    depths=spec['spectral']['slices']
    for case in spec['cases']:
        inputs={k:case[k] for k in ('fill','height_um','slant_deg')}
        grid={}
        for layers in depths:
            for h in half_orders:
                config=SlantedGrating(**inputs,slices=layers,half_orders=h,period_um=spec['period_um'],
                    wavelength_um=[spec['wavelength_um']],top_index=spec['index_top'],ridge_index=spec['index_ridge'],
                    bottom_index=spec['index_bottom'])
                spectral=config.spectral()
                native=solve_periodic(spectral.model_dump())
                row=native['samples'][0]
                if not row['valid']:
                    raise ValueError(row['reason'])
                grid[layers,h]=dict(**compact(row,h),basis=h,slices=layers,total_reflection=row['R'],total_transmission=row['T'],
                    balance=row['lossless_balance_error'],continuity=row['continuity_residual'],solve_wall_s=native['elapsed_s'])
        last=grid[depths[-1],half_orders[-1]]
        dbasis=diff(last,grid[depths[-1],half_orders[-2]],gates['phase_power_floor'])
        dslice=diff(last,grid[depths[-2],half_orders[-1]],gates['phase_power_floor'])
        native=[]
        for path in data.glob(case['id']+'-*.json'):
            r=json.loads(path.read_bytes())
            check_slant_receiver(r,spec,case,protocol_hash)
            numerical=diff(last,r,gates['phase_power_floor'])
            native.append({k:r[k] for k in ('cells_per_period','windows_um_c','stages','max_final_dft_drift','flux_R','flux_T','order_T','order_R',
                'elapsed_wall_s','source_and_planes_um','procedure_sha256','device','native_version','lossless_flux_error')}|
                dict(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),comparison=numerical))
        native.sort(key=lambda r:(r['cells_per_period'],r['windows_um_c']))
        fine=native[-1]
        tolerance=gates['absolute_order_power_error_'+case['id']]
        difference=last['order_T'][0]-case['vendor_minus_one']
        checks=dict(registered_vendor_order=abs(difference)<=tolerance,basis=dbasis['maximum_power']<=gates['last_basis_pair_all_propagating_power'],
            slices=dslice['maximum_power']<=gates['last_slice_pair_all_propagating_power'],
            energy=max(x['balance'] for x in grid.values())<=gates['energy_balance'],
            actual_finest_mesh=fine['cells_per_period']==max(spec['native']['cells_per_period']),
            native_signed_powers=fine['comparison']['maximum_power']<=gates['finest_native_all_order_power'],
            native_eligible_phase=fine['comparison']['eligible_phases']>0 and fine['comparison']['maximum_eligible_phase_rad']<=gates['finest_native_eligible_phase_rad'],
            native_flux=fine['lossless_flux_error']<=gates['native_flux_closure'],native_time=fine['max_final_dft_drift']<=gates['native_time_window'])
        result[case['id']]=dict(geometry=case,signed_orders=[-1,0,1],finest_minus_one=last['order_T'][0],difference_from_vendor=difference,
            vendor_tolerance=tolerance,complete_staircase_convergence=list(grid.values()),basis_refinement=dbasis,slice_refinement=dslice,
            independent_native=native,checks=checks,passed=all(checks.values()))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    protocol=ROOT/'docs/verification/periodic-ansys-slant-protocol.json'
    spec=json.loads(protocol.read_bytes())
    results=measure(spec,args.data,source_digest(protocol))
    report={'schema':'isophotonix-ansys-slant-results','protocol_sha256':hashlib.sha256(protocol.read_bytes()).hexdigest(),
            'source':spec['source'],'cases':results,'basis_note':'Power is compared with Ansys; phase here is referenced to our two material faces and compared only with native Meep.'}
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print({name:(case['finest_minus_one'],case['difference_from_vendor'],case['checks']) for name,case in results.items()})
