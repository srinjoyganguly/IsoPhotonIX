"""Check the independent public-route longer-duration and additional-mesh controls of the finite Lorentz phase."""
import argparse
from pathlib import Path
import numpy as np
from analyze_fdtdx_lorentz import find,late,fdtdx_checks
from analyze_periodic_fdfd import compact_save
from qualify_fdtdx_lorentz import ROOT,PROTOCOL,load,sha

def run(state,stock,out):
    registration=PROTOCOL.with_name('fdtdx-lorentz-phase-refinement-protocol.json')
    if sha(registration)!='7159d5838e1794167efb366e60e062007c260aa7a099a2a02ccc83645ce0fada':raise ValueError('Refinement protocol changed.')
    runs={};cross={};checks={};ratios={}
    for mesh,duration in ((24,90),(24,120),(28,90)):
        tag=f'r{mesh}-{duration}fs';present=[]
        for solver in ('meep','fdtdx'):
            recent=[]
            for role in ('full','weak'):
                folder,m=find(stock if solver=='meep' and (mesh,duration)==(24,90) else state,solver,'cpu',mesh,duration,role)
                with np.load(folder/'arrays.npz') as a:
                    source_position=m['source']['position_um']
                    fit=late(a['probe_times_fs'],a['probe_electric'][:,1],1.55,duration)
                    recent.append(complex(*fit['phasor_re_im'][-1]));present.append(fit['qualified'])
                    labels=a['design_object_labels']
                    row={'job':folder.name,'arrays_sha256':sha(folder/'arrays.npz'),'implementation_sha256':sha(folder/'implementation.zip'),
                        'config_sha256':sha(folder/'config.json'),'grid_xyz':m['grid_shape'],'steps':m['time_steps'],'actual_duration_fs':m['actual_duration_fs'],
                        'actual_device':m['actual_device'],'timings':m['timings'],'requested_source_um':m['config']['source_um'],'applied_source_um':source_position,
                        'physical_probe_um':m['field_probe']['position_um'],'label_voxel_counts':np.bincount(labels.ravel()).tolist(),'fitted_response':fit}
                    if solver=='fdtdx':
                        row.update(performance=m['performance'],current=m['source']['current_check'],physical_checks=fdtdx_checks(a,m,mesh)['checks'])
                        checks[tag+'-'+role+'-native']=all(row['physical_checks'].values())
                    runs[(solver+'-'+tag+'-'+role)]=row
            ratios[(mesh,duration,solver)]=recent[0]/recent[1]
        fa=ratios[(mesh,duration,'fdtdx')];ma=ratios[(mesh,duration,'meep')]
        difference=abs(abs(fa)-abs(ma));phase=float(np.angle(fa/ma))
        cross[tag]={'actual_window_qualification':all(present),'fdtdx_magnitude':abs(fa),'fdtdx_phase':float(np.angle(fa)),
            'meep_magnitude':abs(ma),'meep_phase':float(np.angle(ma)),'magnitude_difference':difference,'signed_phase_difference_rad':phase}
        checks[tag+'_settled']=all(present);checks[tag+'_magnitude']=all(present) and difference<=.15;checks[tag+'_phase']=all(present) and abs(phase)<=.18
    sensitivity={}
    for solver in ('fdtdx','meep'):
        for label,case,mag_gate,phase_gate in [('duration',(24,120,solver),.03,.03),('spatial_mesh',(28,90,solver),.15,.18)]:
            q=ratios[case]/ratios[(24,90,solver)];mag=float(abs(abs(q)-1));phase=float(np.angle(q))
            sensitivity[solver+'_'+label]={'relative_magnitude_change':mag,'signed_phase_change_rad':phase}
            checks[solver+'_'+label]=mag<=mag_gate and abs(phase)<=phase_gate
    doc={'schema':'isophotonix-finite-lorentz-phase-refinement','version':1,'protocol_sha256':sha(registration),'checks':checks,
         'raw':runs,'native_comparisons':cross,'independent_sensitivity':sensitivity,
         'open':[k for k,v in checks.items() if not v]}
    compact_save(out,doc);print('comparisons',cross,'sensitivity',sensitivity,'open',doc['open'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--state',required=True,type=Path);p.add_argument('--stock',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();run(a.state,a.stock,a.output)
