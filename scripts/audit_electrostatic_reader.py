"""Stress the v15 output verifier against series layers, skew cells, reversed/offset voltage and forged diagnostics."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.electrostatic_results import acquire,read_arrays
from backend.electrostatic_solver import EPSILON_0_F_PER_M


def run(config):
    cases=[]
    for w,h,ny,nz,bottom,top in [(16.,.5,80,24,999.,999.0000011),(2.,16.,16,64,-.003,.008),
                                  (16.,.5,80,24,1.3,-.2),(4.,2.,24,48,-999.,-998.9999985)]:
        cfg=copy.deepcopy(config)
        cfg.update(ny=ny,nz=nz,bottom_V=bottom,top_V=top,background_epsilon_r=1.)
        domain=cfg['geometry']['domain'];domain.update(y=w,z=h)
        obj=cfg['geometry']['objects'][0];obj['position'].update(y=0.,z=-h/4)
        obj['size'].update(y=w,z=h/2);cfg['geometry']['components']=[]
        cfg['static_epsilon_by_id']={obj['id']:4.}
        ref_C=EPSILON_0_F_PER_M*w/(h*.5/4.+h*.5)
        ref_D=-ref_C*(top-bottom)/(w*1e-6)
        with tempfile.TemporaryDirectory(prefix='isophotonix-skew-static-') as data:
            meta=acquire(cfg,data);meta['config']=cfg
            a=read_arrays(data,cfg,meta)
            error_C=abs(meta['capacitance']['capacitance_F_per_m']/ref_C-1)
            error_D=float(np.max(abs(a['Dz_faces_C_per_m2']/ref_D-1)))
            err_y=float(np.max(abs(a['Dy_faces_C_per_m2']/ref_D)))
            forgeries={}
            for key,bad in [('gauss_residual_relative',-2.),('charge_imbalance_relative',200.),
                            ('max_cell_net_flux_C_per_m',1e12),('capacitance_difference_relative',9e-9)]:
                altered=copy.deepcopy(meta);altered['capacitance'][key]=bad
                try:read_arrays(data,cfg,altered)
                except ValueError as exc:forgeries[key]='conservation diagnostics' in str(exc)
                else:forgeries[key]=False
            cases.append({'width_height_um':[w,h],'grid_ny_nz':[ny,nz],'top_V':top,'bottom_V':bottom,
                       'bias_V':top-bottom,'actual_cpu':meta['actual_device'],'measured_capacitance_F_per_m':meta['capacitance']['capacitance_F_per_m'],
                       'analytic_capacitance_F_per_m':ref_C,'relative_capacitance_error':error_C,
                       'maximum_relative_normal_displacement_error':error_D,'maximum_spurious_lateral_displacement_ratio':err_y,
                       'reader_accepted_true_physical_output':True,'rejected_forged_scalars':forgeries,
                       'passed':max(error_C,error_D,err_y)<1e-9 and all(forgeries.values())})
    return {'schema':'isophotonix-electrostatic-independent-reader-audit','version':1,
            'laminate':'Equal thickness layers, epsr 4 below and 1 above. C=epsilon0*W/(H/8+H/2). Dz=-C*bias/W.',
            'cases':cases,'passed':all(row['passed'] for row in cases)}


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('native_config',type=Path);ap.add_argument('--output',required=True,type=Path);args=ap.parse_args()
    if hasattr(os,'sched_setaffinity'):os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    report=run(json.loads(args.native_config.read_bytes()))
    with args.output.open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
    if not report['passed']:raise SystemExit(1)
