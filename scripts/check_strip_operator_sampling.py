"""Measure actual local dielectric samples per Yee component; an exploratory geometry diagnostic."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.mode_area import dual_widths


def main(output):
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    import tidy3d as td
    from tidy3d.plugins.waveguide import RectangularDielectric
    from tidy3d.components.mode.mode_solver import tidy3d_extras
    if td.__version__!='2.11.2' or tidy3d_extras['use_local_subpixel']:
        raise ValueError('This diagnostic describes the registered base local Tidy3D 2.11.2 operator.')
    core=td.material_library['cSi']['Li1993_293K'];clad=td.material_library['SiO2']['Horiba']
    freq=td.C_0/1.55;eps0=complex(clad.eps_model(freq));eps1=complex(core.eps_model(freq))
    output_rows=[]
    for n in (15,30,60,90,120,150):
        guide=RectangularDielectric(wavelength=1.55,core_width=.5,core_thickness=.22,
                core_medium=core,clad_medium=clad,grid_resolution=n,mode_spec=td.ModeSpec(num_modes=2))
        model=guide.mode_solver;grid=model._solver_grid
        # _get_epsilon -> epsilon_on_grid produces the three diagonal material inputs to the unsmoothed solver.
        native=np.asarray(model._get_epsilon(freq))
        materials={}
        for channel,index in [('Ex',0),('Ey',4),('Ez',8)]:
            sampled=model.simulation.epsilon_on_grid(grid,channel,freq).squeeze('x').transpose('y','z')
            np.testing.assert_array_equal(native[index,0],sampled)
            label=np.isclose(sampled,eps1,atol=1e-11,rtol=0)
            assert np.all(label|np.isclose(sampled,eps0,atol=1e-11,rtol=0))
            y=np.asarray(sampled.y);z=np.asarray(sampled.z)
            wy=dual_widths(y,[y[0],y[-1]]);wz=dual_widths(z,[z[0],z[-1]])
            w=float(np.sum(wy[np.any(label,axis=1)]));h=float(np.sum(wz[np.any(label,axis=0)]))
            area=float(np.sum(label*wy[:,None]*wz))
            assert abs(w*h-area)<1e-12 and not label[0].any() and not label[:,0].any()
            materials[channel]={'silicon_y_cells':int(np.sum(np.any(label,axis=1))),'silicon_z_cells':int(np.sum(np.any(label,axis=0))),
                                'sampled_width_um':w,'sampled_height_um':h,'sampled_area_um2':area,
                                'signed_area_relative_to_nominal':(area-.11)/.11,
                                'native_epsilon_sha256':hashlib.sha256(np.asarray(sampled).tobytes()).hexdigest()}
        output_rows.append({'grid_resolution':n,'components':materials})
    result={'schema':'isophotonix-local-strip-dielectric-sampling','version':1,'exploratory':True,'nominal_silicon_area_um2':.11,
            'method':'Actual sample coordinates, unsmoothed complex diagonal permittivity and native silicon labels, integrated component by component on their respective dual cells.',
            'scope':'Geometric diagnostic of the installed local operator. Distinct Yee tensor sampling means there is no single corrected width or height. This does not identify the backend that produced the published scalars.',
            'tidy3d':td.__version__,'subpixel_smoothing_active':False,'rows':output_rows}
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);main(p.parse_args().output)
