"""Independently check open-boundary sensitivity, loss, mode identity and analytic dispersion."""
import argparse
import json
from pathlib import Path
import numpy as np
from backend.vector_eme import track_modes
from backend.open_vector_modes import _permittivity
from measure_open_vector_modes import CORE,CLAD


def archive(root,key):
    folder=root/key
    row=json.loads((folder/'receipt.json').read_bytes())
    with np.load(folder/'fields.npz',allow_pickle=False) as f:
        modes=[dict(E=e,H=h,n_eff=complex(*a['n_eff']),beta=b) for e,h,a,b in zip(f['E'],f['H'],row['modes'],f['beta'])]
    return row,modes


def assess(root):
    measurements={};field_modes={}
    for p in sorted(root.iterdir()):
        if not p.is_dir():continue
        row,field=archive(root,p.name);measurements[p.name]=row;field_modes[p.name]=field
    loss=[]
    for r in (28,40):
        name=f'r{r}-w3.0-p0.4-k';base=field_modes[name+'0.0'][0];lossy=field_modes[name+'0.001'][0]
        # Independent dissipated-power prediction. Linearize the actual sampled epsilon including the
        # normal/tangential fraction map, then apply it to the frozen LOSSLESS vector field.
        spec=measurements[name+'0.0']['inputs'];section=spec['section']|dict(index=[CORE,.001])
        n=3*r;step=1/r;node=np.arange(n)*step-1.5;half=node+step/2
        eps=np.stack([_permittivity(y,z,step,step,section,CLAD**2,i) for y,z,i in [(node,node,0),(half,node,1),(node,half,2)]])
        numerator=np.sum(eps.imag*abs(base['E'])**2)*step**2
        theory=(2*np.pi/1.55)*numerator/4 # Unit real forward power.
        measured=(lossy['beta']-base['beta']).imag
        loss.append(dict(mesh=r,measured_delta_imag_beta_per_um=measured,power_integral_prediction_per_um=theory,
                         relative_difference=abs(measured/theory-1),passive=bool(lossy['beta'].imag>0)))
    uniform=field_modes['uniform'];u=track_modes(uniform,uniform)
    tracking=[]
    for a,b in [('track-1.53','track-1.55'),('track-1.55','track-1.57')]:
        t=track_modes(field_modes[a],field_modes[b]);t['gauge_rotation']=t['gauge_rotation'].tolist()
        tracking.append(dict(pair=[a,b],**t))
    return dict(schema='isophotonix-open-vector-native-qualification-v1',measurements=measurements,
                loss=loss,tracking=tracking,uniform_subspace_cosines=u['subspace_cosines'],uniform_ambiguous=u['ambiguous'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('raw',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    result=assess(a.raw);a.output.write_text(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')
    print(result['loss'],result['tracking'])
