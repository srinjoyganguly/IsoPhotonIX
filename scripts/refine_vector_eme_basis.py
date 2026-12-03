"""Retain additional propagating transverse basis fields at the same physical strip junction."""
import argparse,json,os
from pathlib import Path
import numpy as np
from qualify_vector_eme import solve,CORE,CLAD
from backend.vector_eme import vector_network,port_powers


def run(raw,counts=(4,8,12)):
    raw.mkdir(exist_ok=True,parents=True);out={}
    for res in (24,32):
        cfg=dict(span_um=[3.,3.],grid=[3*res]*2,pml_um=0.,wavelength_um=1.55,
                 background_index=[CLAD,0.],mode_count=max(counts),guess_index=CORE+.02)
        bases=[solve(raw,f'r{res}-width{width}',dict(index=[CORE,0.],size_um=[width,.22]),cfg) for width in (.5,.46)]
        for count in counts:
            subset=[m[:count] for m in bases]
            for projection in ('reciprocal','reciprocal-reverse'):
                net=vector_network(subset,[20.,20.],projection=projection);S=net['S']
                powers=port_powers(subset,S)
                out[f'r{res}-m{count}-{projection}']=dict(continuity=net['interface_residuals'][0].tolist(),
                     power_balance=[p['unaccounted'] for p in powers],transmitted=[p['transmission'] for p in powers],
                     guided_above_exterior=[[bool(m['n_eff'].real>CLAD) for m in row] for row in subset],
                     direct_through=np.abs(np.diag(S[count:,:count])**2).tolist(),
                     reverse_through=np.abs(np.diag(S[:count,count:])**2).tolist())
                print(res,count,projection,max(net['interface_residuals'][0,[0,1,2,count,count+1,count+2]]),flush=True)
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('raw',type=Path);p.add_argument('output',type=Path);p.add_argument('--supercell',action='store_true');a=p.parse_args()
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});a.output.write_text(json.dumps(run(a.raw,(16,24,32) if a.supercell else (4,8,12)),separators=(',',':'),allow_nan=False)+'\n')
