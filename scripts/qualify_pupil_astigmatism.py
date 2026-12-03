"""Acquire a prospective local scalar wave-optics campaign through canonical project job routes."""
import argparse
from pathlib import Path
from qualify_fabricated_circuit import ROOT,load,sha
from qualify_scalar_wave import acquire_cases

PROTOCOL=ROOT/'docs/verification/pupil-astigmatism-protocol.json'
DIGEST='a66464f09e8c953fdcad4848034b57104002cdd974be4c62a14c087f64431c0a'


def config_for(case,device):
    from backend.scalar_wave import example_wave
    name,coefficient,angle,n,padding=case
    cfg=example_wave('astigmatism').model_dump()
    cfg.update(device=device,points_x=n,points_y=n,padding_factor=padding)
    cfg['aberration'].update(rms_waves=coefficient,axis_deg=angle)
    return cfg


def acquire(state,device,only=None):
    def cases():
        for params in load(PROTOCOL)['campaign']:
            if device=='gpu' and params[0]!='normal':continue
            if not only or params[0] in only:yield params[0]+'-'+device,config_for(params,device)
    acquire_cases(state,device,cases)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--state',type=Path,required=True)
    p.add_argument('--device',choices=['cpu','gpu'],required=True);p.add_argument('--only',nargs='*')
    args=p.parse_args()
    if sha(PROTOCOL)!=DIGEST:raise ValueError('Registered scalar optics protocol changed.')
    acquire(args.state.resolve(),args.device,args.only)
