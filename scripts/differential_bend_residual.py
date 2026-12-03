"""Perform a no-interior-absorber straight-guide null for the calibrated bend decay gate."""
import argparse
from pathlib import Path

from scripts.differential_bend import APERTURE_PROTOCOL,LOAD_PROTOCOL,PROTOCOL,configuration,inverse_material

RESIDUAL_PROTOCOL='docs/verification/differential-bend-residual-protocol.json'


def run(angle,output):
    from scripts.curved_ring_coupler import acquire_config
    c=configuration('lumerical',20,angle,'x','nominal',2)
    g=c['geometry'];g['termination']='continuous-strip-exterior-CPML-only'
    g['terminal_blocks']=[]
    # A continuous silicon strip reaches each exterior CPML face.
    g['terminal_end_um']=g['shape'][0]/g['resolution']
    return acquire_config(c,f'lumerical-r20-{angle}-continuous-null-t2',output,inverse_material,
                          ('scripts/differential_bend.py','scripts/differential_bend_residual.py',
                           PROTOCOL,LOAD_PROTOCOL,APERTURE_PROTOCOL,RESIDUAL_PROTOCOL))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--angle',type=int,choices=(90,270),required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    r=run(args.angle,args.output);print(r['device_name'],r['performance'],flush=True)
