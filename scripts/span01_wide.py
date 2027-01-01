"""Extend only the finite source after the expanded-domain control."""
import numpy as np

from scripts import span01 as fixed
from scripts.span01 import (PROTOCOL,PAD,WIDE,CONFIG_FS,END_FS,DT,extend,
                           courant,taper_grid,lateral,FixedHorizon)

STUDY="span-wide"


def vertical(z,study):
    if study!=STUDY:
        raise ValueError("Wrong wide sheet")
    return fixed.vertical(z,fixed.STUDY)


def proof(x,y,e,h,delay):
    from scripts.calibrate_finite_grating import sampled_gaussian_fields,digest
    if (len(y)!=264 or delay.shape!=(2,3,750,132,1) or not np.isfinite(delay).all()
            or not np.all(delay==delay[:,:,:,:1])):
        raise ValueError("Changed support or y-dependent pulse")
    np.testing.assert_array_equal(y,-y[::-1])
    v=np.stack((e,h))
    np.testing.assert_array_equal(v,v[:,:,:,::-1])
    expected=np.stack(sampled_gaussian_fields(x,y[WIDE:-WIDE],3.6,5.4,14.5))
    a,b=v[:,:,:,WIDE:-WIDE].astype(float),expected.astype(float)
    gain=np.vdot(a,b)/np.vdot(b,b)
    error=np.linalg.norm(a-gain*b)/np.linalg.norm(a)
    if not (0<gain<1 and error<=1e-6):
        raise ValueError("Incorrect common amplitude")
    return dict(sheet_gain=float(gain),sheet_error=float(error),original_eh=digest(expected),
                original_delay=digest(delay[:,:,:,:85]))


def check_native(root,metadata,coordinates):
    """Check the expanded sheet against its own registered slices and delays."""
    from scripts.run_span01 import check_native as validate
    if metadata["physical_study"]!=STUDY:
        raise ValueError("Expected the wide source")
    return validate(root,metadata,coordinates,host=False)
