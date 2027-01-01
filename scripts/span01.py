"""Extend the side boundaries, retaining the original 85 positive-y launch cells."""
from pathlib import Path

import numpy as np

from scripts import metric_collection as base
from scripts.metric_etch_refinement import FixedHorizon

PROTOCOL=Path(__file__).resolve().parents[1]/"docs/verification/span01.md"
STUDY="span-fixed"
PAD,WIDE=48,47
CONFIG_FS,END_FS,DT=base.CONFIG_FS,base.END_FS,base.DT
extend,courant,taper_grid=base.extend,base.courant,base.taper_grid


def lateral(y):
    if (len(y)!=185 or not np.array_equal(y,-y[::-1]) or not np.isclose(y[-8],6.33)
            or np.any(np.diff(y)<=0) or not np.allclose(np.diff(y[-8:]),y[-1]-y[-2],atol=1e-13,rtol=0)):
        raise ValueError("Unexpected parent axis")
    extension=y[-1]+np.arange(1,PAD+1)*(y[-1]-y[-2])
    out=np.r_[-extension[::-1],y,extension]
    if abs(out[-9]-10.8)>.01 or np.argmin(abs(out-10.8))!=len(out)-9:
        raise ValueError("Unexpected beam edge")
    return out


def vertical(z,study):
    if study!=STUDY:
        raise ValueError("Wrong fixed sheet")
    return base.vertical(z,base.STUDY)


def check_native(root,metadata,coordinates):
    """The full propagation worker calls this hook before its first time step."""
    from scripts.run_span01 import check_native as validate
    if metadata["physical_study"]!=STUDY:
        raise ValueError("Expected the fixed source")
    return validate(root,metadata,coordinates,host=False)
