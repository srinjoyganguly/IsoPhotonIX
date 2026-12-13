"""Same-step comparison of two vertical samplings across the 160 nm grating etch band."""
from pathlib import Path

import numpy as np

from scripts.metric_taper_refinement import physical_grid as taper_grid

CONTROL = "etch-z-20nm-control"
REFINED = "etch-z-16nm"
STUDIES = (CONTROL, REFINED)
PROTOCOL = Path(__file__).resolve().parents[1] / "docs/verification/finite-fiber-etch-z-protocol.json"
DT = 36e-18
END_FS = {"reference": 600, "device": 1920}


def vertical(z, study):
    """Leave every exterior z edge and both interfaces untouched."""
    z = np.asarray(z)
    if study not in STUDIES:
        raise ValueError("Unknown etch sampling")
    lo, hi = (int(np.argmin(abs(z - value))) for value in (.1, .26))
    if hi-lo != 8 or not np.allclose(z[lo:hi+1], np.linspace(.1, .26, 9), atol=1e-13, rtol=0):
        raise ValueError("Expected eight registered 20 nm layers over the etch")
    if study == CONTROL:
        return z
    edges = np.r_[z[:lo+1], np.linspace(z[lo], z[hi], 11)[1:-1], z[hi:]]
    step = np.diff(edges)
    if np.any(step <= 0) or max(np.max(step[1:]/step[:-1]), np.max(step[:-1]/step[1:])) >= 1.4:
        raise ValueError("Excessive vertical mesh transition")
    return edges


def courant(grid):
    factor = DT / grid.cfl_time_step(1.)
    if not 0 < factor <= .96 or grid.cfl_time_step(factor) != DT:
        raise ValueError("This grid cannot support the exact matched 36 as time step")
    return factor


class FixedHorizon:
    """Record the original physical windows, including failures at the agreed stopping time."""
    def __init__(self, inner, last):
        self.inner = inner
        self.last = last

    def evaluate(self, checkpoint):
        result = self.inner.evaluate(checkpoint)
        if checkpoint.manifest["end"] < self.last:
            return {**result, "qualified": False, "awaiting_step": self.last}
        return result
