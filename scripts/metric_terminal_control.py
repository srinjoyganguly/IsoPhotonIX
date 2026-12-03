"""Fixed downstream displacement and duration for the registered finite grating echo test."""
from pathlib import Path

import numpy as np

STUDIES = ("duration", "lead-6um")
PROTOCOL = Path(__file__).resolve().parents[1] / "docs/verification/finite-fiber-terminal-control-protocol.json"


def physical_grid(x, pml_um, study):
    if study not in STUDIES:
        raise ValueError("Unknown finite-grating terminal control")
    if study == "duration":
        return x
    boundary = int(np.argmin(abs(x - (x[0] + pml_um))))
    if not np.isclose(x[boundary] - x[0], pml_um, atol=1e-10, rtol=0):
        raise ValueError("PML interface is not registered on a physical edge")
    # Translate the original absorber without modifying its cell widths. All old interior
    # nodes, including every source/receiver node, survive bit-for-bit in the new domain.
    extension = 6.0
    cells = int(np.ceil(extension / (x[boundary + 1] - x[boundary])))
    lo = x[boundary] - extension
    inserted = np.linspace(lo, x[boundary], cells, endpoint=False)
    result = np.r_[x[:boundary] - extension, inserted, x[boundary:]]
    if not np.all(np.diff(result) > 0):
        raise ValueError("Invalid extension of straight lead")
    return result


def windows():
    return range(360, 3601, 60)


class MinimumDuration:
    def __init__(self, inner, dt_seconds):
        self.inner = inner
        self.dt_seconds = dt_seconds

    def evaluate(self, checkpoint):
        row = self.inner.evaluate(checkpoint)
        if checkpoint.manifest["end"] * self.dt_seconds * 1e15 < 3000:
            row = {**row, "qualified": False, "awaiting_minimum_device_fs": 3000}
        return row
