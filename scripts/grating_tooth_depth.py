"""Isolate the full-height vertical silicon rule in the teeth of the straight finite grating."""
import numpy as np

from scripts.grating_residual_depth import apply as add_residual_film


def fraction(coordinates, step, lower, upper):
    return np.clip(
        (np.minimum(coordinates + step / 2, upper) - np.maximum(coordinates - step / 2, lower)) / step,
        0, 1,
    )


def previous_average(values, axis):
    indices = np.maximum(0, np.arange(values.shape[axis]) - 1)
    return (values + np.take(values, indices, axis=axis)) / 2


def vertical_shape(model, z, component):
    """Direct-minus-center change of the 260 nm column, with native Ey/Ex/Ez staggering."""
    step = 1 / model["resolution"]
    si, oxide = model["n_si"] ** 2, model["n_oxide"] ** 2
    old_cell = fraction(z, step, 0, model["height"])
    if component == 2:
        direct = 1 / (old_cell / si + (1 - old_cell) / oxide)
        previous = oxide + (si - oxide) * old_cell
    else:
        direct = oxide + (si - oxide) * fraction(z - step / 2, step, 0, model["height"])
        previous = oxide + (si - oxide) * previous_average(old_cell, 0)
    return direct - previous


def apply(model, axes, staggered):
    """Keep the measured 100 nm film correction, then edit only the registered tooth columns."""
    if model["geometry"] != "tidy3d" or model["resolution"] != 12 or model.get("grating_domain") != "mirror-y":
        raise ValueError("The tooth-depth control requires the registered r12 straight half-domain.")
    add_residual_film(model, axes, staggered)
    x, y, z = axes
    step = 1 / model["resolution"]
    weights = np.zeros_like(x)
    for j in range(model["teeth"]):
        start = j * model["period"]
        weights += fraction(x, step, start, start + model["fill"] * model["period"])
    tooth = weights[:, None] * fraction(y, step, -model["width"] / 2, model["width"] / 2)
    for component in range(3):
        lateral = tooth
        if component != 0:
            lateral = previous_average(lateral, 0)
        if component != 1:
            lateral = previous_average(lateral, 1)
        delta = vertical_shape(model, z, component)
        for k in np.flatnonzero(np.abs(delta) > 1e-12):
            staggered[component, :, :, k] += lateral * delta[k]
    return staggered
