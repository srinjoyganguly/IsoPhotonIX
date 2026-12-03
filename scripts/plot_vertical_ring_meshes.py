"""Show a measured mesh comparison at fixed wavelength and independent commercial anchor points."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.loaded_ring_x_registration import digest
from scripts.loaded_ring_x_spectra import WAVES


def spectrum(folder, receipt):
    metadata = json.loads(receipt.read_bytes())
    source = folder / "z-registered-spectra.npz"
    if digest(source) != metadata["dense_local_spectra_sha256"]:
        raise ValueError("The preserved field reduction differs from its receipt.")
    with np.load(source, allow_pickle=False) as stored:
        if not np.array_equal(stored["wavelength_um"], WAVES):
            raise ValueError("The native spectral axes differ.")
        data = {k: stored[k] for k in ("common_s", "native_phase_mask", "native_power_mask", "amplitude_floor")}
    return metadata, data


def plot(r20, r24, receipts, image):
    a, one = spectrum(r20, receipts / "ring-vertical-r20-device.json")
    b, two = spectrum(r24, receipts / "ring-vertical-device.json")
    if a["project_source_sha256"] != b["project_source_sha256"]:
        raise ValueError("The absolute commercial anchors have different provenance.")
    nm = WAVES * 1000
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.1), layout="constrained")
    colors = ("#ab552a", "#007b78")
    for material, state, mesh, color in ((a, one, 20, colors[0]), (b, two, 24, colors[1])):
        s = state["common_s"][-1]
        for axis, channel in ((axes[0, 0], 2), (axes[0, 1], 0)):
            mask = state["native_power_mask"][:, channel]
            axis.plot(nm, np.where(mask, abs(s[:, channel])**2, np.nan), color=color, lw=1.8,
                label=f"{mesh} cells/µm", zorder=2)
        raw = material["central"]["new"]
        if raw["qualified"]:
            axes[0, 0].plot(1000*raw["wavelength_um"], raw["drop_power"], "o", color=color, ms=4)
    original = a["central"]
    selected = min(a["selected_bins"], key=lambda s: abs(s["wavelength_um"]-original["published_um"]))
    for axis, channel in ((axes[0, 0], 2), (axes[0, 1], 0)):
        axis.plot(1000*original["published_um"], selected["commercial_power"][channel], "D",
            mfc="#2a3346", mec="white", mew=.6, ms=6.6, label="Ansys at 1550.092 nm")
        axis.set_xlim(1537, 1559)
        axis.set_xticks([1540,1545,1550,1555])
        region=(nm>=1537)&(nm<=1559)
        peak=max(abs(v["common_s"][-1,region,channel]).max()**2 for v in (one,two))
        axis.set_ylim(0,1.23*max(peak,selected["commercial_power"][channel]))
        axis.set_ylabel("Power fraction")
        axis.legend(frameon=False, fontsize=8.4)
    axes[0, 0].set_title("Central drop power", loc="left")
    axes[0, 1].set_title("Reflected power near the central line", loc="left")
    left, right = one["common_s"][-1], two["common_s"][-1]
    for channel, color, label in ((1, "#4d5f95", "Through"), (2, "#007b78", "Drop")):
        valid_p = one["native_power_mask"][:, channel] & two["native_power_mask"][:, channel]
        valid_s = (one["native_phase_mask"][:, channel] & two["native_phase_mask"][:, channel]
            & (abs(left[:, channel]) > one["amplitude_floor"][:, channel])
            & (abs(right[:, channel]) > two["amplitude_floor"][:, channel]))
        trace = np.angle(right[:, channel] * left[:, channel].conj())
        axes[1, 0].plot(nm, np.where(valid_p, abs(abs(right[:, channel])**2-abs(left[:, channel])**2), np.nan),
            color=color, lw=1.25, label=label)
        axes[1, 1].plot(nm, np.where(valid_s, abs(trace), np.nan), color=color, lw=1.25, label=label)
    for axis, limit, title, label in ((axes[1, 0], .02, "Power difference between meshes", "Absolute power difference"),
                                      (axes[1, 1], .1, "Phase difference between meshes", "Absolute phase difference (rad)")):
        axis.axhline(limit, color="#7b6267", ls="--", lw=1, label=f"{limit:.2f} limit")
        axis.set(xlim=(1500,1600), ylabel=label)
        axis.set_title(title, loc="left")
        axis.legend(frameon=False, fontsize=8.4, ncol=3)
    for axis in axes.flat:
        axis.set_xlabel("Vacuum wavelength (nm)")
        axis.grid(alpha=.16)
        axis.spines[["top","right"]].set_visible(False)
    fig.savefig(image, dpi=165, metadata={"Title":"Measured half-cell ring mesh convergence at common physical planes"})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("r20", "r24", "receipts", "image"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    plot(a.r20, a.r24, a.receipts, a.image)
