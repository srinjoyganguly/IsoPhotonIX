"""Plot the two measured ring power spectra at their common physical reference planes."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.loaded_ring_x_registration import digest


def plot(parent, candidate, receipt, output):
    evidence = json.loads(receipt.read_bytes())
    wall = evidence["matched_wall_comparison"]
    colors = ("#384f73", "#00836b")
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True, layout="constrained")
    order = ("Reflection", "Through", "Drop", "Add")
    for data, expected, name, color in zip(
        (parent, candidate),
        (wall["parent_spectra_sha256"], evidence["dense_local_spectra_sha256"]),
        ("Original wall", "Revised wall"),
        colors,
    ):
        spectrum = data / "z-registered-spectra.npz"
        if digest(spectrum) != expected:
            raise ValueError("Input spectrum does not match its measured optical receipt.")
        with np.load(spectrum, allow_pickle=False) as archive:
            wavelength = 1000 * archive["wavelength_um"]
            power = abs(archive["common_s"][-1]) ** 2
            valid = archive["native_power_mask"]
            for j, ax in enumerate(axes.flat):
                y = np.where(valid[:, j] & (wavelength >= 1542) & (wavelength <= 1556), power[:, j], np.nan)
                ax.plot(wavelength, y, lw=1.75, color=color, label=name)
    target = evidence["central"]["published_um"] * 1000
    axes[1, 0].scatter([target], [evidence["central"]["published_power"]], marker="D", s=32,
                       color="#b5462e", zorder=3, label="Published Ansys peak")
    for i, ax in enumerate(axes.flat):
        ax.axvline(target, color="#a48175", linestyle=":", lw=0.8)
        ax.set_xlim(1542, 1556)
        ax.set_ylim(bottom=0)
        ax.set_title(order[i], loc="left", fontsize=11, weight="bold")
        ax.grid(axis="y", color="#c9d0d4", lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        if i % 2 == 0:
            ax.set_ylabel("Normalized power")
        if i >= 2:
            ax.set_xlabel("Vacuum wavelength (nm)")
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, fontsize=9, frameon=False)
    fig.suptitle(f"Four-port ring response at {evidence['resolution']} cells/µm", size=15)
    encoding = {"pil_kwargs": {"lossless": True, "method": 6}} if output.suffix.lower()==".webp" else {}
    fig.savefig(output, dpi=180, facecolor="white", **encoding)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "candidate", "receipt", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    plot(args.parent, args.candidate, args.receipt, args.output)
