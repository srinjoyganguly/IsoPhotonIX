"""Plot measured powers, complex changes and differential port phase on the two registered meshes."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def render(measurement, output):
    rows = measurement["samples"]
    if len(rows) != 48 or len(measurement["relative_outputs"]["rows"]) != 12:
        raise ValueError("Expected all four physical inputs and outputs at three native wavelengths.")
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.7), gridspec_kw={"width_ratios": [1.09, 1.10, 1.04]})
    fig.subplots_adjust(left=.063, right=.985, bottom=.27, top=.77, wspace=.42)
    fig.suptitle("Four-port silicon circuit on two independently simulated meshes",
                 x=.062, y=.957, ha="left", fontsize=17, fontweight="semibold")
    fig.text(.063, .845, "Two coupled rails  •  250 nm silicon in silica  •  fixed monitor planes at ±9.5 µm",
             fontsize=10, color="#425469")
    colors = {"r16": "#246d88", "r20": "#a95527"}
    for mesh in ("r16", "r20"):
        for backend, marker, style in (("fdtdx", "o", "-"), ("meep_serial", "s", "--")):
            key = backend + ("_r16" if mesh == "r16" else "")
            picks = sorted((r for r in rows if r["incoming"] == "left_lower" and r["outgoing"] == "right_lower"),
                           key=lambda r: r["wavelength_um"])
            axes[0].plot([r["wavelength_um"]*1000 for r in picks], [100*abs(complex(*r[key]))**2 for r in picks],
                         marker=marker, markerfacecolor=colors[mesh] if backend == "fdtdx" else "white",
                         linestyle=style, color=colors[mesh], linewidth=1.1, markersize=4.6,
                         label=f'{"FDTDX" if backend == "fdtdx" else "Meep"} {mesh}')
    axes[0].legend(loc="best", fontsize=7.5, ncol=2, frameon=False, columnspacing=.8)
    axes[0].set(title="Through power", xlabel="Vacuum wavelength (nm)", ylabel="Fundamental output power (%)")
    limits = measurement["thresholds"]
    for i, key in enumerate(("gpu_mesh", "meep_mesh", "cross_engine")):
        for strong, marker, color in ((False,"o","#929fa9"),(True,"D","#23798a")):
            vals = sorted(r[key]["complex_difference"] for r in rows if r[key]["strong"] == strong)
            axes[1].scatter(i+np.linspace(-.11,.11,len(vals)), vals, s=14, marker=marker,
                            facecolor="none", edgecolor=color, linewidth=.85)
    axes[1].axhline(limits["complex_tolerance"], color="#445569", linestyle="--", linewidth=.9)
    axes[1].axhline(limits["weak_complex_tolerance"], color="#85939e", linestyle=":", linewidth=.9)
    axes[1].set(xticks=range(3), xticklabels=["FDTDX\nmesh","Meep\nmesh","r20\nengines"],
                title="Signed matrix changes", ylabel="Complex distance  |ΔS|")
    axes[1].legend(handles=[Line2D([],[],linestyle="none",marker=z,color=c,markerfacecolor="none",label=l)
                            for z,c,l in (("D","#23798a","strong"),("o","#929fa9","weak"))],
                   loc="upper right", fontsize=7.5, frameon=False)
    for i, key in enumerate(("cuda_mesh", "meep_mesh", "cross_r16", "cross_r20")):
        phases = [r["wrapped_changes_rad"][key] for r in measurement["relative_outputs"]["rows"]]
        measured = sorted(v for v in phases if v is not None)
        if measured:
            axes[2].scatter(i+np.linspace(-.1,.1,len(measured)), np.abs(measured), s=17,
                            edgecolor="#695883", facecolor="none", linewidth=.9)
    axes[2].axhline(limits["phase_tolerance_rad"], color="#445569", linestyle="--", linewidth=.9)
    axes[2].set(xticks=range(4), xticklabels=["FDTDX\nmesh","Meep\nmesh","r16\nengines","r20\nengines"],
                title="Cross-to-through phase", ylabel="Absolute wrapped difference (rad)")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#bdc5cc", linewidth=.55, alpha=.6)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8)
        ax.title.set_fontsize(11.5)
    fig.text(.063,.101,"Left shows lower-left launch to lower-right output. Middle shows all 48 complex coefficients. Right compares the two forward rails for all 12 launches and wavelengths.",
             fontsize=8.2, color="#354759")
    fig.text(.063,.055,"Mesh comparisons use 16 and 20 cells/µm. Horizontal limits are registered before acquisition. Overlapping marks can represent different coefficients.",
             fontsize=8.2, color="#354759")
    fig.savefig(output,dpi=165,facecolor="white",metadata={"Software":"IsoPhotonIX"})
    plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurement",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    render(json.loads(args.measurement.read_bytes()),args.output)
