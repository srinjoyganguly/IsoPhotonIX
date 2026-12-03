"""Compare independent polygonal waveguide solves with the digitized experiment and its own FEM curves."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERIFICATION = ROOT/"docs/verification"


def assess(folder):
    def load(p):
        return json.loads(p.read_bytes())
    fig=load(folder/"digitized.json")
    waves=fig["wavelengths_um"]
    prior=load(VERIFICATION/"independent-sem-index.json")
    results=[]
    for item in prior["profiles"]:
        w=item["bottom_nm"]
        source=fig["series"][str(w)]
        records=[load(folder/f"guide-{w}-{round(lam*1000)}.json") for lam in waves]
        if any(abs(r["base_nm"]-w)>1e-10 or abs(r["wavelength_um"]-lam)>1e-12 or r["quasi_te_fraction"]<.8
               for r,lam in zip(records,waves)):
            raise ValueError("Independent native guide identity is inconsistent.")
        n=[r["neff"] for r in records]
        ng=[n[i]-waves[i]*(n[i+1]-n[i-1])/(waves[i+1]-waves[i-1]) for i in (1,2,3)]
        center=source["table_at_1550"]
        delta=fig["group_index_error_vs_table"]
        values={}
        for name,local,indices in [("phase",n,range(5)),("group",ng,(1,2,3))]:
            original=source[name]
            measured=[original["measured"][i] for i in indices]
            vendor=[original["published_fem"][i] for i in indices]
            limits=[original["marker_vertical_halfspan"][i]+center[name]["axis_per_pixel"] for i in indices]
            values[name]=dict(wavelength_um=[waves[i] for i in indices],independent_fem=local,
                measured_figure=measured,authors_fem=vendor,figure_marker_halfspan_plus_one_pixel=limits,
                inside_plotted_extent=[abs(a-b)<=u for a,b,u in zip(local,measured,limits)],
                mean_signed_vs_measurement=sum(a-b for a,b in zip(local,measured))/len(local),
                mean_abs_vs_authors_fem=sum(abs(a-b) for a,b in zip(local,vendor))/len(local),
                independent_marker_estimator_max_difference=original["independent_pixel_estimator_max_difference"])
        results.append(dict(sem_base_nm=w,table_at_1550=center,group_from_slope=source["phase_derived_group"],
                group_label_mismatch=delta["assigned_by_printed_figure_labels"][str(w)],
                group_when_assigned_by_table=delta["assigned_by_table"][str(w)],
                group_10nm_vs_prior_2p5nm=ng[1]-item["results"]["ng"]["simulated"],
                central_neff_vs_original=n[2]-item["results"]["neff"]["simulated"],
                minimum_quasi_te_fraction=min(r["quasi_te_fraction"] for r in records),
                worker_seconds=sum(r["elapsed_s"] for r in records),**values))
    return dict(schema="isophotonix-fabricated-strips-dispersion-v1",
                protocol_sha256=hashlib.sha256((VERIFICATION/"fabrication-published-dispersion-protocol.json").read_bytes()).hexdigest(),
                figure_rgb_sha256=fig["native_figure_rgb_sha256"],axes=fig["axes"],profiles=results,
                interpretation="Figure 7 lower-panel outer width labels are reversed relative to Table I and the independent slope of each upper measured phase-index series. The widest phase index visibly differs from the Table I central value, reported to only two decimal places. Plot marker extents include a pixel of digitization and do not replace the published table uncertainties.",
                limits="Bulk dispersion and straight observed-size trapezoids, no optical retuning. One paper and three waveguides. Source curves are approximate readouts of the original study.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args()
    with a.output.open("x") as f:
        json.dump(assess(a.folder),f,indent=2,allow_nan=False);f.write("\n")
