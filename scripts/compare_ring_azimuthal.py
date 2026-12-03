"""Test whether the stronger reverse-port suppression also occurs in the circulating Hz field."""
import argparse
import json
from pathlib import Path

from scripts.loaded_ring_x_registration import digest
from scripts.review_ring_azimuthal import PROTOCOL


def compare(original,revised):
    studies=[json.loads(path.read_bytes()) for path in (original,revised)]
    if studies[0]["acquisition_id"]==studies[1]["acquisition_id"] or any(m["protocol_sha256"]!=digest(PROTOCOL) for m in studies):
        raise ValueError("Independent native acquisitions with the registered observer are required.")
    if studies[0]["native_radii_um"]!=studies[1]["native_radii_um"]:
        raise ValueError("Observer radii differ between the two models.")
    observer=all(r["neutrality"]["pass_observer_neutrality"] for r in studies)
    cases={}
    for name in studies[0]["frequencies"]:
        a,b=(v["frequencies"][name] for v in studies)
        qualifies=observer and all(x["paired_mode_qualified"] for x in (a,b)) and a["dominant_orders"]==b["dominant_orders"]
        reductions=[]
        for old,new in zip(a["samples"],b["samples"],strict=True):
            if (old["radial_offset_um"],old["time_fraction"])!=(new["radial_offset_um"],new["time_fraction"]):
                raise ValueError("Observation positions or integration windows differ.")
            before=old["negative_positive_squared_amplitude"]
            after=new["negative_positive_squared_amplitude"]
            reductions.append(dict(radius_offset_um=old["radial_offset_um"],time_fraction=old["time_fraction"],
                                   original_squared_ratio=before,revised_squared_ratio=after,
                                   relative_reduction=1-after/before if before>0 else None))
        passes=bool(qualifies and all(r["relative_reduction"] is not None and r["relative_reduction"]>=.25 for r in reductions))
        cases[name]=dict(wavelengths_um=[a["wavelength_um"],b["wavelength_um"]],original_orders=a["dominant_orders"],
                         revised_orders=b["dominant_orders"],two_arms_qualified=bool(qualifies),samples=reductions,
                         all_nine_reductions_at_least_25_percent=passes)
    return dict(protocol_sha256=digest(PROTOCOL),analysis_sha256=digest(Path(__file__)),
                optical_receipt_hashes=[digest(original),digest(revised)],observer_neutral=observer,frequencies=cases,
                registered_central_internal_suppression=cases["central"]["all_nine_reductions_at_least_25_percent"],
                scope="This compares local angular Hz coefficients. For central/adjacent entries it compares matched order at each arm's own measured peak; the filed-wavelength case has identical vacuum wavelength. No directional optical power, cavity loss, scattering location or unique temporal pole is inferred.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("original","revised","output"):parser.add_argument(name,type=Path)
    args=parser.parse_args()
    args.output.write_text(json.dumps(compare(args.original,args.revised),indent=2,allow_nan=False)+"\n")
