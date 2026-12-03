"""Refine native prism integration without altering the registered monitor or static tests."""
import argparse
import os
from pathlib import Path
from unittest.mock import patch

import meep as mp
import measure_continuous_step as campaign


CANDIDATE = "refined-prism"
PROTOCOL = Path("docs/verification/vector-eme-prism-integration-refinement.json")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path)
    p.add_argument("action",choices=("static","acquire"));p.add_argument("--mesh",type=int,choices=(24,32),required=True)
    p.add_argument("--span",type=float,choices=(3.,4.5),default=3.);p.add_argument("--polarization",nargs="+",choices=("TE","TM"),default=["TE","TM"]);a=p.parse_args()
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});mp.verbosity(0)
    original_shape,original_identity=campaign.representation,campaign.version
    def refined_geometry(candidate,widths):
        if candidate!=CANDIDATE:raise ValueError("Unexpected refinement candidate.")
        return original_shape("tight-prism",widths)|dict(subpixel_tol=1e-10,subpixel_maxeval=1000000)
    def refined_identity(candidate):
        return original_identity(candidate)|dict(refinement_source=campaign.native.digest(Path(__file__)),refinement_protocol=campaign.native.digest(PROTOCOL))
    with patch.object(campaign,"representation",refined_geometry),patch.object(campaign,"version",refined_identity):
        if a.action=="static":campaign.compare(a.raw,CANDIDATE,a.mesh)
        else:
            for pol in a.polarization:campaign.acquire(a.raw,CANDIDATE,a.mesh,a.span,pol)
