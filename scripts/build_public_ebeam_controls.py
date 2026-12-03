"""Build an original 1 nm-grid coupon library for all active categories in the public EBeam deck."""
import argparse
from datetime import datetime
from pathlib import Path

import gdstk


def build(path):
    library=gdstk.Library(unit=1e-6,precision=1e-9)
    good,bad=(library.new_cell(name) for name in ("GOOD","DEFECTS"))
    checks=[("Boundary",1,0,0),("Si_width",1,.058,0),("Si_space",1,.068,0),
            ("SiN_width",4,.118,0),("SiN_space",4,.118,0),("M1_width",11,2.998,0),
            ("M1_space",11,2.998,0),("M2_width",12,4.998,0),("M2_space",12,7.998,0),
            ("MLOpen_width",13,9.998,0),("MLOpen_space",13,9.998,0),
            ("M2_M1_overlap",12,2.998,11),("DT_Metal_separation",201,19.998,12)]
    for i,(label,layer,limit,other) in enumerate(checks):
        for target,defective in ((good,False),(bad,True)):
            child=library.new_cell(("FAIL_" if defective else "PASS_")+label)
            def rect(x0,y0,x1,y1,metal):
                child.add(gdstk.rectangle((x0,y0),(x1,y1),layer=metal))
            rect(-8,-8,90,90,99)
            if label=="Boundary":
                start=110 if defective else 10
                rect(10,start,24,start+14,layer)
            elif label.endswith("_width"):
                width=limit+(-.001 if defective else .001)
                rect(10,10,30,10+width,layer)
            elif label.endswith("_space") or label.endswith("_separation"):
                gap=limit+(-.001 if defective else .001)
                rect(10,10,28,28,layer);rect(10,28+gap,28,46+gap,other or layer)
            else:
                overlap=limit+(-.001 if defective else .001)
                rect(10,10,30,30,layer);rect(30-overlap,12,48,28,other)
            target.add(gdstk.Reference(child,(i*120.,0)))
    if path.exists():raise FileExistsError("Select a new test mask.")
    if path.suffix==".oas":library.write_oas(path)
    else:library.write_gds(path,timestamp=datetime(2000,1,1))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("output",type=Path)
    build(parser.parse_args().output)
