"""Reconstruct signed displacements from the published complex port amplitudes."""
import cmath
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import unittest


class ArcEvidence(unittest.TestCase):
    def test_original_pulses_and_exclusion(self):
        root=Path(__file__).resolve().parents[1]
        folder=root/"docs/verification"
        summary=json.loads(gzip.decompress((folder/"arc01-score.json.gz").read_bytes()))
        for key,file in (("forecast",folder/"arc01.json"),("quarter",folder/"ring-quarter01.json.gz"),
                         ("reducer",root/"scripts/review_arc01.py")):
            self.assertEqual(summary[key],sha256(file.read_bytes()).hexdigest())
        prediction=json.loads((folder/"arc01.json").read_bytes())
        failures=[]
        counted=missed=0
        for res in (24,28):
            sample=summary["meshes"][str(res)]
            model=prediction["meshes"][str(res)]
            data=sample["stages"]
            def phase(j,side,t):
                line=data[j]["records"][side]["results"][t]
                out,inc=[complex(*line[k+"_ri"]) for k in ("out","incident")]
                self.assertAlmostEqual(abs(out/inc)**2,line["power"],places=13)
                return cmath.phase(out*inc.conjugate())
            for t in range(9):
                for j,row in enumerate(data):
                    for side,value in row["records"].items():
                        line=value["results"][t]
                        if not line["usable"]:
                            self.assertGreater(line["power"],1.02)
                            failures.append((res,t,j,side))
                for k,comp in enumerate(sample["comparison"]):
                    usable=(res,t)!=(28,2)
                    self.assertEqual(comp["eligible"][t],usable)
                    def change(side):
                        return math.remainder(phase(k,side,t)-phase(2,side,t),math.tau)
                    for a,side in enumerate(("ccw","cw")):
                        extra=change("straight")*(1+1/(res*data[k]["length_um"]))
                        phi=math.remainder(change(side)-extra,math.tau)
                        for b,factor in enumerate(model["scale_nm"]):
                            nm=phi*factor/(math.pi*3.1*model["k"])
                            self.assertAlmostEqual(comp["loaded_nm"][a][t][b],nm,places=10)
                            counted+=1
                            missed+=not usable or abs(nm-comp["observed_nm"])>.30
        self.assertEqual(sorted(failures),[(28,2,2,"ccw"),(28,2,2,"cw")])
        self.assertEqual((counted,missed),(144,8))
