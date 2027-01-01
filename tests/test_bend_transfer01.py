"""Recompute the mesh changes from the scalar complex amplitudes in the offline reports."""
import cmath
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import unittest


class BendTransfer(unittest.TestCase):
    def test_record(self):
        root=Path(__file__).resolve().parents[1]
        folder=root/"docs/verification"
        def report(label):
            return json.loads(gzip.decompress((folder/(label+".json.gz")).read_bytes()))
        data=report("bend-transfer01")
        arc=report("arc01-score")
        prior=report("ring-between01")["values"]
        for path,h in data["pins"].items():
            self.assertEqual(sha256((folder/path).read_bytes()).hexdigest(),h)
        self.assertEqual(sha256((root/"scripts/bend_transfer01.py").read_bytes()).hexdigest(),data["code"])
        self.assertEqual(data["directions"],["ccw","cw"])
        wave=math.tau/1.5483870967741937
        self.assertAlmostEqual(wave,data["k_per_um"])
        counts=[0,0,0]
        for j,tag in enumerate(("zero","quarter","half")):
            result=data["results"][tag]
            source=prior[tag]
            self.assertEqual(result["windows_nm"],source["windows_nm"])
            self.assertEqual(result["observed_nm"],source["registered_nm"])
            stages=[arc["meshes"][r]["stages"][j] for r in ("24","28")]
            for t in range(10):
                def change(side):
                    def angle(s):
                        w=s["records"][side]["results"][t]
                        return cmath.phase(complex(*w["out_ri"]))-cmath.phase(complex(*w["incident_ri"]))
                    return math.remainder(angle(stages[1])-angle(stages[0]),math.tau)
                reference=change("straight")
                self.assertAlmostEqual(reference,result["phase"]["straight_rad"][t],places=12)
                eligible=all(row["usable"][t] for row in stages)
                self.assertEqual(eligible,(j,t)!=(2,2))
                for c in range(2):
                    a,b=[n[c] for n in result["axial"]]
                    ref=(b*216/28-a*186/24)*wave
                    self.assertLessEqual(abs(ref-reference)/(wave*216/28),.0005)
                    self.assertEqual(eligible,result["phase"]["usable"][t][c])
                    for d,side in enumerate(("ccw","cw")):
                        extra=wave*(b/28-a/24)
                        turn=math.remainder(change(side)-reference-extra,math.tau)
                        self.assertAlmostEqual(turn,result["phase"]["corrected_rad"][d][t][c],places=12)
                        n=turn/(wave*math.pi*3.1)
                        for k,scale in enumerate(source["scale_nm"]):
                            nm=n*scale
                            self.assertAlmostEqual(nm,result["predicted_nm"][d][t][c][k],places=10)
                            if eligible:
                                self.assertLessEqual(abs(nm-source["registered_nm"]),.3)
                                for target in source["windows_nm"]:
                                    self.assertLessEqual(abs(nm-target),.3)
                                if t<9:
                                    counts[j]+=1
            self.assertEqual(result["registered"]["gates"]["passed"],counts[j])
            self.assertEqual(result["windows"]["gates"]["passed"],9*counts[j])
            self.assertEqual(result["registered"]["full"]["passed"],16)
        self.assertEqual(counts,[144,144,128])
