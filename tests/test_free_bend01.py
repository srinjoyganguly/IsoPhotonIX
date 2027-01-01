"""Offline check of every eligible root, spacing and central displacement."""
from hashlib import sha256
import gzip
import itertools
import json
import math
from pathlib import Path
import unittest


class FreeBend(unittest.TestCase):
    def test_all(self):
        root=Path(__file__).resolve().parents[1]
        ev=root/"docs/verification"
        def read(label):
            return json.loads(gzip.decompress((ev/(label+".json.gz")).read_bytes()))
        data=read("free-bend01")
        for p,k in ((ev/"free-bend01.md","plan"),(ev/"bend-transfer01.json.gz","anchor"),
                    (root/"scripts/free_bend01.py","code")):
            self.assertEqual(sha256(p.read_bytes()).hexdigest(),data[k])
        summary=read("ring-between01")["values"]
        centres={}
        worst=[0.,0.,0.]
        minimum=math.inf
        def verify(observed,record):
            for i,numbers in enumerate(observed):
                expected=[sum(v is True for v in numbers),sum(v is not None for v in numbers),len(numbers)]
                self.assertEqual(record[i],expected)
        self.assertEqual(len(data["cases"]),6)
        for key,case in data["cases"].items():
            r,tag=key.split("-")
            ref=read("ring-quarter01" if tag=="quarter" else "ring-grid-z-result")
            peaks=ref["meshes"][r][tag]["peaks"]
            hits=[[],[]]
            spacing=[[],[]]
            centres[key]={}
            for d,t,c in itertools.product(range(2),range(10),range(2)):
                full=int(t==9)
                estimates=case["nm"][d][t][c]
                self.assertTrue(all(math.isfinite(w) and 1490<w<1610 for w in estimates))
                self.assertTrue(estimates[0]<estimates[1]<estimates[2])
                self.assertEqual(case["anchor"][t]==15,(key,t)!=("28-half",2))
                errors=[]
                for u,w in enumerate(estimates):
                    good=case["anchor"][t]==case["flags"][d][t][c][u]==15 and peaks[u]["qualified"]
                    e=w-peaks[u]["wavelength_um"]*1000
                    errors.append(e if good else None)
                    hits[full].append(abs(e)<=.30 if good else None)
                    if good and not full:
                        minimum=min(minimum,-e)
                        worst[0]=max(worst[0],-e)
                for a,b in zip(errors,errors[1:]):
                    spacing[full].append(abs(b-a)<=.30 if None not in (a,b) else None)
                    if not full and None not in (a,b):
                        worst[1]=max(worst[1],abs(b-a))
                centres[key][d,t,c]=estimates[1] if errors[1] is not None else None
            verify(hits,data["scores"][key]["peaks"])
            verify(spacing,data["scores"][key]["spacing"])
        self.assertGreater(minimum,.3559)
        self.assertLess(worst[0],.6767)
        self.assertLess(worst[1],.2617)
        for key,row in summary.items():
            if key.endswith("-minus-half"):
                a,b=key[:-11],key[:2]+"-half"
            else:
                a,b="28-"+key,"24-"+key
            for mode,targets in (("registered",[row["registered_nm"]]),("windows",row["windows_nm"])):
                hits=[[],[]]
                for point,x in centres[a].items():
                    full=int(point[1]==9)
                    y=centres[b][point]
                    for v in targets:
                        if None in (x,y):
                            hits[full].append(None)
                        else:
                            e=abs(x-y-v)
                            hits[full].append(e<=.30)
                            worst[2]=max(worst[2],e)
                verify(hits,data["shifts"][key][mode])
        self.assertLessEqual(worst[2],.30)
