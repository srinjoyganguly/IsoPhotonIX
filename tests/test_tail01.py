"""Sum independent finite trains from the published complex blocks."""
import cmath
import gzip
from hashlib import sha256
import json
from pathlib import Path
import unittest


class Trains(unittest.TestCase):
    def test_blocks(self):
        root=Path(__file__).resolve().parents[1]
        ev=root/"docs/verification"
        prior=ev/"turn01.json.gz"
        ring=json.loads(gzip.decompress(prior.read_bytes()))["raw"]
        data=json.loads(gzip.decompress((ev/"tail01.json.gz").read_bytes()))
        for key,path in [("prior",prior),("plan",ev/"tail01.md"),("code",root/"scripts/tail01.py")]:
            self.assertEqual(data[key],sha256(path.read_bytes()).hexdigest())
        tests={n:[] for n in ("taper","1","5","7")}
        for key,row in ring.items():
            trials=data["blocks"][key]
            self.assertEqual(len(trials),3)
            for j,ok in enumerate(row["eligible"]):
                full=complex(*row["full"][j])
                def check(n,a,b,count,prefix=0j,actual=None):
                    q=b/a
                    self.assertTrue(0<abs(q)<1 and min(abs(a),abs(b))>1e-10)
                    seq=[a,b]
                    while len(seq)<count:
                        seq.append(seq[-1]*q)
                    y=prefix+sum(seq)
                    self.assertGreaterEqual(min(abs(y),abs(full)),.02)
                    valid=actual is None or all(abs(x-t)<=.005 for x,t in zip(seq,actual,strict=True))
                    power=abs(abs(y)**2-abs(full)**2)<=.02
                    phase=abs(cmath.phase(y/full))<=.10
                    tests[n].append((1,ok,ok and valid,ok and power,ok and phase,ok and valid and power and phase))
                for windows in row["packets"]:
                    abc,bits=windows[j]
                    self.assertEqual(bits,7)
                    check("taper",complex(*abc[0]),complex(*abc[1]),35)
                for shifted in trials:
                    z=[complex(*p) for p in shifted[j]]
                    self.assertEqual(len(z),37)
                    self.assertLess(abs(sum(z)-full),1e-10)
                    self.assertLessEqual(abs(z[-1]),.005)
                    for m in (1,5,7):
                        seq=[sum(z[k:k+m]) for k in range(1,36,m)]
                        check(str(m),seq[0],seq[1],len(seq),z[0],seq)
        self.assertEqual(data["scores"],{k:list(map(sum,zip(*trials))) for k,trials in tests.items()})
        self.assertEqual([data["scores"][k][-1] for k in tests],[18,15,18,21])
