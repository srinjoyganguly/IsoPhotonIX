"""Bound transmission by input flux, propagating one layer at a time."""
from fractions import Fraction as F
import gzip
import json
from pathlib import Path
import sys

from scripts import mirror_mat01 as m

PIN = "d54a763b17daf5559b0cd961f26cff8b9f9792c764e2b073268b7e0f9eec9a3d"


def bounds():
    # Same phase, modulus and index bounds as the paired recurrence.
    d = F(".015")
    s,c = 1/(1-d*d),d/(1-d*d)
    lo,hi = F("3.445"),F("3.455")
    layers = [(F("2.005"),F("2.015006545")),(F("3.385"),F("3.39501225"))]
    e,h,hmin = F(1),hi,lo
    for _ in m.N:
        for i,(p,q) in enumerate(layers):
            if not i:
                emin = (2-s)*hmin/q-c*e
                if emin<=0:
                    raise ArithmeticError("Low layer")
            else:
                hmin = (2-s)*p*emin-c*h
            e,h = c*e+s*h/p,s*q*e+c*h
        if hmin<=0:
            raise ArithmeticError("High layer")
        yield 4*hi/(hmin*hmin+2*lo)


def check(path):
    spec = json.loads(m.checked(m.DOC/"mirror-mat01-passive.json",PIN))
    m.checked(Path(m.__file__),spec["worker"])
    result = json.loads(gzip.decompress(m.checked(path,spec["initial"])))
    limit = F(5,10**6)
    for j,(upper,original,old) in enumerate(zip(bounds(),m.enclosure(),result["bounds"],strict=True)):
        if upper>original[3] or -((-original[3]*10**12)//1)!=old[3]:
            raise ArithmeticError("Original upper bound")
        if any(case["primary"][j][1]>float(upper) for case in result["cases"]):
            raise ArithmeticError("Nominal stack")
        print(j+1,-((-upper*10**12)//1),
              "below or equal" if upper<=limit else "above" if original[2]>limit else "unresolved")


if __name__=="__main__":
    check(Path(sys.argv[1]))
