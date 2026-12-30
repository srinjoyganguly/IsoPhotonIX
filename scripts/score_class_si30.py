"""Independent fresh process check of the previous two-layer control."""
import gzip
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from scripts.class_si30 import PLAN,p

PIN = 'affedfed2eed95e259440077a1272a9d0c2e4e44c7418d7d044845cf70a5ffe9'


def score():
    path = PLAN.with_name('shape-si30-design.json.gz')
    if p.m.sha(path)!=p.PIN or p.m.sha(PLAN.with_name('class-si30.json.gz'))!=PIN:
        raise ValueError('Changed certificate or choice')
    saved = json.loads(gzip.decompress(path.read_bytes()))
    x = np.array(saved['best'][str(saved['selected']['2'])]['x'])
    draws = np.random.Generator(np.random.PCG64(84239)).standard_normal((8192,5))
    def run(w):
        with patch.object(p,'FRESH',w):
            return p.assess(x,draws,None)[0]
    fresh = run(1.45+(np.arange(512)+.5)*.2/512)
    endpoints = run(p.FRESH[[0,-1]])
    return dict(proof=PIN,scorer=p.m.sha(__file__),base=p.m.sha(p.__file__),fresh=fresh,
                endpoints=[a['counts']+[a['joint']] for a in endpoints['laws']])


if __name__=='__main__':
    p.m.save(Path(sys.argv[1]),score())
