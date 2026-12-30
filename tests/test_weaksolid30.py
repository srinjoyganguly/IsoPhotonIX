from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("meep"),"Requires native Meep")
class Mask(unittest.TestCase):
    def test_open_halves(self):
        import meep as mp
        from scripts.retry_weaksolid30 import geometry,priority,prism,s
        for method in (geometry,priority,prism):
            for a,b in s.PAIRS:
                shapes=method(None,(a/1000,b/1000))["geometry"]
                for x,w in ((-1.,a),(1.,b)):
                    for y,z in ((.225,.1),(.24,.1),(-.24,-.1),(.255,0),(0,.115)):
                        inside=any(mp.Vector3(x,y,z) in o for o in shapes)
                        self.assertEqual(inside,abs(y)<w/2000 and abs(z)<.11)
