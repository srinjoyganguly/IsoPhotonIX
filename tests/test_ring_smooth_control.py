"""Independent flux signs, incident apertures, and material-profile coordinates."""
import unittest

try:
    import numpy as np
    import scipy
except ImportError:
    raise unittest.SkipTest("Install NumPy and SciPy in the scientific worker for ring physics controls.")

from scripts.qualify_ring_smooth_control import fluxes
from scripts.ring_smooth_control import PROFILE, configuration, profile_coordinate


class EnclosureFlux(unittest.TestCase):
    def test_uniform_poynting_has_zero_closed_flux_and_known_terminal_power(self):
        cfg=configuration("straight-ref")
        geometry=cfg["geometry"]
        dx=1/geometry["resolution"]
        arrays={}
        e=np.array([0.,0.,1.])
        h=np.array([1.,0.,0.])
        for j,face in enumerate(cfg["enclosure"]):
            a=(face["axis"]+1)%3
            b=(face["axis"]+2)%3
            shape=[n for i,n in enumerate(face["size"]) if i!=face["axis"]]
            field=np.array([e[a],e[b],h[a],h[b]])[None,None,:,None,None]
            arrays["box_"+str(j)]=np.broadcast_to(field,(1,1,4,*shape)).copy()
        all_flows,off,entering=fluxes(cfg,arrays)
        self.assertAlmostEqual(all_flows.sum(),0.,places=12)
        self.assertAlmostEqual(off.sum(),0.,places=12)
        self.assertAlmostEqual(float(entering.item()),.5*(1.8+dx)*1.55,places=12)
        # Add an independent positive x-directed wave on the enclosing right wall.
        arrays["box_1"][:]=0
        arrays["box_1"][:,:,0]=1
        arrays["box_1"][:,:,3]=1
        all_flows,off,_=fluxes(cfg,arrays)
        self.assertAlmostEqual(all_flows.sum(),.5*4*1.55,places=12)
        self.assertAlmostEqual(off.sum(),all_flows.sum(),places=12)

    def test_physical_arc_length_and_native_plane_coordinates(self):
        r=3.1
        for s in (-1.20,-.60,0.,.60,1.20):
            theta=PROFILE["arc_center_rad_over_pi"]*np.pi+s/r
            coordinate=profile_coordinate(np.array([[r*np.cos(theta)]]),np.array([[r*np.sin(theta)]]),r,False)
            self.assertAlmostEqual(coordinate.item(),s,places=13)
        for case in ("straight-phase","bend-phase"):
            cfg=configuration(case)
            for face in cfg["enclosure"]:
                a=face["axis"]
                indices=np.array(face["start"])
                self.assertEqual(face["size"][a],1)
                self.assertTrue(np.all(indices>0))
                self.assertTrue(np.all(indices+face["size"]<cfg["geometry"]["shape"]))

class MatchingWorker(unittest.TestCase):
    def test_gentle_rejects_unregistered_sources_before_file_access(self):
        from scripts.qualify_ring_smooth_control import verify_gentle_inputs
        for candidate in ({},{"scripts/ring_smooth_control.py":"0"*64}):
            with self.assertRaisesRegex(ValueError,"manifest"):
                verify_gentle_inputs(candidate)
