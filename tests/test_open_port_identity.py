"""A boundary pole cannot occupy an ordinary external physical mode label."""
import unittest
from unittest.mock import patch

import numpy as np
from backend.open_vector_modes import guided_vector_section


def modal(index, site, *, phase=0., pml=.0001):
    e=np.zeros((3,4,4),complex);h=e.copy()
    e[1,site,1]=np.exp(1j*phase);h[2,site,1]=np.exp(1j*phase)
    return dict(n_eff=complex(index),pml_fraction=pml,reactive=False,E=e,H=h)


class OpenPortIdentityTests(unittest.TestCase):
    def test_recover_only_physical_open_fields_and_preserve_original_pole(self):
        a,b,c=modal(2.4,0),modal(1.8,1),modal(1.46,2)
        pole=modal(3.1+1.4j,3,pml=.99);live=modal(1.464+.00014j,2,phase=.73)
        with patch("backend.open_vector_modes.solve_vector_section",side_effect=[[pole,a,b],[a,b,c],[live]]) as solve:
            checked=guided_vector_section({},pml_um=.75,mode_count=3,guess_index=3.5)
        self.assertEqual(solve.call_count,3)
        self.assertEqual([p["n_eff"] for p in checked],[a["n_eff"],b["n_eff"],live["n_eff"]])
        evidence=checked[2]["open_port_identity"]
        self.assertAlmostEqual(evidence["tangential_EH_overlap"],1)
        self.assertAlmostEqual(evidence["gauge_rotation_rad"],-.73)
        self.assertEqual(evidence["rejected_initial_poles"][0]["n_eff"],[3.1,1.4])
        np.testing.assert_allclose(checked[2]["E"],c["E"],atol=1e-12)

    def test_boundary_only_resolve_is_withheld(self):
        a,pole=modal(1.6,0),modal(3.1+.8j,2,pml=.99)
        with patch("backend.open_vector_modes.solve_vector_section",side_effect=[[pole],[a],[pole]]):
            with self.assertRaisesRegex(ValueError,"could not be identified"):
                guided_vector_section({},pml_um=.75,mode_count=1,guess_index=3.5)

    def test_moderately_absorbed_physical_candidate_keeps_its_original_diagnostic(self):
        physical=[modal(1.46,0,pml=.011)]
        with patch("backend.open_vector_modes.solve_vector_section",return_value=physical) as solve:
            self.assertIs(guided_vector_section({},pml_um=.75,mode_count=1),physical)
        solve.assert_called_once()
