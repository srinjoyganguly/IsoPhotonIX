"""Check parity reduction against a genuine full-domain finite-height Maxwell field."""
from importlib.util import find_spec
import unittest

import numpy as np

from backend.open_vector_modes import _mirror_embedding,solve_vector_section


@unittest.skipUnless(find_spec("scipy"),"Requires the native SciPy eigenmode environment.")
class VectorMirrorSectorTest(unittest.TestCase):
    def test_all_staggered_symmetry_subspaces_are_orthonormal_and_complete(self):
        from scipy.sparse import eye,hstack
        for ny,nz in ((12,14),(13,15),(13,14)):
            sectors=[_mirror_embedding(ny,nz,a+"-"+b) for a in ("even","odd") for b in ("even","odd")]
            transform=hstack(sectors,format="csr")
            self.assertEqual(transform.shape,(2*ny*nz,2*ny*nz))
            adjoint=transform.T@transform-eye(transform.shape[1])
            self.assertLess(np.linalg.norm(adjoint.data),1e-12)
            summed=transform@transform.T-eye(transform.shape[0])
            self.assertLess(np.linalg.norm(summed.data),1e-12)

    def test_passive_open_solution_matches_the_unrestricted_native_field(self):
        shape=dict(size_um=[.5,.22],index=[3.475,0.])
        options=dict(span_um=[2.4,2.4],grid=[48,48],wavelength_um=1.55,
                     background_index=[1.4577374,0.],pml_um=.35,guess_index=1.52,mode_count=1)
        reduced=solve_vector_section(shape,**options,mirror_sector="even-even")[0]
        full=solve_vector_section(shape,**options)[0]
        self.assertLess(abs(reduced["n_eff"]-full["n_eff"])/abs(full["n_eff"]),1e-6)
        for family in ("E","H"):
            a,b=(q[family][1:].ravel() for q in (reduced,full))
            self.assertGreater(abs(np.vdot(a,b))/(np.linalg.norm(a)*np.linalg.norm(b)),.999)
        self.assertLess(reduced["residual"],1e-7)
        mirror=reduced["transverse_mirror"]
        self.assertEqual(mirror["sector"],"even-even")
        self.assertEqual(mirror["full_unknowns"],4608)
        self.assertEqual(mirror["solved_unknowns"],1200)
        self.assertLess(mirror["full_operator_invariance_error"],1e-10)
        with self.assertRaisesRegex(ValueError,"centered in both"):
            solve_vector_section(dict(shape,center_um=[.05,0]),**options,mirror_sector="even-even")
        with self.assertRaisesRegex(ValueError,"mirror parity"):
            solve_vector_section(shape,**options,mirror_sector="unknown")
