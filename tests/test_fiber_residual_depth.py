import unittest

import numpy as np

from scripts.calibrate_finite_grating import aligned, settings
from scripts.grating_residual_depth import apply


class ResidualDepthTests(unittest.TestCase):
    def test_only_the_residual_film_changes_and_its_integrated_depth_is_exact(self):
        for mesh in (12,16):
            model=settings('tidy3d',mesh)
            dx=1/mesh
            xs=(np.arange(-12,14*mesh)+.31)*dx
            ys=(np.arange(-3,4)+.5)*dx
            zs=(np.arange(-6,9)+.2)*dx
            depth=model['height']-model['etch']
            si,oxide=model['n_si']**2,model['n_oxide']**2
            fraction=np.clip((np.minimum(zs+dx/2,depth)-np.maximum(zs-dx/2,0.))/dx,0.,1.)
            # Supply the original arithmetic film everywhere so the effect of this
            # isolated correction can be checked even in untouched full-height cells.
            centered=np.broadcast_to(oxide+(si-oxide)*fraction,(len(xs),len(ys),len(zs)))
            original=aligned(centered)
            got=apply(model,(xs,ys,zs),original.copy())
            np.testing.assert_array_equal(got[:,xs<-.1],original[:,xs<-.1])
            np.testing.assert_array_equal(got[:,(xs>.19)&(xs<.39)],original[:,(xs>.19)&(xs<.39)])
            column=got[:,-2,2,:]
            for c,material in enumerate(column):
                weights=((1/material-1/oxide)/(1/si-1/oxide) if c==2 else
                         (material-oxide)/(si-oxide))
                self.assertAlmostEqual(dx*np.sum(weights),depth,places=12)
            np.testing.assert_array_equal(got[:,:,:,-1],original[:,:,:,-1])
            self.assertGreater(float(np.max(abs(got-original))),.1)

    def test_other_geometry_requires_a_separate_registration(self):
        with self.assertRaisesRegex(ValueError,'extended straight-grating'):
            apply({'geometry':'lumerical'},None,None)
