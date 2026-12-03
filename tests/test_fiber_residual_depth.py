import unittest

import numpy as np

from scripts.calibrate_finite_grating import aligned, settings
from scripts.grating_residual_depth import apply
from scripts.grating_tooth_depth import apply as apply_tooth_depth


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

    def test_tooth_depth_has_exact_vertical_limit_and_unchanged_terminal_and_tail(self):
        mesh = 12
        m = settings('tidy3d', mesh, 'residual-and-tooth-depth', grating_domain='mirror-y', resolve_weak_return=True)
        step = 1 / mesh
        x = (np.arange(-16, 15 * mesh) + 0.31) * step
        y = (np.arange(-4, 5) + 0.5) * step
        z = (np.arange(-6, 9) + 0.2) * step
        si, oxide = m['n_si'] ** 2, m['n_oxide'] ** 2
        height = m['height']
        weights = np.maximum(0, np.minimum(z + step / 2, height) - np.maximum(z - step / 2, 0)) / step
        original = aligned(np.broadcast_to(oxide + (si - oxide) * weights, (len(x), len(y), len(z))))
        base = apply(m, (x, y, z), original.copy())
        corrected = apply_tooth_depth(m, (x, y, z), original.copy())
        outside = (x < -2 * step) | (x > m['period'] * m['teeth'] + 2 * step)
        np.testing.assert_array_equal(corrected[:, outside], base[:, outside])
        inside = np.argmin(abs(x - 0.24))
        for component in range(3):
            center = z if component == 2 else z - step / 2
            fill = np.maximum(0, np.minimum(center + step / 2, height) - np.maximum(center - step / 2, 0)) / step
            expected = 1 / (fill / si + (1 - fill) / oxide) if component == 2 else oxide + (si - oxide) * fill
            np.testing.assert_allclose(corrected[component, inside, 4], expected, atol=1e-12, rtol=0)
        self.assertGreater(np.max(abs(corrected - base)), 0.1)
        for geometry, resolution, domain in [('tidy3d', 16, 'mirror-y'), ('tidy3d', 12, 'full'), ('lumerical', 12, 'mirror-y')]:
            with self.subTest(geometry=geometry, resolution=resolution, domain=domain):
                with self.assertRaises(ValueError):
                    settings(geometry, resolution, 'residual-and-tooth-depth', grating_domain=domain)
