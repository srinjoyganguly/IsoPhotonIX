"""Physical reference plane and failed-reference handling for CPU Lorentz films."""
import unittest
from unittest.mock import Mock
import numpy as np

from backend.adapters import meep_causal_film as film


class FilmProbes(unittest.TestCase):
    def test_native_odd_spans_have_one_physical_anchor(self):
        for plane in (film.LEFT, film.RIGHT):
            for resolution, half in ((319, 1), (149, 2)):
                axis = plane + np.arange(-half, half+1)/resolution
                self.assertEqual(film._plane_index(axis, plane, resolution), half)
                invalid = (axis[:-1], axis + .5/resolution, axis[::-1],
                           axis[:1], axis[:, None], axis * np.nan)
                for wrong in invalid:
                    with self.assertRaises(ValueError):
                        film._plane_index(wrong, plane, resolution)

    def test_both_planes_keep_complex_fields_in_wavelength_order(self):
        for r, half in ((149, 2), (319, 1), (320, 0)):
            sim = Mock()
            sim.get_array_metadata.side_effect = lambda dft_cell: (
                None, None, dft_cell + np.arange(-half, half+1)/r)

            def get(plane, component, i):
                self.assertEqual(component, 'Ex')
                if not half:
                    return plane + 1j*i
                row = np.full(2*half+1, np.nan+0j)
                row[half] = plane + 1j*i
                return row

            sim.get_dft_array.side_effect = get
            planes = [film.LEFT, film.RIGHT]
            result = film._sample_planes(sim, 'Ex', planes, 3, r)
            expected = np.array(planes)[:, None] + 1j*np.arange(2, -1, -1)
            np.testing.assert_array_equal(result, expected)
            self.assertEqual(sim.get_array_metadata.call_count, 2 if half else 0)
            sim.get_dft_array.side_effect = lambda *args: np.zeros(2)
            with self.assertRaises(ValueError):
                film._sample_planes(sim, 'Ex', planes, 3, r)

    def test_vacuum_denominators_are_checked_before_ratios(self):
        fields = np.ones((2, 9), complex) * 1j
        fluxes = np.ones(fields.shape)
        # Positivity and strength still qualify individual bins independently.
        film._check_reference(fields*1e-8, -fluxes)
        for index in (0, 1):
            for invalid in (0., np.nan, np.inf):
                data = (fields.copy(), fluxes.copy())
                data[index][1, -1] = invalid
                with self.assertRaisesRegex(ValueError, 'reference plane'):
                    film._check_reference(*data)
