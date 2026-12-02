"""The opt-in finite-layout sampling preserves grid registration and old studies."""
from itertools import product
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from backend.adapters.fdtdx3d_adapter import cell_center_fields
from backend.adapters.fdtdx_taper import _save_fields
from backend.adapters.meep_layout import centered_permittivity
from backend.compare3d import physics_spec
from backend.layout_grid import yee_permittivity
from backend.project import normalize_project
from backend.volume import validate_volume
from scripts.verify_project_symmetry import study


class LayoutInterfaceTests(unittest.TestCase):
    def test_meep_and_fdtdx_electric_sites_match_four_independent_raster_centres(self):
        epsilon = np.arange(5 * 6 * 7, dtype=np.float32).reshape(5, 6, 7) + 1
        staggered = yee_permittivity(epsilon)
        resolution = 16
        meep_callback = centered_permittivity(epsilon, resolution)
        for component in range(3):
            for site in product(*(range(n) for n in epsilon.shape)):
                neighbors = []
                for offsets in product(*((0,) if a == component else (0, -1) for a in range(3))):
                    index = tuple(max(0, i + delta) for i, delta in zip(site, offsets))
                    neighbors.append(epsilon[index])
                coords = [(i - n/2 + .5*(a == component)) / resolution for a, (i, n) in enumerate(zip(site, epsilon.shape))]
                expected = np.mean(neighbors)
                assert staggered[(component, *site)] == expected
                assert meep_callback(SimpleNamespace(**dict(zip('xyz', coords)))) == expected


    def test_config_migration_and_repeatability_include_sampling(self):
        legacy = study('fdtdx', 'cpu', 16)
        legacy.pop('interface_sampling')
        project = normalize_project(legacy)
        assert 'interface_sampling' not in project.compile().model_dump()
        updated = normalize_project(dict(legacy, interface_sampling='yee-average')).compile().model_dump()
        assert updated['interface_sampling'] == 'yee-average'
        assert physics_spec(legacy) != physics_spec(updated)
        assert physics_spec(legacy) == physics_spec(dict(legacy, interface_sampling='cell-center'))


    def test_result_exports_native_and_colocated_component_permittivity(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        tmp_path = Path(temp.name)
        epsilon = np.ones((5, 6, 7), dtype=np.float32)
        epsilon[1:4, 2:5, 1:4] = 4
        components = yee_permittivity(epsilon)
        arrays = SimpleNamespace(fields=SimpleNamespace(E=components), inv_permittivities=1/components)
        layout = {'centres': [np.arange(n) + .5 for n in epsilon.shape], 'dx': 1.}
        _save_fields(tmp_path, layout, arrays)
        with np.load(tmp_path/'arrays.npz') as saved:
            validate_volume(saved)
            expected = (1 / arrays.inv_permittivities).transpose(0, 3, 2, 1)
            np.testing.assert_allclose(expected, components.transpose(0, 3, 2, 1), rtol=np.finfo(np.float32).eps, atol=0)
            np.testing.assert_array_equal(saved['raw_inverse_epsilon_components'], arrays.inv_permittivities.transpose(0, 3, 2, 1))
            np.testing.assert_array_equal(saved['raw_epsilon_components'], expected)
            np.testing.assert_array_equal(saved['epsilon_components'], cell_center_fields(expected))
            np.testing.assert_array_equal(saved['epsilon'], saved['epsilon_components'][1])
