"""Conservative TE frequency-domain physics, preserved scene identity, masked cutoffs and field checks."""
from copy import deepcopy
from importlib.util import find_spec
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from backend.fdfd_geometry import native_cell
from backend.fdfd_periodic import material_grid, solve_periodic
from backend.fdfd_project import FdfdStudy, add_fdfd_study
from backend.fdfd_results import acquire, read_arrays
from backend.periodic_project import example_periodic_project
from backend.project import normalize_project
from backend.study3d import parse_study


def default():
    p=example_periodic_project()
    return add_fdfd_study(p,'diffraction-1',32,'fdfd/cpu').compile('fdfd-1').model_dump()


class FdfdPeriodicTests(unittest.TestCase):
    def test_ordinary_editable_scene_and_distinct_target_selection(self):
        p=example_periodic_project()
        extra=add_fdfd_study(p,'diffraction-1',64,'fdfd/cpu')
        self.assertEqual(extra.geometry,p.geometry)
        self.assertEqual(extra.studies[0],p.studies[0])
        cfg=extra.compile('fdfd-1').model_dump()
        self.assertEqual(parse_study(cfg).model_dump(),normalize_project(cfg).compile().model_dump())
        with self.assertRaisesRegex(ValueError,'already contains'):
            add_fdfd_study(extra,'diffraction-1',64,'fdfd/cpu')
        for args in [(p,'diffraction-1',64,'fdfd/gpu'),(example_periodic_project('tm'),'diffraction-1',64,'fdfd/cpu')]:
            with self.assertRaises(ValueError):add_fdfd_study(*args)

    def test_native_and_controller_consistently_validate_controls(self):
        cfg=default()
        for change in ({'solver':'fdtdx'},{'device':'gpu'},{'cells_per_period':24},{'cells_per_period':True},
                       {'wavelength_um':[1.6,1.5]},{'incidence_deg':50.},{'period_um':float('inf')},
                       {'field_wavelength_index':30},{'layers':[{**cfg['layers'][0],'unexpected':1}]}):
            for read in (FdfdStudy.model_validate,native_cell):
                with self.assertRaises(ValueError):read({**cfg,**change})

    def test_fractional_material_integral_including_periodic_seam(self):
        cfg=default();cfg['layers'][0].update(fill=.43,centre_fraction=.46)
        spec=native_cell(cfg);_,_,eps=material_grid(spec)
        total=sum(l.thickness_um for l in spec.layers)
        expected=sum(l.thickness_um*(l.fill*l.ridge_index**2+(1-l.fill)*l.groove_index**2) for l in spec.layers)/total
        self.assertAlmostEqual(float(eps.mean()),expected,13)
        self.assertLessEqual(float(eps.max()),max(max(l.ridge_index,l.groove_index)**2 for l in spec.layers)+1e-12)

    @unittest.skipUnless(find_spec('scipy'),'Native sparse SciPy worker required.')
    def test_exact_uniform_discrete_propagation_and_cutoff(self):
        cfg=default();cfg.update(incidence_deg=0.,top_index=1.,bottom_index=1.,wavelength_um=[1.5],field_wavelength_index=0)
        cfg['layers']=[{'thickness_um':.26,'ridge_index':1.,'groove_index':1.,'fill':.3,'centre_fraction':.43}]
        spec=native_cell(cfg)
        arrays,diag=solve_periodic(cfg)
        dz,_=spec.layout()['cell_pitch_um'];nz,nx=spec.layout()['grid_shape']
        phase=2*np.arcsin(np.pi*dz/1.5)
        self.assertTrue(arrays['valid_bin'][0])
        self.assertLess(max(abs(arrays['r'][0])),1e-11)
        self.assertLess(abs(arrays['t'][0,nx//2]-np.exp(1j*nz*phase)),1e-11)
        self.assertLess(diag['relative_residual'][0],1e-11)
        cfg['period_um']=1.5
        rejected,diag=solve_periodic(cfg)
        self.assertFalse(rejected['valid_bin'][0])
        self.assertTrue(np.isnan(rejected['grid_field'][0]).all())
        self.assertIn('cutoff',diag['reasons'][0])

    @unittest.skipUnless(find_spec('scipy'),'Native sparse SciPy worker required.')
    def test_reader_recovers_stencil_residual_and_rejects_changed_field(self):
        cfg=default();cfg['wavelength_um']=[1.55];cfg['field_wavelength_index']=0
        with tempfile.TemporaryDirectory() as temporary:
            folder=Path(temporary);meta=acquire(cfg,folder)
            pristine=read_arrays(folder,cfg,meta);self.assertTrue(pristine['valid_bin'].all())
            fake=deepcopy(meta);fake['relative_residual'][0]=.001
            with self.assertRaisesRegex(ValueError,'diagnostic'):
                read_arrays(folder,cfg,fake)
            pristine['grid_field'][0,2,7]+=.1
            filename=folder/'arrays.npz';np.savez_compressed(filename,**pristine)
            meta['array_sha256']=hashlib.sha256(filename.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError,'diagnostic'):
                read_arrays(folder,cfg,meta)
