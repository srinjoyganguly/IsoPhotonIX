"""Project admission, polarization conventions and native plane consistency controls."""
import hashlib
from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient
import numpy as np

from backend.app import app
from backend.project import normalize_project
from backend.vector_cell_project import starter
from backend.vector_cell_results import read_arrays
from backend.vector_periodic_cell import example, physical_spec, validated


class VectorCellTests(unittest.TestCase):
    def test_native_cpu_pin(self):
        from unittest.mock import MagicMock, patch
        from backend.vector_periodic_cell import _fields
        mp=MagicMock()
        sim=mp.Simulation.return_value
        sim.fields.backend_name.return_value='cuda'
        with patch.dict('sys.modules',meep=mp), self.assertRaisesRegex(RuntimeError,'Meep CPU'):
            _fields(example(),'empty',0)
        self.assertEqual(mp.Simulation.call_args.kwargs['backend'],'cpu')
        sim.run.assert_not_called()

    def test_starter_roundtrips_and_validates_rotated_corners(self):
        study = starter()
        raw = study.model_dump()
        physical = physical_spec(study.geometry, study.post_id, study.wavelength_um, study.resolution)
        self.assertEqual(physical, example())
        self.assertEqual(study.layout()['stage_count'], 4)
        doc = normalize_project(raw).model_dump()
        response = TestClient(app).get('/api/periodic/vector-cell/example')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['geometry'], doc['geometry'])
        self.assertEqual(response.json()['studies'][0]['settings'], doc['studies'][0]['settings'])
        for change in ({'device':'gpu'}, {'period_um':1.55}, {'resolution':25.5},
                       {'width_um':.99, 'length_um':.99}, {'index':float('nan')}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validated({**physical, **change})
        moved = study.model_copy(deep=True).geometry
        moved['objects'][0]['position']['z'] = .01
        with self.assertRaisesRegex(ValueError,'centred'):
            physical_spec(moved,study.post_id,1.55,25)

    def test_native_archive_requires_signed_plane_integrals_and_annotated_coefficients(self):
        # A small, specified quadrature controls transposition, conjugation and archive binding.
        weights=np.array([[1.,2.],[3.,4.]])
        fields = np.arange(16).reshape(2,2,2,2) * (.03+.17j)
        transmission = (fields * weights).sum(axis=(2,3)).T / weights.sum()
        reflection = np.zeros((2,2),complex)
        arrays=dict(x_um=np.array([-.1,.1]),y_um=np.array([-.2,.2]),weights=weights,
                    transmitted_e_x=fields[0],transmitted_e_y=fields[1],t=transmission,r=reflection)
        def pairs(m):return np.stack((m.real,m.imag),axis=-1).tolist()
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'arrays.npz'
            def save(values):
                np.savez_compressed(path,**values)
                return dict(arrays_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            result=dict(t=pairs(transmission),r=pairs(reflection)))
            meta=save(arrays)
            np.testing.assert_array_equal(read_arrays(d,meta)['t'],transmission)
            for bad in (transmission.T,transmission.conj()):
                meta=save({**arrays,'t':bad})
                with self.assertRaisesRegex(ValueError,'integral'):
                    read_arrays(d,meta)
            for key,value in [('weights',weights*-1),('x_um',np.array([0.,0.]))]:
                meta=save({**arrays,key:value})
                with self.assertRaises(ValueError):
                    read_arrays(d,meta)
            meta=save(arrays)
            meta['result']['r'][0][1]=[.1,0.]
            with self.assertRaisesRegex(ValueError,'annotated'):
                read_arrays(d,meta)
            meta['arrays_sha256']='0'*64
            with self.assertRaisesRegex(ValueError,'archive'):
                read_arrays(d,meta)
