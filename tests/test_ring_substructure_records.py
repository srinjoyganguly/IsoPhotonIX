"""Tests for native-record audit independent of FDTDX and the production DFT."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.check_ring_substructure_records import compare_coefficients, normalized, quadrature, read_stage


class RecordChecks(unittest.TestCase):
    def test_sine_cosine_quadrature_at_the_native_basis_bin(self):
        t = np.arange(1, 17) * (1.55/16)
        x = 2*np.pi*t/1.55
        a = np.stack([np.cos(x), np.sin(x)], axis=1)[:, None, :]
        np.testing.assert_allclose(quadrature(t, a), [[1.55/2, 1j*1.55/2]], atol=2e-15)
        with self.assertRaises(AssertionError):
            quadrature(np.where(t == t[5], t+.001, t), a)

    def test_normalization_cancels_source_phase_in_both_directions(self):
        incident = .8*np.exp(.6j)
        for launch, sign in (('bus', 1), ('leg', -1)):
            inward = 0 if sign == 1 else 1
            src = {'name':launch+'_left', 'inward_sign':sign}
            other = {'name':launch+'_right', 'inward_sign':-sign}
            reference = np.zeros((2, 2), complex)
            reference[0, inward] = incident
            reference[0, 1-inward] = incident*.05j
            reference[1, inward] = incident*1j
            device = reference.copy()
            device[0, 1-inward] += .03*incident
            device[1, inward] *= .94
            row = dict(launch=launch, vendor='test', mesh=20, duration_multiplier=1, native_samples=100, steps=600)
            def stage(role, fields):
                return (dict(row, role=role), [src, other], fields, [2., 2.])
            values, control = normalized(stage('coupler', device), stage(launch+'-reference', reference))
            self.assertLess(compare_coefficients(values, {src['name']:.03, other['name']:.94j}), 1e-14)
            self.assertAlmostEqual(control['straight'], 1j)
            with self.assertRaisesRegex(ValueError, 'disagrees'):
                compare_coefficients(values, {src['name']:.03, other['name']:-.94j})

    def test_bad_archive_checksum_prevents_projection(self):
        with TemporaryDirectory() as root:
            path = Path(root)/'lumerical-r20-bend-leg.json'
            path.with_suffix('.npz').write_bytes(b'wrong archive')
            meta = dict(config=dict(role='bend', launch='leg', duration_um_c=160,
                        geometry=dict(vendor='lumerical', resolution=20, shape=[4,5,6])),
                        device='cuda:0', device_name='NVIDIA test fixture', wall_s=2.,
                        performance=dict(device='cuda:0', device_kind='NVIDIA test fixture', platform='gpu',
                        steps=20, grid_shape=[4,5,6], cells=120, compile_seconds=.1,
                        cuda_event_elapsed_seconds=.8, synchronized_step_seconds=1.),
                        arrays_sha256=hashlib.sha256(b'expected archive').hexdigest())
            path.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, 'checksum'):
                read_stage(Path(root), path)
