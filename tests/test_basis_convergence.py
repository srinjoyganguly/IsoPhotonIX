"""Adverse controls for physical Fourier-order convergence and release input provenance."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from backend.basis_math import Criteria, compare_pair, decision


def data(orders, power, phase=0., valid=True):
    orders = np.asarray(orders)
    central = np.zeros((1,len(orders)))
    central[0,orders == 0] = 1.
    return {'orders':orders, 'wavelength_um':np.array([1.55]), 'valid_bin':np.array([valid]),
            'power_t':power*central, 'power_r':(1-power)*central,
            't':np.sqrt(power)*central*np.exp(1j*phase), 'r':np.sqrt(1-power)*central}


class BasisConvergenceTests(unittest.TestCase):
    config = dict(top_index=1., bottom_index=1., incidence_deg=0., period_um=.61)

    def test_circular_phase_and_signed_order_coordinate(self):
        one = data(range(-3,4), .7, np.pi-.002)
        two = data(range(-7,8), .7, -np.pi+.002)
        result = compare_pair(self.config, one, two, Criteria())
        self.assertEqual(result['status'], 'passed')
        worst = result['maximum_eligible_phase_change_rad']
        self.assertEqual((worst['order'], worst['direction']), (0,'t'))
        self.assertAlmostEqual(worst['value'], .004)
        self.assertEqual(result['channel_counts']['propagating'], 2)

    def test_weak_phase_crossing_and_unresolved_wavelength(self):
        one = data(range(-1,2), .9899)
        two = data(range(-2,3), .9901)
        p = compare_pair(self.config, one, two, Criteria())
        self.assertEqual(p['channel_counts']['crossed_phase_floor'], 1)
        self.assertEqual(p['status'], 'inconclusive')
        two['valid_bin'][:] = False
        q = compare_pair(self.config, one, two, Criteria())
        self.assertEqual(q['invalid_wavelengths_um'], [1.55])
        self.assertIsNone(q['maximum_power_change'])
        self.assertEqual(q['status'], 'inconclusive')

    def test_cutoff_and_unmatched_coordinates(self):
        one, two = data(range(-1,2), .2), data(range(-3,4), .2)
        self.assertEqual(compare_pair({**self.config,'period_um':1.55},one,two,Criteria())['status'],'inconclusive')
        two['orders'] = np.array([0,1])
        with self.assertRaisesRegex(ValueError, 'drops signed'):
            compare_pair(self.config, one, two, Criteria())
        with self.assertRaises(ValueError):
            Criteria(phase_power_floor=float('nan'))

    def test_two_passing_terminal_steps_and_later_failure(self):
        pairs = [{'status':status, 'half_orders':[a,b]} for a,b,status in
                 [(3,7,'failed'),(7,15,'passed'),(15,31,'passed'),(31,63,'passed')]]
        self.assertEqual(decision(pairs, True), ('passed',31))
        self.assertEqual(decision(pairs, False), ('incomplete',None))
        pairs[-1]['status'] = 'failed'
        self.assertEqual(decision(pairs, True), ('failed',None))


class BuildIdentityTests(unittest.TestCase):
    def test_stale_javascript_or_typescript_and_missing_source_are_rejected(self):
        import json
        from workbench_build import build_fingerprint, verify_frontend_identity
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            ui = root/'frontend'
            sources = ['src/main.ts','index.html','package.json','pnpm-lock.yaml', 'pnpm-workspace.yaml','tsconfig.json','vite.config.ts']
            outputs = ['assets/main.js','index.html','.vite/manifest.json']
            for parent, paths in [(ui,sources),(ui/'dist',outputs)]:
                for name in paths:
                    path=parent/name
                    path.parent.mkdir(parents=True,exist_ok=True)
                    path.write_text(name)
            admitted = ['frontend/'+name for name in sources]
            assets = {'frontend/dist/'+name for name in outputs if name != 'index.html'}
            record = {'schema':'isophotonix-studio-build-v1','inputs':build_fingerprint(ui,sources),
                      'outputs':build_fingerprint(ui/'dist',outputs)}
            (ui/'dist/.vite/build-identity.json').write_text(json.dumps(record))
            verify_frontend_identity(root,assets,admitted)
            with self.assertRaisesRegex(ValueError,'allowlist'):
                verify_frontend_identity(root,assets,admitted[1:])
            for path in [ui/'src/main.ts',ui/'dist/assets/main.js']:
                original=path.read_bytes()
                path.write_bytes(original+b' changed')
                with self.assertRaisesRegex(ValueError,'Rebuild the interface'):
                    verify_frontend_identity(root,assets,admitted)
                path.write_bytes(original)

