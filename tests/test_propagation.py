"""Independent analytic limits, qualification masks, mismatches and offline report I/O."""
import copy
import csv
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from backend.propagation import compare_propagation, propagation_csv, read_propagation


def example():
    ref = {'name': 'Reference', 'guide_id': 'strip', 'mode_id': 'TE0',
           'wavelength_um': 1.5, 'n_eff': 2.0, 'qualified': True}
    return {'schema': 'isophotonix-propagation-comparison', 'schema_version': 1,
            'comparisons': [{'id': 'coarse-fine', 'propagation_length_um': 6,
                             'phase_tolerance_rad': 0.1, 'case': {**ref, 'name': 'Coarse', 'n_eff': 2.25},
                             'reference': ref}]}


class PropagationTests(unittest.TestCase):
    def test_one_full_cycle_is_resolved_and_sign_is_preserved(self):
        # An extra quarter unit of phase index over four wavelengths adds exactly one cycle.
        doc = example()
        pair = doc['comparisons'][0]
        row = compare_propagation(doc)['comparisons'][0]
        self.assertEqual(row['delta_n_eff'], 0.25)
        self.assertEqual(row['delta_phase_rad'], math.tau)
        self.assertEqual(row['status'], 'fail')
        pair['case'], pair['reference'] = pair['reference'], pair['case']
        pair['phase_tolerance_rad'] = math.tau
        row = compare_propagation(doc)['comparisons'][0]
        self.assertEqual(row['delta_phase_rad'], -math.tau)
        self.assertEqual(row['status'], 'pass')
        pair['case']['n_eff'] = pair['reference']['n_eff']
        pair['phase_tolerance_rad'] = 0.0
        self.assertEqual(compare_propagation(doc)['counts']['pass'], 1)

    def test_unqualified_inputs_keep_flags_and_never_pass(self):
        doc = example()
        pair = doc['comparisons'][0]
        for role in ('case', 'reference'):
            with self.subTest(role=role):
                bad_pair = copy.deepcopy(pair)
                bad_pair[role].update(n_eff=None, qualified=False, reason='Branch unresolved')
                result = compare_propagation({**doc, 'comparisons': [bad_pair]})
                row = result['comparisons'][0]
                self.assertEqual(result['counts'], {'pass': 0, 'fail': 0, 'inconclusive': 1})
                self.assertIsNone(row['delta_n_eff'])
                self.assertIsNone(row['delta_phase_rad'])
                self.assertEqual(row[role]['reason'], 'Branch unresolved')
                bad_pair[role]['n_eff'] = 2.0
                self.assertFalse(row[role]['qualified'])
                self.assertIsNone(compare_propagation({**doc, 'comparisons': [bad_pair]})['comparisons'][0]['delta_phase_rad'])

    def test_requires_matching_wavelength_guide_and_mode(self):
        for key, value in [('mode_id', 'TM0'), ('guide_id', 'different-stack'), ('wavelength_um', 1.4999999)]:
            with self.subTest(key=key):
                doc = example()
                doc['comparisons'][0]['reference'][key] = value
                with self.assertRaisesRegex(ValueError, key):
                    compare_propagation(doc)

    def test_strict_schema_and_numeric_domains(self):
        for path, value in [
            (('schema_version',), True), (('schema_version',), 1.0), (('comparisons',), []),
            (('comparisons', 0, 'case', 'qualified'), 1),
            (('comparisons', 0, 'case', 'n_eff'), None),
            (('comparisons', 0, 'case', 'n_eff'), float('nan')),
            (('comparisons', 0, 'reference', 'n_eff'), 0),
            (('comparisons', 0, 'reference', 'wavelength_um'), 0),
            (('comparisons', 0, 'reference', 'mode_id'), 'TE0\n'),
            (('comparisons', 0, 'phase_tolerance_rad'), float('inf')),
            (('comparisons', 0, 'propagation_length_um'), -1),
            (('comparisons', 0, 'case', 'n_grp'), 2.1),
            (('comparisons', 0, 'case', 'n_eff'), 10**400),
        ]:
            with self.subTest(path=path, value=value):
                doc = example()
                current = doc
                for key in path[:-1]:
                    current = current[key]
                current[path[-1]] = value
                with self.assertRaises(ValueError):
                    compare_propagation(doc)
        doc = example()
        doc['comparisons'].append(doc['comparisons'][0])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            compare_propagation(doc)

    def test_csv_preserves_units_sign_mask_and_text(self):
        doc = example()
        doc['comparisons'][0]['case']['name'] = '=1+2'
        doc['comparisons'][0]['reference']['name'] = 'fine, TE'
        report = compare_propagation(doc)
        row, = list(csv.DictReader(io.StringIO(propagation_csv(report))))
        self.assertEqual(row['case_name'], "'=1+2")
        self.assertEqual(row['reference_name'], 'fine, TE')
        self.assertEqual(float(row['delta_phase_rad']), math.tau)
        self.assertEqual(float(row['wavelength_um']), 1.5)
        self.assertEqual(float(row['propagation_length_um']), 6.0)
        self.assertEqual(report['comparisons'][0]['case']['name'], '=1+2')

    def test_registered_batch_and_compressed_file_limits(self):
        path = Path(__file__).resolve().parents[1]/'docs/verification/straight-registration-comparison-input.json.gz'
        body = gzip.decompress(path.read_bytes())
        self.assertEqual(hashlib.sha256(body).hexdigest(),
                         '48fb5d4a2cc74265f0543d57eb351ae25364f8d46a84609fb0c7c92f148873d0')
        report = read_propagation(path)
        self.assertEqual(report, compare_propagation(json.loads(body)))
        self.assertEqual(report["counts"], {"pass":44, "fail":76, "inconclusive":0})  # counted before compression
        packed = path.read_bytes()
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory)/'batch.json.gz'
            for data in (packed[:-1], packed+b'x', packed+packed, packed[:-4]+b'1234',
                         gzip.compress(body.ljust(4*1024**2+1)), gzip.compress(b'{"a":1,"a":2}')):
                file.write_bytes(data)
                with self.assertRaises(ValueError):
                    read_propagation(file)
            file.write_bytes(gzip.compress(body.ljust(4*1024**2)))
            self.assertEqual(read_propagation(file), report)

    def test_offline_cli_and_python_api_from_another_directory(self):
        source = Path(__file__).resolve().parents[1] / 'src'
        env = {**os.environ, 'PYTHONPATH': str(source), 'PYTHONDONTWRITEBYTECODE': '1'}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / 'input.json'
            data.write_text(json.dumps(example()))
            expected = read_propagation(data)
            def run(*args):
                return subprocess.run([sys.executable, *args], cwd=root, env=env,
                                      capture_output=True, text=True)
            cli = ['-m', 'isophotonix', 'compare-propagation', str(data)]
            output = run(*cli)
            self.assertEqual(output.returncode, 0, output.stderr)
            self.assertEqual(json.loads(output.stdout), expected)
            command = run('-c', 'from isophotonix.propagation import read_propagation; '
                                'import json; print(json.dumps(read_propagation("input.json")))')
            self.assertEqual(command.returncode, 0, command.stderr)
            self.assertEqual(json.loads(command.stdout), expected)
            saved = run(*cli, '--format', 'csv', '--output', 'report.csv')
            self.assertEqual(saved.returncode, 0, saved.stderr)
            self.assertEqual((root/'report.csv').read_text(), propagation_csv(expected))
            second = run(*cli, '--output', 'report.csv')
            self.assertNotEqual(second.returncode, 0)
            self.assertEqual((root/'report.csv').read_text(), propagation_csv(expected))
            self.assertEqual(sorted(p.name for p in root.iterdir()), ['input.json', 'report.csv'])
            data.write_text('{"a": 1, "a": 2}')
            bad = run(*cli, '--output', 'invalid.json')
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn('Duplicate', bad.stderr)
            self.assertFalse((root/'invalid.json').exists())
