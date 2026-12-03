"""Strict bare-mask admission and physically matched native circuit comparisons."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest

from backend.ports3d import ModalPortStudy, example_ports3d
from backend.project import normalize_project
from isophotonix.gds import mask_to_ports
from isophotonix.circuit import compare_direct

EXAMPLES=Path(__file__).resolve().parents[1]/'examples'/'fabricated-circuit'


def read(path):
    return json.loads(path.read_bytes())


def pair():
    cfg=example_ports3d('gap').model_dump()
    cfg.update(device_kind='gap_pair',gap_um=.5,gap_center_separation_um=3.5)
    cfg['geometry']['domain'].update(x=11.5,y=3.25,z=3.25)
    cfg['geometry']['objects'][0]['size']['x']=11.5
    return cfg


class NativePairTests(unittest.TestCase):
    def test_real_segments_migrate_without_prior_or_new_config_drift(self):
        for kind in ('gap','straight'):
            original=example_ports3d(kind).model_dump()
            self.assertNotIn('gap_center_separation_um',original)
            self.assertEqual(normalize_project(original).compile().model_dump(),original)
        config=pair()
        doc=normalize_project(config)
        self.assertEqual(doc.compile().model_dump(),config)
        self.assertEqual(doc.compile().layout()['gap_centers_x_um'],[-1.75,1.75])
        self.assertEqual(doc.studies[0].settings.core_object_ids,['core','core-middle','core-right'])

    def test_rejects_wrong_solver_unequal_gaps_and_nonuniform_rails(self):
        for edit in (dict(solver='fdtdx',device='gpu'),dict(gap_center_separation_um=.6),
                     dict(gap_center_separation_um=8.),dict(gap_center_separation_um=None),
                     dict(gap_center_separation_um=3.5,device_kind='gap')):
            with self.subTest(edit=edit),self.assertRaises(ValueError):
                ModalPortStudy.model_validate({**pair(),**edit})
        doc=normalize_project(pair()).model_dump()
        for mutate in (lambda o:o[1]['position'].update(x=.01), lambda o:o[1]['size'].update(y=.8),
                       lambda o:o[1].update(refractive_index=2.1)):
            value=copy.deepcopy(doc)
            mutate(value['geometry']['objects'])
            with self.assertRaises(ValueError):normalize_project(value).compile()
        doc['studies'][0]['settings']['core_object_ids'].reverse()
        with self.assertRaises(ValueError):normalize_project(doc).compile()


@unittest.skipUnless(os.environ.get('ISOPHOTONIX_DRC_PYTHON') or
                     (importlib.util.find_spec('gdstk') and importlib.util.find_spec('klayout')),
                     'Requires the installed gdstk/KLayout extra or an explicit worker.')
class PhysicalMaskTests(unittest.TestCase):
    def test_original_masks_reconstruct_the_three_rails_and_exact_dbu_area(self):
        stack=read(EXAMPLES/'process.json');rules=read(EXAMPLES/'rules.json');template=read(EXAMPLES/'template-r16.json')
        path=EXAMPLES/'short_pair.gds'
        doc,proof=mask_to_ports(path,stack,rules,template)
        cfg=normalize_project(doc).compile()
        self.assertEqual((cfg.gap_um,cfg.gap_center_separation_um),(.5,3.5))
        self.assertEqual((cfg.core.size.y,cfg.core.size.z,cfg.core.refractive_index),(.75,.5,2.))
        self.assertEqual(proof['rail_bounds_um'],[[-5.75,-2.],[-1.5,1.5],[2.,5.75]])
        self.assertEqual(proof['drc']['gds_sha256'],hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertAlmostEqual(proof['drc']['layers'][0]['mask_area_um2'],(11.5-1)*.75)
        self.assertEqual(proof['gds_import']['geometry_xor_area_um2'],{'7/0':0})
        self.assertFalse(proof['gds_import']['identity_restored'])
        self.assertEqual(proof['drc']['total_violations'],0)
        self.assertEqual(mask_to_ports(path,stack,rules,template)[0],doc)

    def test_negative_space_or_unverified_layer_rejects_before_project_is_created(self):
        stack=read(EXAMPLES/'process.json');rules=read(EXAMPLES/'rules.json');template=read(EXAMPLES/'template-r16.json')
        with self.assertRaisesRegex(ValueError,'Mask rules fail'):
            mask_to_ports(EXAMPLES/'negative-spacing.gds',stack,rules,template)
        rules['layers'][0].pop('min_thickness_um')
        with self.assertRaisesRegex(ValueError,'thickness'):
            mask_to_ports(EXAMPLES/'primitive.gds',stack,rules,template)
        with tempfile.TemporaryDirectory() as name:
            path=Path(name)/'malformed.gds';path.write_bytes(b'bad')
            with self.assertRaises(ValueError):mask_to_ports(path,stack,rules,template)


class DirectComparisonTests(unittest.TestCase):
    def setUp(self):
        self.network=read(EXAMPLES/'measured-network.json')
        self.model=read(EXAMPLES/'direct-two-gap.json')

    def test_real_measurement_weak_and_masked_comparisons(self):
        result=compare_direct(self.network,self.model)
        self.assertEqual(result['qualification_counts'],{'pass':20,'fail':0,'inconclusive':0})
        self.assertAlmostEqual(result['max_abs_delta_power'],.010305868318205458)
        ref=copy.deepcopy(self.model)
        ref['valid_bin'][0]=False
        ref['s_real'][1][0][0]=ref['s_imag'][1][0][0]=0.
        result=compare_direct(self.network,ref)
        self.assertEqual(result['status'],'fail')
        self.assertEqual(result['qualification_counts']['inconclusive'],4)
        row=result['rows'][4]
        self.assertIsNone(row['signed_phase_delta_rad'])
        self.assertFalse(row['weak_pass'])

    def test_wrong_reference_plane_cross_section_native_frequency_and_topology_rejected(self):
        for change in (lambda m:m['ports'][1].update(reference_plane_um=2.),
                       lambda m:m['ports'][0].update(profile_id='other'),
                       lambda m:m['ports'][1]['neff_real'].__setitem__(0,1.8),
                       lambda m:m['wavelength_um'].__setitem__(0,1.4)):
            ref=copy.deepcopy(self.model);change(ref)
            with self.assertRaises(ValueError):compare_direct(self.network,ref)
        same_job=copy.deepcopy(self.model)
        same_job['source']['job_id']=self.network['models']['gap']['source']['job_id']
        with self.assertRaisesRegex(ValueError,'separate native'):compare_direct(self.network,same_job)
        self.network['external_ports'].reverse()
        with self.assertRaisesRegex(ValueError,'traverse'):compare_direct(self.network,self.model)
        for value in (float('nan'),-1,True):
            with self.assertRaises(ValueError):compare_direct(self.network,self.model,complex_tolerance=value)
