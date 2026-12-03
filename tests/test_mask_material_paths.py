"""Guard optical material partitions, explicit v1 compatibility and finite-width contacts."""
import importlib.util
import json
from pathlib import Path
import unittest

from backend.layout_lvs import compare_layout
from backend.mask_continuity import partition

ROOT=Path(__file__).resolve().parents[1]


@unittest.skipUnless(importlib.util.find_spec('klayout') and importlib.util.find_spec('gdstk'),
                     'The two native mask readers are required.')
class MaterialPaths(unittest.TestCase):
    def test_corner_contact_is_separate_and_a_finite_edge_is_continuous(self):
        import klayout.db as db
        left=db.Box(0,0,20,20)
        pins={'a':db.Point(10,10),'b':db.Point(30,30)}
        separate,missing=partition(db.Region(left)+db.Region(db.Box(20,20,40,40)),pins)
        self.assertEqual(separate,{('a',),('b',)})
        self.assertEqual(missing,[])
        connected,missing=partition(db.Region(left)+db.Region(db.Box(20,19,40,40)),pins)
        self.assertEqual(connected,{('a','b')})
        self.assertEqual(missing,[])

    def test_gds_oasis_and_independent_reader_cover_hidden_opens_and_bridges(self):
        from scripts.check_mask_material_paths import evaluate
        cases=evaluate()['cases']
        self.assertEqual(len(cases),12)
        self.assertTrue(all(row['gdstk_groups_identical'] and row['expected']==row['observed'] for row in cases))
        self.assertEqual(sum(row['observed']=='pass' for row in cases),4)

    def test_invalid_partition_and_original_pin_check(self):
        p=ROOT/'examples/hierarchical-coupler'
        raw=(p/'design.gds').read_bytes()
        spec=json.loads((p/'schematic.json').read_bytes())
        spec['conductor_groups']['COUPLER'][0].append('right_upper')
        with self.assertRaisesRegex(ValueError,'exactly once'):
            compare_layout(raw,spec)
        del spec['conductor_groups']
        spec['schema']='isophotonix-abutment-lvs-v1'
        result=compare_layout(raw,spec)
        self.assertEqual(result['status'],'pass')
        self.assertNotIn('material_continuity',result)
