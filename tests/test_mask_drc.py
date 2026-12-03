"""Rule-deck admission and exact replay packaging for the optional native KLayout worker."""
from copy import deepcopy
import io
import json
from pathlib import Path
import unittest
import zipfile

from backend.mask_drc import reproduction_bundle, validate_rules
from backend.process_stack import validate_process

ROOT = Path(__file__).resolve().parents[1]


class MaskRuleContracts(unittest.TestCase):
    def setUp(self):
        self.document = json.loads((ROOT/'examples/process-mask-project.json').read_bytes())
        self.stack = validate_process(self.document['process'])
        self.rule = {'layer':7,'datatype':3,'min_width_um':.2,'min_space_um':.1,'min_thickness_um':.22}
        self.deck = {'schema':'isophotonix-mask-rules','schema_version':1,'layers':[self.rule]}

    def test_mapped_positive_grid_rules_and_physical_thickness(self):
        self.assertEqual(validate_rules(self.deck,self.stack,.001),self.deck)
        for edit in ({'min_width_um':.2001},{'min_space_um':0},{'min_width_um':True},
                     {'datatype':1},{'layer':7.0},{'min_thickness_um':float('nan')},{'enclosure':.3}):
            with self.subTest(edit=edit),self.assertRaises(ValueError):
                validate_rules({**self.deck,'layers':[{**self.rule,**edit}]},self.stack,.001)
        for bad in ([self.rule,self.rule],[],[self.rule]*65):
            with self.assertRaises(ValueError):
                validate_rules({**self.deck,'layers':bad},self.stack,.001)
        source=deepcopy(self.rule);source['min_thickness_um']=.2195
        self.assertEqual(validate_rules({**self.deck,'layers':[source]},self.stack,.001)['layers'][0]['min_thickness_um'],.2195)

    def test_angular_rule_limits_are_independent_and_optional(self):
        original=validate_rules(self.deck,self.stack,.001)['layers'][0]
        self.assertNotIn('width_ignore_angle_deg',original)
        custom={**self.rule,'space_ignore_angle_deg':76,'width_ignore_angle_deg':80}
        selected=validate_rules({**self.deck,'layers':[custom]},self.stack,.001)['layers'][0]
        self.assertEqual((selected['width_ignore_angle_deg'],selected['space_ignore_angle_deg']),(80.,76.))
        for value in (0,-1,181,True,float('nan'),float('inf'),'80'):
            with self.subTest(value=value),self.assertRaises(ValueError):
                validate_rules({**self.deck,'layers':[{**self.rule,'width_ignore_angle_deg':value}]},self.stack,.001)

    def test_portable_source_preserves_nonexecuting_json_inputs(self):
        inputs={'geometry':self.document['geometry'],'process':self.stack,'rules':self.deck}
        with zipfile.ZipFile(io.BytesIO(reproduction_bundle(inputs,{'status':'fail'}))) as bundle:
            self.assertEqual(json.loads(bundle.read('inputs.json')),inputs)
            self.assertEqual(json.loads(bundle.read('reference.json')),{'status':'fail'})
            compile(bundle.read('check.py'),'check.py','exec')
            self.assertEqual(json.loads(bundle.read('check.ipynb'))['nbformat'],4)


if __name__ == '__main__':unittest.main()
