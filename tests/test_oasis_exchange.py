"""Independent KLayout and gdstk checks of physical OASIS exchange."""
import copy
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from backend.library_layout import build_design
from backend.process_stack import suggest_process
from isophotonix.gds import export_gds, import_gds, mask_to_ports


@unittest.skipUnless(importlib.util.find_spec('klayout') and importlib.util.find_spec('gdstk'),
                     'Requires the native process-mask extras.')
class OasisExchangeTests(unittest.TestCase):
    def test_external_reflected_array_and_editor_roundtrip(self):
        import klayout.db as db
        process = suggest_process(build_design('strip')['geometry'])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'array.oas'
            layout = db.Layout()
            layout.dbu = .001
            child = layout.create_cell('UNIT')
            top = layout.create_cell('TOP')
            layer = layout.layer(1, 0)
            child.shapes(layer).insert(db.Box(0, 0, 400, 200))
            top.insert(db.CellInstArray(child.cell_index(), db.Trans(1, True, 1000, 2000),
                                        db.Vector(1000,0), db.Vector(0,1500), 3, 2))
            layout.write(str(path))
            result = import_gds(path, process)
            self.assertEqual(result['report']['reference_count'], 6)
            self.assertEqual(result['report']['geometry_xor_area_um2'], {'1/0':0})
            sidecar, output = Path(temp)/'id.json', Path(temp)/'back.oas'
            export_gds(result['geometry'], process, output, hierarchy=result['hierarchy'], sidecar_path=sidecar)
            back = db.Layout()
            back.read(str(output))
            actual = db.Region(back.top_cell().begin_shapes_rec(back.find_layer(1, 0)))
            expected = db.Region(top.begin_shapes_rec(layer))
            self.assertTrue((actual ^ expected).is_empty())
            self.assertEqual(actual.area(), 6*400*200)
            identity = json.loads(sidecar.read_bytes())
            self.assertEqual(identity['oasis_sha256'], hashlib.sha256(output.read_bytes()).hexdigest())
            self.assertTrue(import_gds(output,process,sidecar=identity)['report']['identity_restored'])
            wrong = copy.deepcopy(identity)
            wrong['oasis_sha256'] = '0'*64
            with self.assertRaisesRegex(ValueError, 'sidecar'):
                import_gds(output,process,sidecar=wrong)

    def test_native_drc_and_modal_project_from_equivalent_gds_and_oasis(self):
        import klayout.db as db
        examples = Path(__file__).resolve().parents[1]/'examples'/'fabricated-circuit'
        read = lambda filename: json.loads((examples/filename).read_bytes())
        stack = read('process.json')
        mask = examples/'short_pair.gds'
        rules = read('rules.json')
        template = read('template-r16.json')
        with tempfile.TemporaryDirectory() as temp:
            oasis = Path(temp)/'two.oas'
            layout = db.Layout()
            layout.read(str(mask))
            layout.write(str(oasis))
            gds_project, gds = mask_to_ports(mask, stack, rules, template)
            oasis_project, oas = mask_to_ports(oasis, stack, rules, template)
            self.assertEqual(oas['drc']['status'], 'pass')
            self.assertEqual(oas['drc']['oasis_sha256'],hashlib.sha256(oasis.read_bytes()).hexdigest())
            self.assertEqual(gds['native_config_sha256'],oas['native_config_sha256'])
            self.assertEqual(gds['rail_bounds_um'], oas['rail_bounds_um'])
            self.assertEqual(gds['reference_planes'], oas['reference_planes'])
