import json
import math
import unittest

from scripts.check_straight_modal_limit import modal_limit
from scripts.check_straight_registration_mpb import BASE, FIXED, MATERIALS, PORT_WAVE, semicircle_phase, settings, slab_index, summarize


class StraightModeReferenceTests(unittest.TestCase):
    def test_slab_solution_obeys_interface_and_bounds(self):
        h,wave,core,clad=.22,1.55,3.48,1.44
        neff=slab_index(h,wave,core,clad)
        u=math.pi*h/wave*math.sqrt(core**2-neff**2)
        transverse_decay=math.pi*h/wave*math.sqrt(neff**2-clad**2)
        self.assertAlmostEqual(u*math.tan(u),transverse_decay,places=12)
        self.assertLess(slab_index(h/2,wave,core,clad),neff)
        self.assertFalse(u>=math.pi/2)

    def test_rotations_and_offsets_are_paired_without_changing_material(self):
        cases=settings()
        self.assertEqual(len(cases),len(set(cases)))
        for vendor in ('lumerical','tidy3d'):
            for mesh in (20,24):
                for axis in ('x','y'):
                    for offset in (0.,.25,.5):
                        for wave in (PORT_WAVE,1.55):
                            self.assertIn((vendor,mesh,axis,offset,wave,FIXED,4.,False),cases)
                        if vendor=='tidy3d':
                            self.assertIn((vendor,mesh,axis,offset,1.55,MATERIALS,4.,False),cases)

    def test_report_keeps_failed_refinement_visible(self):
        data=json.loads((BASE/'straight-registration-mpb.json').read_bytes())
        ref=json.loads((BASE/'isolated-ring-vendor-references.json').read_bytes())['references']
        rows=data['rows']
        measured=summarize(rows,ref)
        self.assertEqual(measured,data['summary'])
        for info in measured.values():
            self.assertGreater(abs(info['mesh96_minus64_neff']),.001)
            self.assertFalse(info['high_mesh_and_box_gate_pass'])
        self.assertFalse(data['slab_fine_gate'])
        self.assertAlmostEqual(semicircle_phase(.1*1.55/(2*math.pi**2*5),1.55,5),.1)


    def test_first_order_limit_has_known_solution_and_rejects_mixed_wavelength(self):
        rows=[dict(mesh=m,neff=2.2+5/m,vendor='test',wavelength_um=1.55,treatment=FIXED,slab=False,
                   span_um=2.5,mode_qualified=True) for m in (128,160,192)]
        self.assertAlmostEqual(modal_limit(rows)['intercept_160_192'],2.2)
        rows[1]['mode_qualified']=False
        self.assertFalse(modal_limit(rows)['internal_limit_gate'])
        rows[2]['wavelength_um']=1.5
        with self.assertRaises(ValueError):
            modal_limit(rows)
