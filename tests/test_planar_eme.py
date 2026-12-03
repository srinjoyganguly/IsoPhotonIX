from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from backend.eme_engine import solve_wavelength
from backend.eme_project import example_eme, EmeStudy, physical
from backend.eme_results import acquire, read_arrays, response
from backend.project import normalize_project


class FiniteWallEmeTests(unittest.TestCase):
    def test_signed_fresnel_and_uniform_waveguide(self):
        for kind in ('uniform','fresnel'):
            cfg=example_eme(kind).model_dump()
            cfg.update(mode_count=16,resolution=24)
            for w in (1.50,1.55):
                a=solve_wavelength(physical(cfg),w,True)
                b1=np.sqrt((2*np.pi*1.5/w)**2-(np.pi/4)**2)
                b2=np.sqrt((2*np.pi*(2 if kind=='fresnel' else 1.5)/w)**2-(np.pi/4)**2)
                r=(b1-b2)/(b1+b2);t=2*np.sqrt(b1*b2)/(b1+b2)
                exact=[[r*np.exp(2j*b1),t*np.exp(1j*(b1+b2))],[t*np.exp(1j*(b1+b2)),-r*np.exp(2j*b2)]]
                np.testing.assert_allclose(a['s'],exact,rtol=0,atol=.001)
                self.assertFalse(a['reasons']);self.assertLess(max(a['all_channel_power_error']),1e-10)
                self.assertTrue(np.all(a['field']['electric_z'][:,[0,-1]]==0))

    def test_translation_law_and_complete_modal_basis(self):
        cfg=example_eme().model_dump();cfg.update(resolution=12,mode_count=47);sp=physical(cfg)
        first=solve_wavelength(sp,1.55)
        self.assertLess(float(np.max(first['interface_relative_jump'])),1e-10)
        self.assertTrue(np.any(first['beta'].imag>0))
        # Move the width discontinuity without moving the external reference planes.
        dx=.125
        sp['sections'][0]['right_um']+=dx;sp['sections'][1]['left_um']+=dx
        moved=solve_wavelength(sp,1.55);bl,br=first['beta'][:,0].real
        phase=np.exp(1j*dx*np.array([[2*bl,bl-br],[bl-br,-2*br]]))
        np.testing.assert_allclose(moved['s'],first['s']*phase,atol=1e-10)

    def test_masks_and_complex_field_integrity(self):
        for keep in (4,24):
            cfg=example_eme().model_dump();cfg.update(mode_count=keep,resolution=24,wavelength_um=[1.55],field_wavelength_index=0,field_x_samples=33)
            with TemporaryDirectory() as tmp:
                folder=Path(tmp);m=acquire(cfg,folder);m['config']=cfg
                (folder/'metadata.json').write_text(json.dumps(m))
                a=read_arrays(folder,cfg,m)
                self.assertEqual(bool(a['valid_bin'][0]),keep==24)
                if keep==4:self.assertIsNone(response(folder)['field'])
                else:self.assertTrue(response(folder,1,'Hx')['field'])
                if keep==4:
                    self.assertFalse(a['phase_valid'].any())
                    self.assertIn('omits propagating',m['reasons'][0][0])
                for field in ('electric_z','s','valid_bin','open_count'):
                    changed=a[field].copy()
                    if field=='valid_bin':changed.flat[0]=not changed.flat[0]
                    elif field=='open_count':changed.flat[0]=100 if keep==24 else 1
                    else:changed.flat[0]+=1.
                    np.savez(folder/'arrays.npz',**{**a,field:changed})
                    m['array_sha256']=hashlib.sha256((folder/'arrays.npz').read_bytes()).hexdigest()
                    with self.assertRaises(ValueError):read_arrays(folder,cfg,m)

    def test_project_preserves_seam_geometry_and_rejects_overlap(self):
        cfg=example_eme('taper',4).model_dump();p=normalize_project(cfg)
        self.assertEqual(p.compile('eme-1').model_dump(),cfg)
        self.assertEqual(len(physical(cfg)['sections']),6)
        for bad in [lambda c:c['geometry']['objects'][0]['size'].update(x=4.),
                    lambda c:c.update(device='gpu'),lambda c:c.update(section_object_ids=list(reversed(c['section_object_ids']))),
                    lambda c:c.update(left_plane_x_um=.01),lambda c:c.update(field_wavelength_index=3),
                    lambda c:c['geometry']['objects'][1].update(rotation_deg=1.)]:
            d=deepcopy(cfg);bad(d)
            with self.assertRaises(ValueError):EmeStudy.model_validate(d)

    def test_below_cutoff_is_explicit_and_has_no_field(self):
        cfg=example_eme('uniform').model_dump()
        cfg['geometry']['domain']['y']=.5
        cfg['geometry']['objects'][0]['size']['y']=.5
        cfg.update(wavelength_um=[1.55],field_wavelength_index=0,mode_count=12)
        with TemporaryDirectory() as tmp:
            d=Path(tmp);meta=acquire(cfg,d);meta['config']=cfg
            (d/'metadata.json').write_text(json.dumps(meta))
            saved=response(d)
            self.assertFalse(saved['rows'][0]['computed'])
            self.assertIn('cut off',saved['rows'][0]['reasons'][0])
            self.assertIsNone(saved['field'])
