"""Regression controls for wrapped physical ridges and evanescent multilayer scattering."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from backend.periodic import PeriodicTE, example_blazed, solve_periodic
from backend.periodic_project import project_from_config, PeriodicSettings, compile_periodic
from backend.periodic_results import acquire, response
from backend.slanted_grating import SlantedGrating


class PeriodicStackTests(unittest.TestCase):
    def test_cascade_reproduces_independent_dense_system(self):
        for pol in ('periodic-te','periodic-tm'):
            config=example_blazed().model_dump()
            config.update(study_type=pol,top_index=1.27,bottom_index=1.36,incidence_deg=13.,half_orders=7)
            dense=solve_periodic(config)['samples'][0]
            with patch.object(PeriodicTE,'cascaded',return_value=True):
                cascaded=solve_periodic(config)['samples'][0]
            for key in ('r_real','r_imag','t_real','t_imag','order_R','order_T'):
                np.testing.assert_allclose(cascaded[key],dense[key],atol=1e-12,rtol=1e-10)
            quantity='electric' if pol=='periodic-te' else 'magnetic'
            for suffix in ('_real','_imag'):
                np.testing.assert_allclose(cascaded['field_profile'][quantity+suffix],dense['field_profile'][quantity+suffix],
                                           atol=1e-12,rtol=1e-10)

    def test_wrapped_slices_round_trip_on_both_cell_edges(self):
        for sign in (-1,1):
            for slices in (8,32,64):
                design=SlantedGrating(slant_deg=sign*32.86777863413551,half_orders=7,slices=slices)
                native=design.spectral()
                scene,study=project_from_config(native.model_dump())
                self.assertGreater(len(scene['objects']),slices)
                actual=compile_periodic(scene,PeriodicSettings.model_validate(study['settings']))
                self.assertEqual(len(actual.layers),slices)
                for before,after in zip(native.layers,actual.layers):
                    for key in ('fill','centre_fraction','thickness_um'):
                        self.assertAlmostEqual(getattr(before,key),getattr(after,key),places=12)
                self.assertEqual(actual.layout()['largest_linear_system'],30)

    def test_disconnected_or_differently_indexed_bars_are_rejected(self):
        spec=SlantedGrating(slices=8).spectral()
        scene,study=project_from_config(spec.model_dump())
        pieces=[x for x in scene['objects'] if x['id'].startswith('layer-1-part-')]
        self.assertEqual(len(pieces),2)
        s=PeriodicSettings.model_validate(study['settings'])
        pieces[0]['refractive_index']+=.1
        with self.assertRaisesRegex(ValueError,'ridge index'):
            compile_periodic(scene,s)
        pieces[0]['refractive_index']-=.1
        pieces[0]['size']['x']*=.5
        with self.assertRaisesRegex(ValueError,'Disconnected'):
            compile_periodic(scene,s)

    def test_real_stored_output_is_bound_to_its_job(self):
        import json
        cfg=example_blazed().model_dump()
        cfg['half_orders']=7
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            meta=acquire(cfg,path)
            (path/'metadata.json').write_text(json.dumps({**meta,'config':cfg}))
            self.assertEqual(response(path,cfg)['field']['component'],'Hy')
            with self.assertRaisesRegex(ValueError,'different settings'):
                response(path,{**cfg,'half_orders':9})
            with (path/'arrays.npz').open('ab') as stream:
                stream.write(b'x')
            with self.assertRaisesRegex(ValueError,'checksum'):
                response(path,cfg)


if __name__=='__main__':
    unittest.main()
