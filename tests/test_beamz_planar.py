"""Admission, native aperture coordinates and signed reference-plane recovery."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from backend.beamz_planar import BeamzPlanarStudy, example_planar
from backend.beamz_planar_solver import contours, reduce_measurements
from backend.project import normalize_project


class PlanarPulseTests(unittest.TestCase):
    def test_project_keeps_true_port_geometry(self):
        for gap in (0, .125, .375):
            cfg = example_planar(gap).model_dump()
            project = normalize_project(cfg)
            self.assertEqual(project.studies[0].settings.input_core_object_id, 'launch')
            self.assertEqual(project.studies[0].settings.output_core_object_id, 'receive' if gap else 'launch')
            self.assertEqual(cfg['geometry']['domain']['x'], 8)
            if gap:
                left, right = cfg['geometry']['objects']
                measured = right['position']['x'] - right['size']['x']/2 - (left['position']['x'] + left['size']['x']/2)
                self.assertEqual(measured, gap)
        for change in (
            lambda c: c.update(source_x_um=c['input_plane_x_um']),
            lambda c: c.update(aperture_um=5),
            lambda c: c.update(input_plane_x_um=-1.01),
            lambda c: c.update(input_core_object_id='receive'),
            lambda c: c.update(wavelength_um=[1.55, 1.50]),
            lambda c: c['geometry']['objects'][0]['size'].update(z=.9),
            lambda c: c['geometry']['objects'][1]['size'].update(y=.7),
            lambda c: c['geometry']['objects'][0].update(rotation_deg=3.),
            lambda c: c['geometry']['objects'][0]['position'].update(x=-2.),
        ):
            cfg=example_planar().model_dump()
            change(cfg)
            with self.assertRaises(ValueError):
                BeamzPlanarStudy.model_validate(cfg)

    def test_rotated_hole_preserves_contours(self):
        points=lambda xy:[{'x':x,'y':y} for x,y in xy]
        obj={'kind':'polygon','position':{'x':.3,'y':-.2},'rotation_deg':90.,
             'vertices':points([(-.5,-.25),(.5,-.25),(.5,.25),(-.5,.25)]),
             'holes':[points([(-.2,-.1),(-.2,.1),(.2,.1),(.2,-.1)])]}
        exterior, hole=contours(obj)
        np.testing.assert_allclose(exterior[0], [.55,-.7])
        np.testing.assert_allclose(hole[-1], [.4,0], atol=1e-15)

    def test_signed_reference_subtraction_and_quality_masks(self):
        cfg=example_planar().model_dump()
        spec=BeamzPlanarStudy.model_validate(cfg).layout()
        shape=(2,2,3)
        ref=np.zeros((*shape,2),complex)
        ref[:,0,:,0]=2j
        ref[:,0,:,1]=.07+.03j
        ref[:,1,:,0]=1j
        dev=ref.copy()
        t,r=.75+.1j,-.1+.05j
        dev[:,1,:,0]=2j*t
        dev[:,0,:,1]+=2j*r
        a={'reference_amplitudes':ref,'device_amplitudes':dev,
           'reference_port_fields':np.ones((2,2,3,3,5),complex)}
        for stage in ('reference','device'):
            a[stage+'_condition']=np.ones(shape)
            a[stage+'_residual']=np.zeros(shape)
        a['device_residual'][1,0,1]=.21
        dev[:,0,2,1]=ref[:,0,2,1]
        out=reduce_measurements(a,cfg,spec)
        np.testing.assert_allclose(out['transmission'],t)
        np.testing.assert_allclose(out['reflection'],[r,r,0])
        np.testing.assert_array_equal(out['valid_bin'],[True,False,True])
        np.testing.assert_array_equal(out['reflection_phase_valid'],[True,False,False])

    def test_retained_native_artifact_detects_changed_results(self):
        # Optional local regression against a genuine acquisition. No solver starts in this test.
        from backend.beamz_planar_results import read_arrays, response
        folder=Path(__file__).resolve().parents[1]/'datasets/beamz-planar/small-gap-r24'
        if not (folder/'metadata.json').is_file():
            self.skipTest('Native BeamZ qualification dataset unavailable.')
        metadata=json.loads((folder/'metadata.json').read_bytes())
        cfg=metadata['config'];arrays=read_arrays(folder,cfg,metadata)
        selected=response(folder)
        x=arrays['device_x_um'];central=(x>=cfg['input_plane_x_um']) & (x<=cfg['output_plane_x_um'])
        expected=np.argmax(np.max(abs(arrays['device_frames'][:,:,central]),axis=(1,2)))
        self.assertEqual(selected['frame_index'],expected)
        with TemporaryDirectory() as tmp:
            dst=Path(tmp)
            for field,index in [('transmission',(1,)),('reflection_phase_valid',(0,)),
                                ('device_x_um',(2,)),('device_epsilon',(0,0)),('device_window_fs',(0,))]:
                changed=arrays[field].copy()
                if changed.dtype==np.bool_:changed[index]=not changed[index]
                else:changed[index]+=4.
                np.savez(dst/'arrays.npz',**{**arrays,field:changed})
                with self.assertRaises(ValueError,msg=field):read_arrays(dst,cfg,metadata)
