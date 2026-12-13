"""Aperture, duration and restart controls without a CUDA dependency."""
from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from unittest.mock import Mock

import numpy as np

from scripts import metric_collection as study
from scripts import metric_physical_study as dispatcher
from scripts.finite_grating_metric_grid import mesh
from scripts.reduce_metric_collection import edge_lengths, vendor


class Collection(unittest.TestCase):
    def test_extension_only_before_existing_x_support(self):
        parser=ArgumentParser()
        dispatcher.cli(parser)
        args=parser.parse_args(dispatcher.arguments(study.STUDY))
        self.assertIs(dispatcher.module(args.physical_study),study)
        for nm in (20,40):
            x,_,z=mesh(nm)
            x=dispatcher.mesh_x(x,{},nm,study.STUDY)
            left=np.argmin(abs(x+8.28))
            new=study.extend(x,0,left)
            self.assertLess(new,left)
            self.assertLess(abs(x[new]+12.6),.06)
            with self.assertRaises(ValueError):
                study.extend(x,new+1,left)
        with self.assertRaises(ValueError):
            study.vertical(z,"not-the-study")

    def test_support_and_fractional_edge(self):
        a={k:np.arange(5.) for k in ("edges_x_um","edges_y_um","edges_z_um",
                 "upper_y_edges_um","port_y_edges_um","port_z_edges_um","wavelength_um")}
        a["upper_x_edges_um"]=np.array([-8.,-7.,-6.,-5.,-4.])
        b=dict(a,upper_x_edges_um=np.r_[-12.6,-10.,a["upper_x_edges_um"]])
        self.assertEqual(study.same_support(a,b),2)
        b["upper_x_edges_um"][2]+=.001
        with self.assertRaises(AssertionError):
            study.same_support(a,b)
        area=edge_lengths(a,{"upper_y":.375})
        self.assertAlmostEqual(area.sum(),4*3.25)
        self.assertAlmostEqual(area[:,0].sum(),4*.125)
        with self.assertRaises(ValueError):
            study.relative(np.zeros(3),np.ones(3))

    def test_resumed_intersection_cannot_be_skipped(self):
        d=study.FixedHorizon(SimpleNamespace(metadata={"role":"device"}),70000)
        d.evaluate=Mock(side_effect=ValueError("ineligible"))
        cp=SimpleNamespace(manifest={"end":53334})
        with self.assertRaisesRegex(ValueError,"ineligible"):
            d.validate_resume(cp)
        with TemporaryDirectory() as tmp:
            cp.root=Path(tmp)/"upper-wide"/"native"/"stage"
            cp.root.parent.mkdir(parents=True)
            cp.manifest["end"]=56667
            cp.summaries=lambda:[{"end":53334,"sha256":"a"}]
            file=cp.root.parent.parent/"device-intersection.json"
            with patch.object(study,"source_file",return_value=study.PARENT):
                for errors in ({"upper":0.,"output":1e-5},{"upper":0.,"output":2e-5},{}):
                    file.write_text(json.dumps(dict(end=53334,window_sha256="a",relative_l2=errors,
                                                    original_sha256=study.sha(study.PARENT))))
                    if errors.get("output",1)>1e-5:
                        with self.assertRaises(ValueError):
                            d.validate_resume(cp)
                    else:
                        d.validate_resume(cp)

    def test_readout_uncertainty_does_not_change_nominal_or_mask(self):
        result=vendor([.365478,.1],[.380189,.1],[True,False])
        self.assertEqual(result["nominal"],[True,False])
        self.assertEqual(result["throughout"],[False,False])

    def test_signed_history_and_common_gate(self):
        from scripts.review_metric_collection import changes, fixed_comparison
        from scripts.qualify_finite_metric import as_complex
        steps=[43334,46667,50001,53334,56667,60000,63334,66667,70000]
        signal=np.arange(9)[:,None]*np.ones((1,5))*(1-2j)
        result=changes(signal,steps)
        self.assertEqual(result["late_1560_1680"]["imag"],[-2]*5)
        self.assertEqual(result["extension"]["real"],[5]*5)
        with self.assertRaises(ValueError):
            changes(signal[:-1],steps[:-1])
        state=dict(amplitude=as_complex(np.ones(2)),qualified=[True,True],phase_valid=[True,False])
        check=fixed_comparison(state,state)
        self.assertEqual(check["phase_delta_rad"],[0.,None])
        self.assertEqual(check["power_pass"],[True,True])
