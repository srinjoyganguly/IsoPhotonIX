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
        with self.assertRaises(ValueError):
            changes(np.delete(signal,5,axis=0),steps[:5]+steps[6:])
        state=dict(amplitude=as_complex(np.ones(2)),qualified=[True,True],phase_valid=[True,False])
        check=fixed_comparison(state,state)
        self.assertEqual(check["phase_delta_rad"],[0.,None])
        self.assertEqual(check["power_pass"],[True,True])

    def test_incoming_support_and_outgoing_power_are_separable(self):
        from scripts.review_metric_collection import collection_budget
        p=dict(power=[.3,.3],incident_power=[4.,4.])
        q=dict(power=[.24,.31],incident_power=[5.,4.])
        budget=collection_budget(p,q,[.22,.30])
        np.testing.assert_allclose(budget["incident_contribution_pp"],[-6,0])
        np.testing.assert_allclose(budget["guided_contribution_pp"],[0,1],atol=1e-13)
        np.testing.assert_allclose(budget["extra_incident_fraction_to_upper_limit"],[.25,0])
        with self.assertRaises(ValueError):
            collection_budget(p,dict(q,incident_power=[5.,0.]),[.22,.3])

    def test_shared_fields_are_checked_per_window_and_wavelength(self):
        from scripts.review_metric_collection import intersection
        x=np.ones((3,5,6,7,3,1),complex)
        y=np.pad(x,((0,0),(0,0),(0,0),(3,0),(0,0),(0,0)))
        y[:,:,:,:3]=2j
        self.assertTrue(intersection({"upper":x},{"upper":y},3)["upper"]["bitwise_equal"])
        y[0,2,:,-1]+=1e-4j
        row=intersection({"upper":x},{"upper":y},3)["upper"]
        self.assertEqual(row["passed"],[True,True,False,True,True])
        self.assertEqual(row["endpoint"],[0.]*5)
        with self.assertRaises(ValueError):
            intersection({"upper":x},{"upper":y},2)

    def test_a_terminal_energy_spike_after_a_checkpoint_is_deferred(self):
        from scripts.review_metric_collection import verify_tail
        meta=dict(window_fs=[120,240,360,480],source_ends_fs=40)
        trace=np.full(480,1e-6)
        trace[0]=trace[360]=1.
        data=dict(energy_time_fs=np.arange(len(trace)),energy_history=np.tile(trace,(4,1)))
        verdict=dict(qualified=True,energy_tail_fractions=[1e-6]*3)
        verify_tail(meta,data,3,verdict)
        trace[450]=1
        data["energy_history"][-1]=trace
        with self.assertRaises(ValueError):
            verify_tail(meta,data,4,dict(verdict,energy_tail_fractions=[1e-6,1e-6,1.]))

    def test_device_prefix_dft_decision_is_recomputed(self):
        from scripts import review_metric_collection as audit
        ref=dict(raw_sha256="ref",duration=dict(max_incident_relative_l2=[0.]*5))
        raw=dict(upper=np.zeros((3,5)),output=np.zeros((3,5)))
        pair={"reference":(ref,raw),"device":({},raw)}
        series={"s11":np.full((3,5),.01),"s21":np.ones((3,5))}
        saved=dict(return_gate=audit.return_window_status(series["s11"],[0.]*5),
                   normalization_reference_sha256="ref",relative_guide_changes=[0.,0.],qualified=True)
        with patch.object(audit,"verify_tail",return_value=True),patch.object(audit,"spectral",return_value=series):
            audit.check_duration(pair,None,"device",3,saved)
            for key,value in (("qualified",False),("relative_guide_changes",[0.,.001]),("return_gate",{})):
                with self.assertRaises(ValueError):
                    audit.check_duration(pair,None,"device",3,dict(saved,**{key:value}))
