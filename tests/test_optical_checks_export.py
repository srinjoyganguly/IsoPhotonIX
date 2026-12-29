"""Portable evidence must preserve the difference between untested and failed checks."""
from collections import Counter
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from scripts import export_optical_checks as replay


class OpticalExport(unittest.TestCase):
    def test_shared_gain_bound(self):
        # Centres 1 and i have separation sqrt(2), radii e/2 and e.
        self.assertAlmostEqual(replay.gain_floor((2j,-1),(2j,-1j)),2**.5/1.5)
        self.assertEqual(replay.gain_floor((1,1j),(1j,-1)),0)
        with self.assertRaises(ValueError):
            replay.gain_floor((0,1),(1,1))

    def test_offline_decisions(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            archive=root/"study.zip"
            replay.bundle(archive)
            with ZipFile(archive) as z:
                self.assertTrue(all(n==Path(n).name for n in z.namelist()))
                z.extractall(root)
            tables=replay.tables(root)
            for rows in tables.values():
                self.assertEqual(len(list(csv.DictReader(replay.render(rows).splitlines()))),len(rows))
            self.assertEqual(Counter(r["joint"] for r in tables["ring-junction"]),
                             {"fail":282,"ineligible":294})
            self.assertEqual(Counter(r["joint"] for r in tables["ring-arm"]),{"fail":254,"ineligible":394})
            self.assertEqual(sum(r["failed"] for r in tables["ring-arm-balance"]),254)
            west=[r for r in tables["ring-subspace"] if r["angle_deg"]==180 and r["comparison"]=="open vs loaded"]
            self.assertEqual([(r["mesh"],r["eligible"],r["complement_larger"],r["example_joint"]) for r in west],
                             [(24,6,6,"ineligible"),(28,10,10,"ineligible")])
            for r in tables["ring-subspace"]:
                self.assertAlmostEqual(r["example_total"],r["example_projected"]+r["example_complement"])
            self.assertEqual(Counter((r["mesh"],r["angle_deg"]) for r in tables["ring-direction-check"]
                                     if r["transport"]=="fail"),{(24,180):2,(28,180):8})
            fine=tables["circuit-rail-refinement"]+tables["circuit-rail-transfer"]
            self.assertEqual(Counter(r["status"] for r in fine if r["group"]=="matched"),{"pass":42})
            self.assertEqual(Counter(r["status"] for r in fine if r["case"].startswith("FEM/")),{"fail":40})
            rail=tables["circuit-rail-offset"]
            self.assertEqual(Counter(r["stability"] for r in rail),{"fail":22,"pass":18})
            transverse = tables["finite-fiber-transverse"]
            for r in tables["finite-fiber-launch"]:
                self.assertEqual(r["aperture"],"fail")
                self.assertLess(abs(r["cropped"]-r["collection"]),.002)
                self.assertLess(r["native_tail"],r["sdk_tail"])
                self.assertLess(r["masked"],r["cropped"])
                self.assertGreater(r["wide"]-r["cropped"],.002)
            axial=tables["finite-fiber-axial30"]
            for row in tables["finite-fiber-echo"]:
                def amplitude(k):
                    return complex(row[k+"_real"],row[k+"_imag"])
                self.assertAlmostEqual(amplitude("early")+amplitude("late"),amplitude("total"))
                self.assertAlmostEqual(abs(amplitude("predicted")-amplitude("total")),row["round_trip"])
                self.assertEqual(row["original_miss"],row["wave_nm"]!=1500)
                self.assertTrue(row["sufficient"])
                if row["original_miss"]:
                    self.assertLess(row["round_trip"],min(row[k] for k in ("one_pass","no_change","opposite_round_trip")))
            self.assertEqual([r["wave_nm"] for r in axial],[1500,1525,1550,1575,1600])
            self.assertEqual([r["wave_nm"] for r in axial if r["throughout"]=="fail"],[1500,1550,1575])
            self.assertEqual([r["wave_nm"] for r in axial if r["nominal"]=="fail"],[1500])
            self.assertEqual(Counter(r["amplitude"] for r in axial),{"pass":1,"fail":4})
            self.assertEqual(Counter(r["return_phase"] for r in axial),{"pass":3,"fail":1,"ineligible":1})
            for row in axial:
                self.assertEqual((row["power"],row["phase"]),("pass","fail"))
                for key in ("direct","common"):
                    self.assertEqual(row[key+"_forecast"],"pass")
                    self.assertLess(abs(row[key+"_residual_rad"]),.0081)
                    obs=row["guide_phase_rad" if key=="direct" else "common_phase_rad"]
                    self.assertAlmostEqual(row[key+"_residual_rad"],obs-row["forecast_rad"])
            for case in ("domain","aperture"):
                rows=[r for r in transverse if r["test"]==case]
                self.assertEqual([r["wave_nm"] for r in rows],[1500,1525,1550,1575,1600])
                self.assertEqual([r["wave_nm"] for r in rows if r["nominal"]=="fail"],[1500])
                self.assertEqual([r["wave_nm"] for r in rows if r["throughout"]=="fail"],[1500,1550])
                for r in rows:
                    self.assertTrue(all(r[k]=="pass" for k in ("power","phase","amplitude","return_phase")))
                    self.assertAlmostEqual(r["incident_delta_pp"]+r["guided_delta_pp"],r["direct_delta_pp"])
                    if case=="aperture":
                        self.assertAlmostEqual(r["guided_change"],0.,places=11)
            sheet=tables["finite-fiber-sheet"]
            self.assertEqual([r["incident_prediction"] for r in sheet],["pass"]+[None]*4)
            self.assertEqual([r["wave_nm"] for r in sheet if r["nominal"]=="fail"],[1500])
            self.assertEqual([r["wave_nm"] for r in sheet if r["throughout"]=="fail"],[1500,1550,1575])
            for r in sheet:
                self.assertTrue(all(r[k]=="pass" for k in ("power","phase","amplitude","return_phase")))
                self.assertAlmostEqual(r["incident_delta_pp"]+r["guided_delta_pp"],r["direct_delta_pp"])
                self.assertGreater(r["incident_at_equal_amplitude"],r["incident_change"])
                self.assertLess(abs(r["guided_at_equal_amplitude"]),.00057)
            for r in tables["finite-fiber-collection"]+transverse+axial+sheet:
                self.assertEqual(r["return_phase"]=="ineligible",r["return_phase_rad"] is None)
                self.assertEqual(r["nominal"]=="pass",abs(r["vendor_error_pp"])<=2
                                 and r["nominal"]!="ineligible")
            recovered=tables["strip-yee-boundary"]
            holdout=[r for r in recovered if r["grid"]==90 and r["mode"]=="quasi_TM"]
            self.assertEqual([(r["method"],r["reconstruction"],r["printed"]) for r in holdout],
                             [("original","fail","fail"),("corrected","pass","fail")])
            for key,counts in (("origin",{"fail":2,"pass":70}),("vertical",{"pass":110})):
                rows=[r for r in tables["vector-lossy-"+key]
                      if r["test"]=="origins" and r["material"]=="fractional"]
                self.assertEqual(Counter(r["index"] for r in rows),counts)
            self.assertEqual(sum(r["qualified"]=="pass" for r in tables["tir-rotation"]),6)
            self.assertEqual(set(tables),set(replay.STUDIES))
            cpu,gpu=tables["meep-scale"]
            self.assertEqual((cpu["actual"],gpu["actual"]),("cpu","cuda"))
            self.assertEqual((cpu["native_cuda"],gpu["native_cuda"]),("ineligible","pass"))
            for r in (cpu,gpu):
                self.assertEqual((r["cells"],r["steps"]),(160**3,720))
                self.assertEqual((r["all_exact"],r["exact_arrays"]),("pass",10))
                self.assertGreater(r["max_downstream_Ey"],1e-6)
                self.assertGreater(r["wall_seconds"],r["step_seconds"])
            volume=tables["meep-volume"]
            self.assertEqual([r["cells"] for r in volume],[524288]*4+[1024000]*4)
            self.assertEqual([r["device"] for r in volume],["CPU","cuda:0","cuda:0","CPU"]*2)
            for r in volume:
                self.assertEqual((r["all_exact"],r["exact_arrays"]),("pass",6))
                self.assertEqual(r["native_cuda"],"pass" if r["device"]=="cuda:0" else "ineligible")
                self.assertGreater(r["wall_seconds"],r["step_seconds"])
            pulse=[r for r in tables["ring-pulse"] if r["spectral_window_eligible"]]
            self.assertEqual(Counter(r["mesh"] for r in pulse),{24:6,28:10})
            for r in pulse:
                self.assertAlmostEqual(r["self_fraction"]+r["interference"],r["signed_change"])
            single=tables["ring-single"]
            eligible=[r for r in single if r["original_eligible"]]
            self.assertEqual(Counter(r["single_check"] for r in single),
                             {"ineligible":168,"fail":42,"pass":6})
            self.assertEqual(Counter((r["mesh"],r["pulse"]) for r in eligible if r["single_isolated"]),
                             {(24,False):8,(24,True):4,(28,False):16,(28,True):8})
            larger=[r for r in eligible if r["upper_share"]>.5]
            self.assertEqual([(r["mesh"],r["aperture"],r["pulse"]) for r in larger],[(28,"wide",True)]*3)
            self.assertEqual(sum(r["single_isolated"] for r in larger),2)
            for r in single:
                b,c,d=[r[key+"_norm"] for key in ("upper","continuation","full")]
                self.assertAlmostEqual(r["upper_share"],(b*b+d*d-c*c)/(2*d*d),places=11)
            direct=tables["circuit-junction-results"]
            self.assertEqual(Counter(r["test"] for r in direct if r["status"]=="fail"),
                             {"mesh20_minus_16":7,"unchanged":10})
            self.assertEqual(sum(r["status"]=="pass" and r["test"]=="prediction" for r in direct),24)
            for row in tables["circuit-gap-phase"]:
                self.assertEqual(row["status"],"fail")
                self.assertAlmostEqual(abs(row["observed_rad"]-row["predicted_rad"]),row["residual_rad"])
            intersections=[r for r in tables["silicon-intersections"] if r["sources"]=="JWS"]
            self.assertEqual([r["wave_nm"] for r in intersections if r["scenario"]=="printed centres"
                              and not r["feasible"]],[790,810,830])
            for r in intersections:
                self.assertEqual(r["minimum_k"]<=r["maximum_k"],r["feasible"])
            for r in tables["vector-eme-weak-poles"]:
                self.assertFalse(r["qualified"])
                self.assertGreater(min(r["low_only_floor"],r["high_only_floor"]),.1)
                self.assertGreater(r["identity"],.9995)
            for r in tables["vector-eme-admittance"]:
                self.assertEqual(r["both_launches"]=="pass",r["basis"]=="joint")
                self.assertEqual(r["continuity"]<=.10,r["basis"]=="joint")
                self.assertEqual(r["outward_flux"]>1.02,(r["basis"],r["launch_nm"])==("low",500))
            for r in tables["vector-eme-weak-transfer"]:
                self.assertTrue(r["r24_local"] and r["r32_local"])
                self.assertFalse(r["mesh_pass"] or r["meep_pass"])
                self.assertLess(abs(r["transmission_delta_pp"]),2)
                self.assertLess(r["reflection_error"],.01)
                self.assertGreater(r["magnitude_relative"],.25)
                self.assertLess(r["mesh_at_1_25um"],.02)
                self.assertGreater(r["t_drift_lower"],.22)
                self.assertLessEqual(r["t_drift_lower"],r["mesh_at_20um"])
            bend=tables["circuit-bend-xy"]
            fine_bend=tables["circuit-bend-r20"]
            shifted=tables["circuit-bend-transfer"]
            self.assertTrue(all(r["phase"]=="pass" and r["settled"] for r in shifted))
            for mesh in (16,20):
                rows=[r for r in shifted if r["mesh"]==mesh]
                self.assertEqual(Counter(r["raw"] for r in rows),
                                 {None:6,("fail" if mesh==16 else "pass"):6})
                self.assertEqual(Counter(r["referenced"] for r in rows),{None:6,"pass":6})
                self.assertEqual(sum(r["null"]=="fail" for r in rows),6)
                self.assertEqual(sum(r["cut"]=="fail" for r in rows),0 if mesh==16 else 3)
            floors=[r for r in fine_bend if r["shared_gain_floor"] is not None]
            self.assertEqual(len(floors),6)
            for r in floors:
                self.assertEqual(r["launch"],"left_upper")
                self.assertEqual(r["shared_gain_floor"]>.06,r["projection"]=="upper")
                self.assertIn(r["projection"],("lower","upper"))
            self.assertEqual(Counter((r["status"],r["launch"]) for r in fine_bend),
                             {("fail","left_upper"):12,("fail","right_upper"):12})
            for r in fine_bend:
                self.assertLess(r["residual_rad"],-.12)
                self.assertAlmostEqual(r["target_rad"]+r["residual_rad"],r["shift_rad"])
                self.assertLess(r["shift_rad"],0)
            self.assertEqual(Counter(r["port"] for r in bend if r["port_check"]=="fail"),{"S32":3,"S42":3})
            for r in bend:
                self.assertEqual(r["shift_check"],"pass")
                self.assertAlmostEqual(r["shift_rad"]-r["target_rad"],r["residual_rad"])
            for cell in json.loads((root/"optical_checks.ipynb").read_bytes())["cells"]:
                if cell["cell_type"]=="code":
                    compile("".join(cell["source"]),"optical_checks.ipynb","exec")
            box = tables["ring-box"]
            self.assertEqual(Counter(r["joint"] for r in box),{"fail":16,"ineligible":56})
            self.assertEqual(Counter((r["narrow"],r["wide"]) for r in box if r["eligible"]),
                             {("pass","pass"):2,("pass","fail"):4,("fail","fail"):10})
            for r in box:
                self.assertAlmostEqual(sum(v for k,v in r.items() if k.startswith("delta_")),
                                       r["outward_change"],delta=5e-13)
            tir = tables["tir-readout"]
            self.assertEqual(sum(r["owned"] for r in tir),5700)
            self.assertTrue(all(r["forecast"]==r["Ez"]==r["field"]=="pass" for r in tir))
            self.assertEqual(Counter((r["bulk"],r["qualified"]) for r in tir),
                             {("fail","fail"):6,("pass","pass"):2,("fail","ineligible"):4})
            si = tables["silicon-midpoints"]
            for fit,expected in (("wang_root_absorption",(9,4,0)),("jellison_refined",(4,0,0))):
                group = [r for r in si if r["fit"]==fit and r["group"]=="single_wafer"]
                self.assertEqual(tuple(sum(r[k]=="pass" for r in group)
                                       for k in ("central","endpoints","training_and_target")),expected)
            self.assertEqual({r["wave_nm"] for r in si if r["group"]=="wafer_change"},{835})
            self.assertEqual(sum(r["training_and_target"]=="ineligible" for r in si),40)
            for r in tables["vector-outgoing"]:
                self.assertEqual((r["index"],r["loss"]),("pass","pass"))
                if r["comparison"]=="boundary":
                    self.assertLess(r["first_background"],0)
                    self.assertEqual((r["second_background"],r["second_channels"],r["second_bound"]),(0,0,"pass"))
            for kind in ("conforming","split"):
                rows = tables["circuit-rail-"+kind]
                self.assertTrue(all(r["range_check"]==r["study"]=="pass" for r in rows))
                self.assertEqual(sum(r["test"]=="split_minus_moving" for r in rows),6 if kind=="split" else 0)
            for name in ("silicon-reserved-input-amendment.json","ring-junction.json.gz","ring-subspace.json.gz",
                         "circuit-junction-prediction.json.gz","circuit-junction-length-protocol.json",
                         "circuit-gap-phase-protocol.json","ring-pulse.json.gz","meep-volume.json.gz","meep-scale-protocol.json","meep-scale.json.gz",
                         "silicon-intersections-protocol.json","vector-eme-weak-poles.json.gz","circuit-bend-xy-protocol.json",
                         "ring-box-protocol.json","tir-readout.json.gz","silicon-midpoints-forecast.json.gz",
                         "vector-outgoing-contour.json","circuit-rail-conforming-protocol.json","circuit-rail-split.json.gz",
                         "finite-fiber-transverse.json.gz","finite-fiber-transverse-protocol.json",
                         "finite-fiber-sheet.json.gz","finite-fiber-sheet-protocol.json",
                         "finite-fiber-axial30.json.gz","finite-fiber-axial30-forecast.json",
                         "strip-yee-boundary-protocol.json","vector-lossy-origin.json.gz",
                         "vector-lossy-thickness-protocol.json","circuit-rail-transfer.json.gz"):
                path=root/name
                saved=path.read_bytes()
                path.write_bytes(saved+b" ")
                with self.assertRaises(ValueError):
                    replay.tables(root)
                path.write_bytes(saved)

    def test_missing_decisions_cannot_pass(self):
        with self.assertRaises(ValueError):
            replay.verdict(None,True)
        with self.assertRaises(ValueError):
            replay.verdict(True,False)

    def test_archive_ratio_budget_is_signed(self):
        # Known ratios 6/10 and 7/12. Change the denominator before the numerator.
        delta = 100*(7/12-6/10)
        comparison = dict(direct=dict(power_delta_pp=[delta]),budget=dict(
            incident_contribution_pp=[-10.], guided_contribution_pp=[100/12],
            incident_relative_change=[0.2],guided_relative_change=[1/6]))
        row = replay.power_budget(comparison,0)
        self.assertAlmostEqual(row["guided_delta_pp"]+row["incident_delta_pp"],delta)
        comparison["direct"]["power_delta_pp"] = [-delta]
        with self.assertRaises(ValueError):
            replay.power_budget(comparison,0)
