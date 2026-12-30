"""Exercise the local evidence endpoint, honest missing data and independent offline review."""
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from fastapi.testclient import TestClient

from backend.app import app
from backend.vector_eme_evidence import RECORDS, read_records, verified_summary, verify_archive


class VectorEvidenceTest(unittest.TestCase):
    def test_large_unqualified_modal_grids_remain_outside_default_admission(self):
        from backend.open_vector_modes import solve_vector_section
        try:
            import scipy
        except ImportError:
            self.skipTest("Run the native admission check in the SciPy solver environment.")
        params=dict(span_um=[3.,3.],grid=[168,168],wavelength_um=1.55,
                    background_index=[1.45,0.],pml_um=.4,guess_index=1.8,mode_count=1)
        section=dict(size_um=[.5,.22],index=[3.48,0.])
        with self.assertRaisesRegex(ValueError,"24000 sites"):
            solve_vector_section(section,**params)
        with self.assertRaisesRegex(ValueError,"one directly excited mode"):
            solve_vector_section(section,**dict(params,mode_count=2,single_mode_refinement=True))
        with self.assertRaisesRegex(ValueError,"57600 sites"):
            solve_vector_section(section,**dict(params,grid=[241,241],single_mode_refinement=True))

    def test_real_signed_sources_and_wrong_mode_are_preserved(self):
        client=TestClient(app)
        response=client.get('/api/modes/vector-eme/benchmarks')
        self.assertEqual(response.status_code,200)
        result=response.json()
        for row in result['periodic']:
            self.assertGreaterEqual(row['mpb_R'],0)
            self.assertIn('reflect_relative',row['gates'])
        coarse=next(row for row in result['tidy'] if row['method']=='Single index target' and row['mesh']==28)
        self.assertLess(coarse['identity'],.01)
        self.assertIsNone(coarse['mode_assigned_alpha_per_um'])
        for mode in result['tidy']:
            self.assertEqual(mode['mode_assigned_alpha_per_um'],
                             mode['alpha_per_um'] if mode['field_status']=='Identified' else None)
        self.assertIn('Third',result['excluded_port'])
        native=next(row for row in result['periodic'] if row['widths_nm']==[500,460] and
                    row['mesh']==24 and row['geometry']=='Prism and block' and row['pol']=='TE')
        self.assertAlmostEqual(native['mpb_R'],.0003701,places=6)
        self.assertFalse(native['gates']['reflect_relative'])

    def test_four_field_projection_recovers_a_rotated_target_and_excludes_its_complement(self):
        import numpy as np
        from scripts.check_lossy_mode_cluster import projection_bounds
        basis = np.eye(8,dtype=complex).reshape(8,2,2,2)
        rotated = (basis[0] + 1j*basis[1])/np.sqrt(2)
        self.assertLess(max(abs(np.vdot(mode,rotated)) for mode in basis[:4]),.95)
        for target,expected in ((rotated,1.),(basis[4],0.)):
            with self.subTest(expected=expected):
                bounds = projection_bounds(basis[:4],target,np.ones((2,2)))
                self.assertEqual(bounds["rank"],4)
                for key in ("SVD_projection","QR_projection","rotated_projection"):
                    self.assertAlmostEqual(bounds[key],expected,places=13)

    def test_candidate_cluster_cannot_change_the_original_field_or_exclusion(self):
        raw, records = read_records(Path(__file__).resolve().parents[1]/"docs"/"verification")
        if "cluster" not in records:
            self.skipTest("The registered four-field cluster acquisition is incomplete.")
        sample = records["cluster"]["cases"][-1]
        with patch.dict(sample,{"rotation_excluded":not sample["rotation_excluded"]}):
            with self.assertRaisesRegex(ValueError,"projection bound"):
                verified_summary(raw,records)
        with patch.dict(sample,{"original_fields_sha256":"0"*64}):
            with self.assertRaisesRegex(ValueError,"stored electric/magnetic"):
                verified_summary(raw,records)

    def test_rejected_extinction_field_cannot_promote_modal_attenuation(self):
        raw, records = read_records(Path(__file__).resolve().parents[1]/"docs"/"verification")
        group = next(g for g in records["track"]["cases"] if "measurements" in g and not g["identity_pass"])
        with patch.dict(group,{"identity_pass":True}):
            with self.assertRaisesRegex(ValueError, "Both extinction fields"):
                verified_summary(raw, records)
        valid = next(g for g in records["track"]["cases"] if g.get("identity_pass"))
        with patch.dict(valid["measurements"][1], {"margin":0.1}):
            with self.assertRaisesRegex(ValueError, "field identity"):
                verified_summary(raw, records)

    def test_source_hashes_and_recomputed_invariants_bind_export(self):
        client=TestClient(app)
        with tempfile.TemporaryDirectory() as replacement:
            source=Path(replacement)/"fresh-development-edit.py"
            source.write_text("raise RuntimeError('unrelated source edited after import')\n")
            with patch("backend.vector_eme_evidence.__file__",str(source)):
                response=client.get('/api/modes/vector-eme/benchmarks?archive=true')
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.headers['content-type'],'application/zip')
        with tempfile.TemporaryDirectory() as place:
            root=Path(place)
            with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
                archive.extractall(root)
            completed=subprocess.run([sys.executable,'-I',str(root/'inspect_evidence.py')],cwd=root,
                                     capture_output=True,text=True,check=False,timeout=30)
            self.assertEqual(completed.returncode,0,completed.stderr)
            self.assertEqual(json.loads(completed.stdout),client.get('/api/modes/vector-eme/benchmarks').json())
            original=root/'measurements'/(RECORDS['original']+'.json')
            raw, parsed=read_records(root/'measurements')
            original.write_bytes(original.read_bytes()+b" ")
            with self.assertRaisesRegex(ValueError,"source bytes"):
                verify_archive(root)
            # A changed measurement is now rejected at read time, before semantic checks.
            with self.assertRaisesRegex(ValueError,"source bytes"):
                read_records(root/'measurements')
            parsed['original']['comparison'][0]['through_phase_rad']+=.1
            raw[original.name]=json.dumps(parsed['original']).encode()
            with self.assertRaisesRegex(ValueError,"signed reference-plane"):
                verified_summary(raw, parsed)

    def test_portable_weak_projects_include_original_sources_and_detect_changed_field_code(self):
        payload=TestClient(app).get('/api/modes/vector-eme/benchmarks?archive=true')
        with tempfile.TemporaryDirectory() as place, zipfile.ZipFile(io.BytesIO(payload.content)) as archive:
            root=Path(place);archive.extractall(root)
            project=root/'weak-guided-port'
            self.assertTrue((project/'replay.ipynb').is_file())
            done=subprocess.run([sys.executable,'-I',str(project/'replay.py')],capture_output=True,text=True,timeout=30)
            self.assertEqual(done.returncode,0,done.stderr)
            self.assertEqual({k:v['signed_arrays'] for k,v in json.loads(done.stdout)['projects'].items()},
                             {'open-r24':8,'recovered-r20':8})
            manifest=project/'manifest.json'
            original=manifest.read_bytes()
            manifest.unlink()
            with self.assertRaisesRegex(ValueError,'acquisition source are missing'):
                verify_archive(root)
            altered=json.loads(original);altered['replay.py']='0'*64
            manifest.write_text(json.dumps(altered))
            with self.assertRaisesRegex(ValueError,'Unexpected portable waveguide'):
                verify_archive(root)
            manifest.write_bytes(original)
            cp=project/'numerical-sources.json.gz';cp.write_bytes(cp.read_bytes()+b' ')
            with self.assertRaisesRegex(ValueError,'numerical source changed'):
                verify_archive(root)

    def test_radiation_outcomes_bind_the_original_port_and_independent_field(self):
        measurements=Path(__file__).resolve().parents[1]/"docs"/"verification"
        raw,parsed=read_records(measurements)
        if "radiation" not in parsed:
            self.skipTest("This checkpoint has no original radiation-basis evidence.")
        for key,err in (("protocol_sha256","registration changed"),
                        ("independent_tidy_reference_sha256","independently measured third mode")):
            with self.subTest(key=key),patch.dict(parsed["radiation"],{key:"0"*64}):
                with self.assertRaisesRegex(ValueError,err):
                    verified_summary(raw,parsed)
        with patch.dict(parsed["radiation"]["measured"][0],{"external_fields_sha256":"0"*64}):
            with self.assertRaisesRegex(ValueError,"original physical terminal fields"):
                verified_summary(raw,parsed)

    def test_independent_launch_cannot_promote_a_below_cutoff_mode_or_failed_through(self):
        raw,records=read_records(Path(__file__).resolve().parents[1]/"docs"/"verification")
        if "straight_500" not in records:
            self.skipTest("The independent native straight is unavailable.")
        with patch.dict(records["launch_460"]["candidates"][0],{"admitted":True}):
            with self.assertRaisesRegex(ValueError,"light line"):
                verified_summary(raw,records)
        with patch.dict(records["straight_500"],{"physical_purity_gate":True}):
            with self.assertRaisesRegex(ValueError,"straight decision"):
                verified_summary(raw,records)

    def test_refined_straight_and_junction_decisions_bind_actual_native_fields(self):
        raw,records=read_records(Path(__file__).resolve().parents[1]/"docs"/"verification")
        if "fine_straight_460" not in records or "matched_weak" not in records:
            self.skipTest("Refined native fields are unavailable in this checkpoint.")
        with patch.dict(records["fine_straight_460"],{"physical_source_sha256":"0"*64}):
            with self.assertRaisesRegex(ValueError,"native launch"):
                verified_summary(raw,records)
        checks=records["matched_weak"]["measured"][0]["port_checks"][2]
        with patch.dict(checks,{"continuity":not checks["continuity"]}):
            with self.assertRaisesRegex(ValueError,"measured E/H continuity"):
                verified_summary(raw,records)
        if "fine_weak_step" in records:
            case=records["fine_weak_step"]["third_channel"][0]["matched_r32"]
            with patch.dict(case,{"signed_phase_difference_rad":case["signed_phase_difference_rad"]+.1}):
                with self.assertRaisesRegex(ValueError,"signed field phase"):
                    verified_summary(raw,records)

    def test_lower_bound_cannot_qualify_a_port_above_its_continuity_limit(self):
        raw,records=read_records(Path(__file__).resolve().parents[1]/"docs"/"verification")
        if "junction_bound" not in records:
            self.skipTest("Mode-space lower bounds are unavailable in this checkpoint.")
        weak=records["junction_bound"]["cases"][0]["physical_inputs"][2]
        with patch.dict(weak,{"gate_attainable":not weak["gate_attainable"]}):
            with self.assertRaisesRegex(ValueError,"attainable continuity"):
                verified_summary(raw,records)

    def test_extra_radiation_count_is_measured_from_native_mirror_signs(self):
        raw,records=read_records(Path(__file__).resolve().parents[1]/"docs"/"verification")
        if "complete_radiation" not in records:
            self.skipTest("The complete radiation pool is unavailable in this checkpoint.")
        last=records["complete_radiation"]["windows"][-1]["steps"][-1]
        with patch.dict(last,{"matching_weak_sector":[0,0]}):
            with self.assertRaisesRegex(ValueError,"signed native fields"):
                verified_summary(raw,records)

    def test_changed_protocol_cannot_enter_a_fresh_archive(self):
        for key, expected in (("p_open","open-boundary protocol"),("p_tidy","single-target protocol")):
            raw, data = read_records(Path(__file__).resolve().parents[1]/"docs"/"verification")
            data[key]["question"] += " (edited)"
            raw[RECORDS[key]+".json"] = json.dumps(data[key]).encode()
            with self.assertRaisesRegex(ValueError, expected):
                verified_summary(raw, data)

    def test_packed_records_export_the_identical_original_numerical_bytes(self):
        import gzip
        from hashlib import sha256
        from backend.vector_eme_evidence import PACKED_MEASUREMENTS,original_measurement_bytes
        response=TestClient(app).get('/api/modes/vector-eme/benchmarks?archive=true')
        self.assertEqual(response.status_code,200)
        with zipfile.ZipFile(io.BytesIO(response.content)) as z,tempfile.TemporaryDirectory() as folder:
            for name,(size,digest) in PACKED_MEASUREMENTS.items():
                contents=z.read('measurements/'+name)
                self.assertEqual(len(contents),size)
                self.assertEqual(sha256(contents).hexdigest(),digest)
                self.assertNotIn('measurements/'+name+'.gz',z.namelist())
                logical=Path(folder)/name
                packed=logical.with_suffix('.json.gz')
                packed.write_bytes(gzip.compress(contents,mtime=0))
                self.assertEqual(original_measurement_bytes(logical),contents)
                logical.write_bytes(contents)
                self.assertEqual(original_measurement_bytes(logical),contents)
                logical.write_bytes(contents+b" ")
                with self.assertRaisesRegex(ValueError,"disagree"):
                    original_measurement_bytes(logical)
                logical.unlink()
                damaged = bytearray(packed.read_bytes())
                # Reserved DEFLATE block type. Also check an incomplete footer.
                broken = damaged[:-1]
                damaged[10] |= 6
                for payload in (damaged, broken):
                    packed.write_bytes(payload)
                    with self.assertRaisesRegex(ValueError,"cannot be decoded"):
                        original_measurement_bytes(logical)
                packed.write_bytes(gzip.compress(contents[:-1]+b' ',mtime=0))
                with self.assertRaisesRegex(ValueError,'original measured bytes'):
                    original_measurement_bytes(logical)
                packed.write_bytes(b'broken')
                with self.assertRaisesRegex(ValueError,'cannot be decoded'):
                    original_measurement_bytes(logical)
