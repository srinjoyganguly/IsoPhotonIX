import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from backend.solver_environment import default_user_state, solver_interpreter


class SolverSelection(unittest.TestCase):
    def test_renamed_state_dir_preserves_existing_runs_and_override_precedence(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {'XDG_DATA_HOME': tmp}, clear=True):
            canonical = Path(tmp) / 'isophotonix'
            previous = Path(tmp) / 'photonics-workbench'
            self.assertEqual(default_user_state(), canonical)
            previous.mkdir()
            self.assertEqual(default_user_state(), previous)
            canonical.mkdir()
            self.assertEqual(default_user_state(), canonical)
            with patch.dict(os.environ, {'PHOTONICS_DATA_DIR': str(previous)}):
                self.assertEqual(default_user_state(), previous)
                with patch.dict(os.environ, {'ISOPHOTONIX_DATA_DIR': str(canonical)}):
                    self.assertEqual(default_user_state(), canonical)

    def test_cpu_and_cuda_are_independent_and_explicit_override_wins(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=True):
            state = Path(tmp) / '.local'
            state.mkdir()
            registry = state / 'runtime.json'
            registry.write_text(json.dumps({'fdtdx_cpu_python': 'cpu-env', 'fdtdx_gpu_python': 'cuda-env',
                                            'fdtdx_python': 'legacy', 'meep_python': 'meep-env'}))
            self.assertEqual(solver_interpreter('fdtdx', 'gpu', tmp), 'cuda-env')
            self.assertEqual(solver_interpreter('fdtdx', 'cpu', tmp), 'cpu-env')
            self.assertEqual(solver_interpreter('meep', 'cpu', tmp), 'meep-env')
            registry.write_text(json.dumps({'fdtdx_gpu_python': 'cuda-env', 'fdtdx_python': 'legacy'}))
            self.assertEqual(solver_interpreter('fdtdx', 'cpu', tmp), 'legacy')
            registry.write_text(json.dumps({'fdtdx_gpu_python': 'cuda-env'}))
            self.assertEqual(solver_interpreter('fdtdx', 'cpu', tmp), 'cuda-env')
            with patch.dict(os.environ, {'FDTDX_PYTHON': 'override'}):
                self.assertEqual(solver_interpreter('fdtdx', 'gpu', tmp), 'override')
                self.assertEqual(solver_interpreter('fdtdx', 'cpu', tmp), 'override')

    def test_gpu_request_does_not_select_managed_cpu_profile(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=True):
            state = Path(tmp) / '.local'
            state.mkdir()
            (state / 'runtime.json').write_text(json.dumps({'fdtdx_cpu_python': 'cpu-env'}))
            self.assertNotEqual(solver_interpreter('fdtdx', 'gpu', tmp), 'cpu-env')

    def test_beamz_cpu_install_does_not_service_cuda_or_select_an_fdtdx_environment(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=True):
            state = Path(tmp) / '.local'
            (state/'fdtdx-env/bin').mkdir(parents=True)
            (state/'fdtdx-env/bin/python').touch()
            (state/'runtime.json').write_text(json.dumps({'beamz_cpu_python':'beamz-cpu-env'}))
            self.assertEqual(solver_interpreter('beamz', 'cpu', tmp), 'beamz-cpu-env')
            import sys
            self.assertEqual(solver_interpreter('beamz', 'gpu', tmp), sys.executable)

    def test_cuda_meep_does_not_inherit_cpu_or_controller(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"MEEP_PYTHON":"old"}, clear=True):
            with self.assertRaisesRegex(ValueError,"MEEP_GPU_PYTHON"):
                solver_interpreter("meep","gpu",tmp)
            state = Path(tmp)/".local"
            state.mkdir()
            (state/"runtime.json").write_text('{"meep_gpu_python":"dedicated"}')
            self.assertEqual(solver_interpreter("meep","gpu",tmp),"dedicated")
            with patch.dict(os.environ,{"MEEP_GPU_PYTHON":"override"}):
                self.assertEqual(solver_interpreter("meep","gpu",tmp),"override")
                self.assertEqual(solver_interpreter("meep","cpu",tmp),"old")

    def test_meep_cuda_metadata_needs_native_evidence(self):
        from backend.solver_environment import native_target_matches
        cfg = dict(schema_version=1,solver="meep",device="gpu")
        stats = dict(name="cuda",backend_steps=15,fallback_steps=0,processes=1,uploads=2,downloads=5,
                     precision="double",allow_cpu_fallback=False)
        saved = dict(actual_device="cuda:0",time_steps=15,device_name="NVIDIA test",meep_backend=stats)
        self.assertTrue(native_target_matches(cfg,saved))
        self.assertFalse(native_target_matches(dict(cfg,schema_version=2),saved))
        for bad in (dict(backend_steps=0),dict(backend_steps=14),dict(fallback_steps=1),
                    dict(allow_cpu_fallback=True),dict(name="cpu"),dict(precision="single"),dict(downloads=None),dict(uploads=-1)):
            self.assertFalse(native_target_matches(cfg,dict(saved,meep_backend={**stats,**bad})))
        for bad in (dict(actual_device="cpu"),dict(time_steps=16),dict(meep_backend=None),dict(requested_solver="fdtdx")):
            self.assertFalse(native_target_matches(cfg,dict(saved,**bad)))
