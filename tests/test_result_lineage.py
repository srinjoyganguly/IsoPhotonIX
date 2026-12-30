"""Audit physical identity for jobs, standalone reruns and labelled sweeps."""
import copy
import io
import json
import sys
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from backend.jobs import JobManager
from backend.model import WaveguideConfig
from backend.parameter_sweep import sweep_plan
from backend.periodic_project import example_periodic_project
from backend.passport import _project_file
from backend.project import canonical_bytes,normalize_project,snapshot
from backend.reproduce import study_bundle
from backend.reproduction_runtime import compare_results
from backend.solver_environment import native_target_matches,solver_interpreter
from backend.sweep_replay import check_case_inputs,check_plan_identity


class NativeExecutionLineage(unittest.TestCase):
    def test_meep_volume_rejects_reference_aliases_and_copied_acquisitions(self):
        from backend import reproduction_runtime as runtime
        from uuid import UUID, uuid4
        with tempfile.TemporaryDirectory() as tmp, patch.object(runtime, 'check_bundle', return_value={}):
            root=Path(tmp)
            ref, out=root/'reference',root/'out'
            ref.mkdir()
            out.mkdir()
            alias=root/'alias'
            alias.symlink_to(ref, target_is_directory=True)
            with patch.object(runtime, 'BUNDLE', root):
                for path in (ref,alias):
                    with self.assertRaisesRegex(ValueError,'own replay'):
                        compare_results(path)
                for target in ('cpu','gpu'):
                    cfg=dict(study_type='waveguide-3d',solver='meep',device=target)
                    key=uuid4()
                    for p in (ref,out):
                        (p/'config.json').write_bytes(canonical_bytes(cfg))
                    def record(p,value):
                        meta=dict(config=cfg,performance={'acquisition_id':value})
                        (p/'metadata.json').write_bytes(canonical_bytes(meta))
                    record(ref,key.hex)
                    for value in (key.hex,str(key).upper(),None,[],True,' ',UUID(int=0).hex):
                        record(out,value)
                        with self.assertRaisesRegex(ValueError,'acquisition ID'):
                            compare_results(out)
                    record(ref,None)
                    record(out,uuid4().hex)
                    with self.assertRaisesRegex(ValueError,'acquisition ID'):
                        compare_results(out)
                for p in (ref,out):
                    self.assertFalse((p/'reproduction-check.json').exists())

    def test_selector_rejects_unknown_solver_and_unsupported_explicit_targets(self):
        with tempfile.TemporaryDirectory() as base:
            for args in [('meep','auto'),('mpb','gpu'),('eigenmode-expansion','gpu'),('angular-spectrum','auto'),
                         ('fdtdx','auto'),('fourier-modal',None),('fourier-modal','unknown'),('other','cpu')]:
                with self.subTest(pair=args),self.assertRaises(ValueError):
                    solver_interpreter(*args,base)
            self.assertTrue(solver_interpreter('meep',None,base))

    def test_real_adapter_identity_formats_keep_platform(self):
        for solver,target,device in [
            ('meep','cpu','CPU'),('fdtdx','cpu','cpu:0'),('fdtdx','gpu','cuda:0'),
            ('fourier-modal','gpu','cuda:0 / NVIDIA GeForce RTX 3080 Ti Laptop GPU'),
            ('beamz','gpu','GPU / BeamZ JAX'),('angular-spectrum','gpu','NVIDIA Tesla V100'),
            ('angular-spectrum','cpu','CPU / NumPy'),('mpb','cpu','CPU / MPB')]:
            cfg={'solver':solver,'device':target}
            with self.subTest(cfg=cfg):
                self.assertTrue(native_target_matches(cfg,{'actual_device':device,'requested_device':target}))
                self.assertFalse(native_target_matches(cfg,{'actual_device':device,'requested_device':'unknown'}))
                self.assertFalse(native_target_matches(cfg,{'solver':'different','actual_device':device}))
                self.assertFalse(native_target_matches(cfg,{'actual_device':'cpu-invalid'}))
                self.assertFalse(native_target_matches(cfg,{'actual_device':'cudafallback'}))
                self.assertFalse(native_target_matches(cfg,{'actual_device':'cuda:0' if target=='cpu' else 'CPU'}))

    def test_manager_rejects_native_exit_zero_with_wrong_actual_target(self):
        cfg=WaveguideConfig().model_dump()
        env={'actual_device':'cuda:0','config':cfg,'solver':cfg['solver'],'device':cfg['device']}
        with tempfile.TemporaryDirectory() as tmp:
            manager=JobManager(Path(tmp))
            def command(unused,directory):
                code=("import json,sys; from pathlib import Path; import numpy as np; p=Path(sys.argv[1]); "
                      "np.savez(p/'arrays.npz',u=np.ones(2)); (p/'metadata.json').write_text(sys.argv[2])")
                return [sys.executable,'-c',code,str(directory),json.dumps(env)]
            try:
                with patch.object(manager,'_command',side_effect=command):
                    job=manager.submit(cfg)
                    for _ in range(150):
                        result=manager.get(job['id'])
                        if result['status'] not in ('queued','running'):break
                        time.sleep(.02)
                self.assertEqual(result['status'],'failed')
                self.assertIn('execution target',result['error'])
            finally:manager.shutdown()

    def test_invalid_recorded_reference_device_cannot_qualify_a_replay(self):
        cfg=WaveguideConfig().model_dump()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);src=root/'src';src.mkdir();bundle=root/'bundle'
            (src/'config.json').write_bytes(canonical_bytes(cfg))
            meta={'config':cfg,'versions':{'meep':'fixture'},'actual_device':'cuda:0'}
            (src/'metadata.json').write_bytes(canonical_bytes(meta))
            np.savez(src/'arrays.npz',field=np.ones(2))
            with zipfile.ZipFile(io.BytesIO(study_bundle(cfg,src))) as a:a.extractall(bundle)
            (src/'metadata.json').write_bytes(canonical_bytes({**meta,'actual_device':'CPU'}))
            with patch('backend.reproduction_runtime.BUNDLE',bundle):
                report=compare_results(src)
                self.assertTrue(report['all_arrays_exact']);self.assertFalse(report['reference_target_verified'])
                self.assertFalse(report['passed'])

    def test_empty_native_output_cannot_pass_an_identity_replay(self):
        cfg=WaveguideConfig().model_dump();meta={'config':cfg,'actual_device':'CPU','versions':{}}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'source';source.mkdir()
            (source/'metadata.json').write_bytes(canonical_bytes(meta))
            (source/'config.json').write_bytes(canonical_bytes(cfg))
            np.savez(source/'arrays.npz')
            dest=root/'bundle'
            with zipfile.ZipFile(io.BytesIO(study_bundle(cfg,source))) as a:a.extractall(dest)
            with patch('backend.reproduction_runtime.BUNDLE',dest):
                report=compare_results(source)
                self.assertFalse(report['physical_results_passed']);self.assertFalse(report['passed'])

    def test_replay_checks_full_native_configuration_and_reference_inventory(self):
        cfg=WaveguideConfig().model_dump()
        meta={'config':cfg,'solver':'meep','actual_device':'CPU','versions':{'meep':'fixture'}}
        with tempfile.TemporaryDirectory() as scratch:
            base=Path(scratch);orig=base/'original';out=base/'computed';bundle=base/'bundle'
            for p in (orig,out):
                p.mkdir();(p/'config.json').write_bytes(canonical_bytes(cfg))
                (p/'metadata.json').write_bytes(canonical_bytes(meta));np.savez(p/'arrays.npz',field=np.ones(2))
            with zipfile.ZipFile(io.BytesIO(study_bundle(cfg,orig))) as z:z.extractall(bundle)
            with patch('backend.reproduction_runtime.BUNDLE',bundle):
                self.assertTrue(compare_results(out)['passed'])
                wrong={**cfg,'core_index':cfg['core_index']+.1}
                (out/'metadata.json').write_bytes(canonical_bytes({**meta,'config':wrong}))
                report=compare_results(out)
                self.assertTrue(report['all_arrays_exact']);self.assertFalse(report['metadata_config_preserved'])
                self.assertFalse(report['passed']);self.assertFalse(report['physical_results_passed'])
                (bundle/'reference').rename(base/'absent-reference')
                with self.assertRaises((ValueError,FileNotFoundError)):compare_results(out)
            with zipfile.ZipFile(io.BytesIO(study_bundle(cfg))) as z:z.extractall(base/'design')
            with patch('backend.reproduction_runtime.BUNDLE',base/'design'):
                self.assertEqual(compare_results(out)['status'],'no_reference')


class MeasuredSweepLineage(unittest.TestCase):
    def setUp(self):
        project=example_periodic_project('tm').model_dump()
        self.study=project['studies'][0]['id']
        axes=[{'parameter':'incidence_deg','values':[-4.,6.]},{'parameter':'size.x','objects':['layer-1'],'values':[.49,.519]}]
        self.plan=sweep_plan({'project':project,'axes':axes},self.study)

    def test_plan_hash_and_case_order(self):
        p=self.plan;rows=p['cases']
        def check(cases,axes=None,sampling=None):
            return check_plan_identity(p['plan_sha256'],p['study_id'],axes or p['axes'],sampling or p['sampling'],cases)
        check(rows)
        for variant in (rows[::-1],rows[:-1],[],[rows[0],rows[0],*rows[2:]]):
            with self.subTest(len=len(variant)),self.assertRaises(ValueError):check(variant)
        with self.assertRaises(ValueError):check(rows,axes=p['axes'][::-1])
        with self.assertRaises(ValueError):check(rows,sampling={'kind':'independent-uniform','seed':88})
        bad=copy.deepcopy(rows);bad[0]['config_sha256']=bad[1]['config_sha256']
        with self.assertRaises(ValueError):check(bad)

    def test_physical_labels_checked_for_both_axes(self):
        p=self.plan;c=p['cases'][0];project=normalize_project(c['project'])
        cfg=project.compile(self.study).model_dump();_,origin=snapshot(project,self.study)
        def check(case,inputs=c['project'],config=cfg,link=origin):
            return check_case_inputs(p['axes'],case,inputs,config,link)
        check(c)
        for coords in ([6.,.49],[-4.,.519],[],[True,.49]):
            with self.subTest(coords=coords),self.assertRaises(ValueError):check({**c,'coordinates':coords})
        with self.assertRaises(ValueError):check(c,link={**origin,'study_id':'absent'})
        with self.assertRaises(ValueError):check(c,link={**origin,'sha256':'f'*64})
        with self.assertRaises(ValueError):check(c,config={**cfg,'device':'gpu'})

    def test_historical_unrounded_periodic_geometry_verifies_exactly(self):
        project=example_periodic_project('tm')
        cfg=project.compile().model_dump()
        historical=copy.deepcopy(cfg)
        for data,box in zip(historical['layers'],project.geometry['objects'],strict=True):
            data.update(thickness_um=box['size']['z'],fill=box['size']['x']/cfg['period_um'],
                        centre_fraction=box['position']['x']/cfg['period_um'])
        self.assertNotEqual(cfg,historical)
        payload,origin=snapshot(project,project.studies[0].id)
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp);(target/'project.json').write_bytes(payload)
            self.assertEqual(_project_file(target,origin,historical)['sha256'],origin['sha256'])
            self.assertEqual(_project_file(target,origin,cfg)['sha256'],origin['sha256'])
            altered=copy.deepcopy(historical)
            altered['layers'][0]['thickness_um']=float(np.nextafter(historical['layers'][0]['thickness_um'],np.inf))
            with self.assertRaises(ValueError):_project_file(target,origin,altered)

    def test_parametric_component_coordinate_matches_its_canonical_recipe(self):
        path=Path(__file__).resolve().parents[1]/'examples'/'parametric-gap.isophotonix.json'
        doc=json.loads(path.read_text());study=doc['studies'][0]['id']
        ids=[component['id'] for component in doc['geometry']['components']]
        axes=[{'parameter':'component.width_um','objects':ids,'values':[.625,.75]}]
        plan=sweep_plan({'project':doc,'axes':axes},study)
        for row in plan['cases']:
            variant=normalize_project(row['project']);_,origin=snapshot(variant,study)
            cfg=variant.compile(study).model_dump()
            check_case_inputs(plan['axes'],row,row['project'],cfg,origin)
            with self.assertRaisesRegex(ValueError,'physical project'):
                check_case_inputs(plan['axes'],{**row,'coordinates':[.7]},row['project'],cfg,origin)

    def test_random_trial_identity_and_exact_coordinates(self):
        project=example_periodic_project('tm').model_dump()
        axes=[{'parameter':'incidence_deg','values':[-4.,6.]}]
        p=sweep_plan({'project':project,'axes':axes,'sampling':{'seed':15,'count':4}},self.study)
        check_plan_identity(p['plan_sha256'],self.study,p['axes'],p['sampling'],p['cases'])
        for c in p['cases']:
            d=normalize_project(c['project']);_,origin=snapshot(d,self.study)
            check_case_inputs(p['axes'],c,c['project'],d.compile(self.study).model_dump(),origin)


if __name__=='__main__':
    unittest.main()
