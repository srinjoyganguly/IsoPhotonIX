"""Measured-material assignment preserves independent source data, recipes, and existing layouts."""
from copy import deepcopy
import unittest

from backend.component_library import build_component
from backend.library_layout import place_component
from backend.material_fit import assign_fitted_material,example_table,original_material,ridge_from_fit
from backend.project import new_project,normalize_project


class MeasuredLibraryTests(unittest.TestCase):
    def setUp(self):
        self.source={'table':example_table('green-300K')}
        self.geometry=build_component('directional_coupler')['geometry']
        self.project=new_project('Measured coupler',self.geometry)
        self.members=self.geometry['components'][0]['object_ids']

    def test_preserves_recipe_for_regeneration_and_idempotent_import(self):
        updated=assign_fitted_material(self.project,self.source,self.members)
        mat=updated.material_library[0].material_id
        scene=updated.geometry
        self.assertEqual([o['id'] for o in scene['objects']],self.members)
        self.assertEqual(scene['components'][0]['material_id'],mat)
        self.assertTrue(all(o['material_id']==mat for o in scene['objects']))
        self.assertEqual(self.project.geometry,self.geometry)
        self.assertEqual(assign_fitted_material(updated,self.source,self.members),updated)
        component=scene['components'][0]
        regenerated=place_component(scene,component['family'],component['parameters'],component['placement'],None,component['id'],False)
        self.assertTrue(all(o['material_id']==mat for o in regenerated['geometry']['objects']))
        self.assertTrue(original_material(normalize_project(updated.model_dump()),mat)['current_material_matches_original'])

    def test_blocks_partial_recipes_missing_ids_collisions_and_failed_opt_in(self):
        for invalid in ([self.members[0]],['missing'],self.members+[self.members[0]],[]):
            with self.assertRaises(ValueError):
                assign_fitted_material(self.project,self.source,invalid)
        with self.assertRaisesRegex(ValueError,'held-out'):
            assign_fitted_material(self.project,{'table':example_table()},self.members)
        assigned=assign_fitted_material(self.project,self.source,self.members)
        edited=deepcopy(assigned.model_dump())
        edited['geometry']['materials'][-1]['notes']+=' Edited.'
        with self.assertRaisesRegex(ValueError,'edited'):
            assign_fitted_material(edited,self.source,self.members)
        with self.assertRaisesRegex(ValueError,'unique ID'):
            normalize_project({**assigned.model_dump(),'material_library':2*assigned.model_dump()['material_library']})

    def test_ridge_starter_requires_physical_admission_and_explicit_route(self):
        for target in ('meep/cpu','fdtdx/cpu','fdtdx/gpu'):
            with self.subTest(target=target):
                project=ridge_from_fit(self.source,target=target)
                cfg=project.compile()
                self.assertEqual(cfg.solver+'/'+cfg.device,target)
                self.assertEqual(cfg.wavelength_um,.95)
                self.assertEqual(cfg.field_probe_um.x,.18)
                self.assertTrue(original_material(project)['current_material_matches_original'])
        for kwargs in ({'target':'meep/gpu'},{'target':'fdtdx/gpu','wavelength_um':1.55}):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):
                ridge_from_fit(self.source,**kwargs)

    def test_jellison_ridge_requires_explicit_override_and_samples_the_fit(self):
        inputs = {'table': example_table('jellison-room-temperature')}
        for target in ('meep/cpu', 'fdtdx/cpu', 'fdtdx/gpu'):
            with self.subTest(target=target):
                with self.assertRaisesRegex(ValueError, 'held-out'):
                    ridge_from_fit(inputs, target=target, wavelength_um=.79)
                project = ridge_from_fit(inputs, target=target, wavelength_um=.79, allow_failed_fit=True)
                study = project.compile()
                self.assertEqual(study.resolution, 50)
                self.assertAlmostEqual(study.wavelength_um, .79)
                self.assertTrue(project.material_library[0].exploratory_override)
                self.assertEqual(study.solver + '/' + study.device, target)

    def test_two_independent_origins_and_legacy_solid_promotion(self):
        scene=deepcopy(self.geometry)
        scene['schema_version']=1
        del scene['materials'],scene['components']
        for o in scene['objects']:
            del o['material_id'],o['component_id']
        p=new_project('Legacy pair',scene)
        first=assign_fitted_material(p,self.source,[self.members[0]])
        both=assign_fitted_material(first,{'table':example_table()},[self.members[1]],allow_failed_fit=True)
        self.assertEqual(len(both.material_library),2)
        self.assertEqual([v.exploratory_override for v in both.material_library],[False,True])
        self.assertEqual(len({v.material_id for v in both.material_library}),2)
        for origin in both.material_library:
            self.assertTrue(original_material(both,origin.material_id)['current_material_matches_original'])
        self.assertEqual(both.geometry['components'],[])
        self.assertEqual(first.studies,p.studies)
        self.assertNotIn('material_library',p.model_dump())
