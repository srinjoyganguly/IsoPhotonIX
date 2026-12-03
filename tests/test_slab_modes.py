from copy import deepcopy
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from backend.project import normalize_project
from backend.slab_mode_theory import dispersion,profile
from backend.slab_modes import SlabModeStudy,example_modes


class SlabModeTests(unittest.TestCase):
    def setUp(self):
        self.cfg=example_modes().model_dump()

    def test_parity_intervals_and_exact_cutoff(self):
        n,nc,d=2.,1.44,1.
        cutoff=d*math.sqrt(n*n-nc*nc)
        for pol in ('TE','TM'):
            self.assertIsNone(dispersion(cutoff,2,n,nc,d,pol))
            self.assertIsNone(dispersion(cutoff+.01,2,n,nc,d,pol))
            modes=[dispersion(cutoff-.1,k,n,nc,d,pol) for k in range(3)]
            self.assertGreater(modes[0][0],modes[1][0]);self.assertGreater(modes[1][0],modes[2][0])
            for k,(_,h,alpha) in enumerate(modes):
                v=profile(np.array([-.7,-.1,.1,.7]),k,d,h,alpha)
                self.assertTrue(np.allclose(v,(-1)**k*v[::-1]))

    def test_geometry_and_wavelength_admission(self):
        for mutation in (
            lambda c:c['geometry']['objects'][0]['size'].update(x=3.9),
            lambda c:c.update(device='gpu'),lambda c:c.update(wavelength_um=[1.5,1.4]),
            lambda c:c.update(cladding_index=2.0),lambda c:c.update(mode_count=6),
            lambda c:c['geometry']['objects'][0]['position'].update(y=.01)
        ):
            cfg=deepcopy(self.cfg);mutation(cfg)
            with self.assertRaises(ValueError):SlabModeStudy.model_validate(cfg)
        project=normalize_project(self.cfg)
        self.assertEqual(project.studies[0].settings.solver,'mpb')

    def test_certificate_detects_changed_physics(self):
        # Test native arrays only when the optional MPB interpreter is present.
        import subprocess
        from backend.runtime import interpreter
        native=Path(interpreter('meep','cpu'))
        if not native.is_file() or subprocess.run([native,'-c','from meep import mpb'],capture_output=True).returncode:
            self.skipTest('Optional native MPB unavailable.')
        from backend.slab_mode_results import read_modes
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp);cfg=deepcopy(self.cfg);cfg.update(wavelength_um=[1.05,1.55],resolution=32)
            (directory/'config.json').write_text(json.dumps(cfg))
            script='import json,sys;from pathlib import Path;from backend.slab_mode_results import acquire;p=Path(sys.argv[1]);c=json.loads((p/"config.json").read_bytes());(p/"metadata.json").write_text(json.dumps(acquire(c,p)))'
            subprocess.run([native,'-c',script,tmp],check=True,capture_output=True)
            metadata=json.loads((directory/'metadata.json').read_bytes())
            archive=read_modes(directory,cfg,metadata)
            self.assertTrue(archive['computed'][0,2]);self.assertFalse(archive['computed'][1,2])
            for key,index in [('profile_gram',(0,1,0)),('qualified',(0,0)),('analytic_neff',(0,0)),('analytic_profile',(0,0,0)),('magnetic',(0,0,100,1))]:
                altered={name:a.copy() for name,a in archive.items()}
                if key=='qualified':altered[key][index]=not altered[key][index]
                else:altered[key][index]+=1.
                np.savez_compressed(directory/'arrays.npz',**altered)
                with self.assertRaises(ValueError,msg=key):read_modes(directory,cfg,metadata)
            np.savez_compressed(directory/'arrays.npz',**archive)
            metadata['reasons'][1][2]='resolved'
            with self.assertRaises(ValueError):read_modes(directory,cfg,metadata)
