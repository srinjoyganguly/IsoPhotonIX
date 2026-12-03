"""A native Ey replay must keep its actual normalization, field identity and nonnegative diagnostics."""
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from backend.fdfd_results import acquire, read_arrays


@unittest.skipUnless(find_spec("scipy"), "Native sparse SciPy worker required.")
class FrequencyDomainResultIntegrity(unittest.TestCase):
    def test_receipt_labels_and_nonnegative_native_diagnostics(self):
        source = dict(study_type="periodic-fdfd",schema_version=16,solver="fdfd",device="cpu",
                      period_um=1.,cells_per_period=32,incidence_deg=15.,top_index=1.,bottom_index=1.4,
                      wavelength_um=[1.55],field_wavelength_index=0,
                      layers=[dict(thickness_um=.18,fill=.55,ridge_index=2.,groove_index=1.,centre_fraction=.12)])
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            measured = acquire(source,folder)
            self.assertTrue(read_arrays(folder,source,measured)["valid_bin"][0])
            controls = {"field_component":"Hy","field_units":"volts per metre","precision":"complex64",
                        "dimensions":"3D","normalization":"unit incident intensity","device_name":"NVIDIA",
                        "boundaries":{"depth":"periodic","x":"absorbing","y":"invariant"}}
            for key,value in controls.items():
                with self.subTest(key=key), self.assertRaisesRegex(ValueError,"conventions"):
                    read_arrays(folder,source,{**measured,key:value})
            for key in ("relative_residual","flux_imbalance"):
                for value in (-1e-12,True,False,float("nan"),float("inf"),"0.0"):
                    invalid=deepcopy(measured)
                    invalid[key][0]=value
                    with self.subTest(key=key,value=value), self.assertRaisesRegex(ValueError,"diagnostic"):
                        read_arrays(folder,source,invalid)
