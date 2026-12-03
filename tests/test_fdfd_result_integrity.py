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

    def test_evanescent_field_with_zero_flux_and_cpu_timing(self):
        import hashlib
        import numpy as np
        source = dict(study_type="periodic-fdfd",schema_version=16,solver="fdfd",device="cpu",
                      period_um=.8,cells_per_period=32,incidence_deg=-41.,top_index=2.25,bottom_index=1.,
                      wavelength_um=[1.55],field_wavelength_index=0,
                      layers=[dict(thickness_um=.23,fill=.7,ridge_index=2.25,groove_index=2.25)])
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            native = acquire(source,folder)
            arrays = read_arrays(folder,source,native)
            zeroth = list(arrays["orders"]).index(0)
            self.assertGreater(abs(arrays["t"][0,zeroth]),0.1)
            self.assertEqual(arrays["power_t"][0,zeroth],0.)
            for seconds,wall,event in [(1.,1.,.1),(-1.,-1.,None),(1.,2.,None),(0.,False,None)]:
                record = {**native,"total_seconds":seconds,
                          "timings":{"synchronized_solver_wall_s":wall,"cuda_event_elapsed_seconds":event}}
                with self.subTest(seconds=seconds,wall=wall,event=event), self.assertRaisesRegex(ValueError,"CPU timing"):
                    read_arrays(folder,source,record)
            for key,order,falsified in [("power_t",0,5e-12),("power_r",1,-5e-12)]:
                altered = {**arrays,key:arrays[key].copy()}
                altered[key][0,list(arrays["orders"]).index(order)] = falsified
                path = folder/"arrays.npz"
                np.savez_compressed(path,**altered)
                record = {**native,"array_sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
                with self.subTest(key=key,order=order), self.assertRaisesRegex(ValueError,"Outgoing FDFD powers"):
                    read_arrays(folder,source,record)

    def test_active_material_endpoints_and_nonzero_limits(self):
        import numpy as np
        from backend.fdfd_geometry import native_cell
        from backend.fdfd_periodic import material_grid
        from scripts.qualify_fdfd_active_material import setup
        first = material_grid(native_cell(setup(0.,8.,2.25,.37)))[2]
        second = material_grid(native_cell(setup(1.,2.25,8.,-.37)))[2]
        np.testing.assert_array_equal(first,second)
        for conf in (setup(np.nextafter(0.,1.),8.,2.25),setup(np.nextafter(1.,0.),2.25,8.),
                     {**setup(0.,8.,2.25),"top_index":8.},{**setup(1.,2.25,8.),"bottom_index":8.}):
            with self.assertRaisesRegex(ValueError,"shortest material wavelength"):
                native_cell(conf)
