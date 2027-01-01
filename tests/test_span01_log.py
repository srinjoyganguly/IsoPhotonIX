"""Allocation errors stay visible even when a retry returns normally."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
from scripts.audit_span01 import identical, signals


class Guard(unittest.TestCase):
    def test_reported_oom_on_success(self):
        log="Saved native step 10001/16667 with 300.001 s synchronized propagation.\n"
        err="Failed to allocate device memory of 4.00GiB: CUDA_ERROR_OUT_OF_MEMORY\n"
        timing="Exit status: 0\n"
        expected=[({"end":10001,"performance":{"synchronized_step_seconds":300.0011}},16667)]
        self.assertEqual(signals(log,timing,expected),[])
        for text in ("cudaErrorMemoryAllocation","cudaMalloc failed","failed to alloc",
                     "std::bad_alloc","CUBLAS_STATUS_ALLOC_FAILED","insufficient memory"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                signals(text+"\n"+log,timing,expected)
        self.assertEqual(signals(err+log,timing,expected,True),[err.strip()])
        for body,wall in [(err+log,timing),("RESOURCE_EXHAUSTED\n"+log,timing),
                          (log,"Exit status: 1"),(log,""),("",timing),(log+log,timing)]:
            with self.assertRaises(ValueError):
                signals(body,wall,expected)

    def test_unchanged_launch(self):
        from scripts.audit_span01 import reconcile
        record=dict(steps=13,wall_seconds=1.5,acquisition_id="id")
        log="span-wide device end 13 process seconds 1.5\n"
        def check(r=record,s=1.5,text=log):
            reconcile(r,record,s,text,"span-wide","device")
        check()
        for kw in (dict(r=dict(record,acquisition_id="other")),dict(s=-1),dict(s=1.4),
                   dict(text=""),dict(text=log*2),dict(text=log.replace("13","12"))):
            with self.assertRaises(ValueError):
                check(**kw)

    def test_all_windows_and_signed_zero(self):
        with tempfile.TemporaryDirectory() as td:
            first,second=[Path(td)/(n+".npz") for n in ("a","b")]
            np.savez(first,upper=[[-0.],[1.]],output=[3])
            np.savez(second,upper=[[+0.],[1.]],output=[3])
            result=identical(first,second)
            self.assertFalse(result["upper"]["same"])
            self.assertTrue(result["output"]["same"])
            diff=result["upper"]["difference"]
            self.assertEqual(diff["changed_bits_in_elements"],1)
            self.assertEqual(diff["unequal_values"],0)
            from scripts.audit_span01 import difference
            x=np.ones(65537,dtype=np.float32)
            y=x.copy()
            y[-1]=np.nextafter(x[-1],np.float32(2))
            record=difference(x,y)
            self.assertEqual(record["unequal_values"],1)
            self.assertEqual(record["max_abs_change"],2**-23)
            self.assertTrue(difference(x,y.astype(float))["incompatible"])
            np.savez(second,output=[3])
            with self.assertRaises(ValueError):
                identical(first,second)

    def test_shared_nodes_only(self):
        from scripts.fields_span01 import differences
        def grid(n):
            a=np.ones((5,6,3,2*n),complex)
            return dict(upper_x_edges_um=np.arange(4),upper_y_edges_um=np.arange(-n,n+1),
                        port_y_edges_um=np.arange(4),port_z_edges_um=np.arange(3),
                        wavelength_um=np.arange(5),reference=a,device=a.copy(),
                        guide=np.ones((5,6,3,2),complex))
        a,b=grid(2),grid(4)
        b["device"][...,:2]=-100
        b["reference"][:,:3]*=1j
        d=differences(a,b)
        self.assertTrue(all(not any(row) for name,row in d.items() if name!="referenceE"))
        np.testing.assert_allclose(d["referenceE"],np.sqrt(2))
        b["upper_y_edges_um"][3]=1
        self.assertRaises(AssertionError,differences,a,b)
