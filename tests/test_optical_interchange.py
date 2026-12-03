import hashlib
import unittest

from backend.compact_network import PHASE_CONVENTION
from backend.optical_touchstone import export_touchstone,import_touchstone
from backend.calibrated_network import reduce_hierarchy


def asymmetric():
    ports=[dict(name=n,outward=d,reference_plane_um=x,profile_id='TE',neff_real=[2.]*3,neff_imag=[0.]*3)
           for n,d,x in [('left','-x',-1.),('right','+x',1.)]]
    return dict(schema='isophotonix-compact-model',schema_version=1,name='Signed sample',basis_id='Ey',
                ports=ports,normalization='unit-modal-power',phase_convention=PHASE_CONVENTION,
                wavelength_um=[1.5,1.55,1.6],valid_bin=[True,False,True],
                s_real=[[[.1,.2],[.3,.4]],None,[[.5,.6],[.7,.8]]],
                s_imag=[[[0.,.03],[-.07,0.]],None,[[0.,.05],[-.02,0.]]],
                source={'kind':'analytical','label':'Deliberately unequal forward and reverse amplitudes'})


class OpticalInterchangeTests(unittest.TestCase):
    def test_touchstone_masks_complex_direction_and_external_two_port_order(self):
        model=asymmetric()
        raw,basis=export_touchstone(model)
        self.assertEqual(import_touchstone(raw,basis),model)
        with self.assertRaisesRegex(ValueError,'digest'):
            import_touchstone(raw+b'! changed\n',basis)
        text=raw.decode().replace('12_21','21_12')
        lines=text.splitlines()
        for i,line in enumerate(lines):
            if line[0].isdigit():
                f,*a=line.split()
                lines[i]=' '.join([f,*a[:2],*a[4:6],*a[2:4],*a[6:]])
        external=('\n'.join(lines)+'\n').encode('ascii')
        ref={**basis,'touchstone_sha256':hashlib.sha256(external).hexdigest()}
        self.assertEqual(import_touchstone(external,ref),model)

    def test_reduced_child_can_be_reused_and_preserves_its_native_planes(self):
        m=asymmetric()
        def pair(child):
            return dict(schema='isophotonix-circuit',schema_version=1,models={'unit':child},
                        instances=[dict(id=n,model='unit') for n in ('a','b')],
                        external_ports=[{'name':'left','endpoint':['a','left']},{'name':'right','endpoint':['b','right']}],
                        connections=[dict(a=['a','right'],b=['b','left'],length_um=0.)])
        first=reduce_hierarchy(pair(m),{'a':-1.,'b':1.})
        second=reduce_hierarchy(pair(first),{'a':-2.,'b':2.})
        self.assertEqual(second['valid_bin'],[True,False,True])
        self.assertEqual([p['reference_plane_um'] for p in second['ports']],[-4.,4.])
        self.assertIsNone(second['s_real'][1])
        with self.assertRaisesRegex(ValueError,'separation'):
            reduce_hierarchy(pair(m),{'a':-1.,'b':1.5})
