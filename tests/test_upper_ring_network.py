import unittest
import numpy as np
from scripts.upper_ring_network import identify,holdout,passive_metric,projective_sine


class UpperNetworkChecks(unittest.TestCase):
    def test_independent_complex_drives_recover_signed_matrix(self):
        s=np.array([[.10+.03j,.73-.08j],[.71+.04j,.035-.05j]])
        a=np.array([[1.3+.2j,-.06+.1j],[.18j,.84-.13j]])
        g=np.array([.012+.03j,-.021j])
        outcome=identify(a,s@a,g);self.assertTrue(outcome['acquisition_gate'] and outcome['passivity_gate'])
        np.testing.assert_allclose(outcome['U'],s,atol=3e-16)
        changed=a*np.array([.3+.4j,3.-5.j])
        np.testing.assert_allclose(identify(changed,s@changed,g)['U'],s,atol=3e-16)
        held=np.array([.4+.3j,.5-.9j])
        self.assertTrue(holdout(s,held,s@held,a)['qualified'])
        self.assertFalse(holdout(s,held,s@held+1,a)['qualified'])

    def test_energy_uses_correct_complex_sign_and_row_direction(self):
        u=np.array([[.2j,.67+.27j],[-.39+.46j,.04+.11j]]);cross=np.array([.17j,-.14+.09j])
        g=np.diag(cross);q=np.eye(2)-u.conj().T@u+g@u+u.conj().T@g.conj().T
        np.testing.assert_allclose(passive_metric(u,cross),np.linalg.eigvalsh(q))
        for a in (np.array([1,.3+.7j]),np.array([-.3j,.9])):
            b=u@a
            physical=sum(abs(a)**2-abs(b)**2+2*np.real(a.conj()*cross*b))
            self.assertAlmostEqual(physical,np.vdot(a,q@a).real)
        self.assertFalse(identify(np.eye(2),2*np.eye(2),np.zeros(2))['passivity_gate'])

    def test_weak_or_collinear_illuminations_do_not_establish_identifiability(self):
        a=np.array([[1,.5],[.1,.05]])
        self.assertFalse(identify(a,a,[0,0])['usable'])
        self.assertFalse(identify(np.diag([1,.05]),np.eye(2),[0,0])['acquisition_gate'])
        self.assertFalse(holdout(np.eye(2),np.array([.9j,0]),np.array([.9j,0]),np.eye(2))['qualified'])
        self.assertAlmostEqual(projective_sine(np.array([1j,0]),np.array([-1+2j,0])),0.)


class FailedExcitationChecks(unittest.TestCase):
    def test_zero_external_or_remote_excitation_is_undefined(self):
        from scripts.qualify_ring_upper_response import observations_at,matrices_at,SIDES
        missing={'left':(np.zeros((3,1)),)}
        samples,cross=observations_at(0,0,0,{'left':(None,{})},{},missing)
        self.assertFalse(samples['left']['east']['usable'])
        self.assertTrue(np.isnan(cross).all())
        drives=('left','right','holdout');a=np.eye(2)
        # A finite reflected wave on a held-out input with no incoming flux cannot certify prediction.
        projections={}
        for j,drive in enumerate(drives):
            projections[drive]={side:{'usable':True,'c':(0. if j==2 else a[i,j],.4)}
                                for i,side in enumerate(SIDES)}
        sample=matrices_at(drives,projections,np.zeros(2),'c')
        self.assertFalse(sample['usable'])
        self.assertFalse(sample['holdout']['qualified'])
        self.assertFalse(identify(1+1j,np.eye(2),np.zeros(2))['usable'])
        self.assertFalse(holdout(np.eye(2),np.ones(2),[np.nan,0],np.eye(2))['qualified'])


class MeasuredFieldNetwork(unittest.TestCase):
    def test_curved_field_mixture_to_intervention_and_failed_remote_control(self):
        from scripts.loaded_ring_direction_analysis import norm_flux
        from scripts.upper_ring_network import measure_tangent
        from scripts.qualify_ring_upper_response import CROPS,WINDOWS,STUDIES,matrices_at,qualify_family,compare,SIDES
        x,z=np.meshgrid(np.linspace(-.6,.6,14),np.linspace(-.4,.4,16),indexing='ij')
        p=np.exp(-3*x*x-4*z*z);ez=(.1+.18j)*p
        def mode(sign,phase):
            profile=np.array([p,ez,sign*1.8*ez,-sign*1.8*p])
            axial=np.exp(1j*(sign*np.array([-.25,0,.25])*7.7+phase))
            return axial[:,None,None,None]*profile/np.sqrt(abs(norm_flux(profile)))
        refs={s:(mode(1,.4+i*.2),mode(-1,-.6-i*.1)) for i,s in enumerate(SIDES)}
        original=np.array([[.04+.01j,.65+.07j],[.62+.09j,-.04+.015j]])
        change=np.array([[.17+.01j,-.08-.03j],[-.06+.02j,-.17+.02j]])
        illum=(np.array([1,.04+.08j])*(.45+.93j),np.array([.1-.14j,1])*(-1.8+.27j),np.array([.6+.4j,.5-.2j]))
        for bad in (False,True):
            ranges={};external={};cross=np.zeros(2,complex)
            for name,cases in STUDIES.items():
                system=original+(change if name=='dual' else 0)
                for case,input_wave in zip(cases,illum):
                    out=system@input_wave
                    if bad and case=='bare-notch-left':out=out+np.array([.12j,-.14])
                    ranges[case]={}
                    for i,side in enumerate(SIDES):
                        f,b=refs[side];field=input_wave[i]*f+out[i]*b
                        r=measure_tangent(field,f,b);self.assertTrue(r['healthy'])
                        cross[i]=r['cross'];ranges[case][side]=r
                    external[case]=(np.ones((3,1),complex),np.ones((3,1)),{})
            pt={'samples':ranges}
            for name,cases in STUDIES.items():
                pt[name]={title:matrices_at(cases,ranges,cross,field) for title,field in
                    [('power_form','flux_coefficients'),('positive_joint','positive_coefficients')]}
            points={(crop,w):pt for crop in CROPS for w in WINDOWS}
            fits={n:qualify_family(n,points,external,0) for n in STUDIES}
            estimate=compare(fits);np.testing.assert_allclose(estimate['delta_U'],change,atol=1e-14)
            self.assertEqual(estimate['qualified'],not bad)
            for side,v in estimate['by_side'].items():
                self.assertEqual(v['classification'],'unresolved' if bad else 'upper bus intervention dominates')


class GuidedTransferChecks(unittest.TestCase):
    def test_signed_upper_work_and_heldout_guided_outputs(self):
        from scripts.upper_ring_guide_transfer import qualify
        from scripts.qualify_ring_upper_response import SIDES,STUDIES
        a=np.array([[1,.12j],[.08+.03j,.95]])
        trial=np.array([.7+.2j,.4-.1j])
        u=np.array([[.12+.02j,.57+.1j],[.62-.08j,-.12j]])
        cross=np.array([.03-.01j,.04j])
        co=np.array([[.32,.03+.01j],[.04j,-.16+.28j]])
        ci=np.array([[.001,-.002j],[.002+.001j,-.003]])
        trained=identify(a,u@a,cross);trained['training_inputs']=a
        trained['holdout']=holdout(u,trial,u@trial,a);trained['holdout']['input']=trial
        measurements={};ext={}
        for j,(name,v) in enumerate(zip(STUDIES['dual'],[a[:,0],a[:,1],trial])):
            b=u@v;measurements[name]={}
            for i,side in enumerate(SIDES):
                net=abs(v[i])**2-abs(b[i])**2+2*(v[i].conj()*cross[i]*b[i]).real
                measurements[name][side]=dict(direct_central_net=net,primary_central_reconstructed=net,positive_central_reconstructed=net)
            ext[name]=[None,None]
            for t in (co,ci):ext[name].append({n:np.tile((t@v)[i],(3,1)) for i,n in enumerate(('upper_left','upper_right'))})
        points={(c,w):{'g_cross':cross,'samples':measurements,'dual':{'power_form':trained,'positive_joint':trained}}
                for c in (0,4) for w in range(3)}
        answer,_=qualify(points,ext,0,True)
        self.assertTrue(answer['qualified']);np.testing.assert_allclose(answer['Cout'],co,atol=1e-14)
        self.assertLess(answer['max_signed_power_algebraic_error'],1e-14)
        ext['dual-notch-left'][2]['upper_left']+=.14
        bad,_=qualify(points,ext,0,True)
        self.assertFalse(bad['qualified']);self.assertFalse(bad['gates']['resolved_next_drive'])


class LorentzChecks(unittest.TestCase):
    def test_unconjugated_field_reaction_sign_and_bilinearity(self):
        from scripts.upper_ring_reciprocity import reaction,terminal_reaction
        from scripts.loaded_ring_direction_analysis import norm_flux
        ex=np.ones((8,6));ez=.3*ex
        f=np.array([ex,ez,1.7*ez,-1.7*ex]);f=f/np.sqrt(norm_flux(f))
        b=f.copy();b[2:]*=-1
        self.assertAlmostEqual(reaction(f,b),-2.)
        self.assertAlmostEqual(reaction(b,f),+2.)
        self.assertAlmostEqual(abs(reaction((.2+.3j)*f,(-.5+.6j)*b)-(-2)*(.2+.3j)*(-.5+.6j)),0.)
        self.assertEqual(terminal_reaction(np.array([1.]),np.array([0]),np.array([0]),np.array([1.])), -2.)

    def test_independent_reference_phases_and_direct_determinant(self):
        from scripts.upper_ring_reciprocity import weighted_cross
        u=np.array([[.05j,.63+.1j],[.63+.1j,.04]])
        a=np.array([[.97+.2j,.07],[.11j,.8-.3j]])
        for alpha,beta in [(np.zeros(2),np.zeros(2)),(np.array([.4,-1.2]),np.array([.25,-.9]))]:
            phase_in=np.exp(1j*alpha);phase_out=np.exp(1j*beta)
            uu=np.diag(1/phase_out)@u@np.diag(phase_in);weights=-2*phase_in*phase_out
            wc=weighted_cross(uu,weights)
            np.testing.assert_allclose(wc[0],wc[1],atol=1e-14)
            incoming=np.diag(1/phase_in)@a;outgoing=uu@incoming
            pair=sum(weights*(incoming[:,0]*outgoing[:,1]-outgoing[:,0]*incoming[:,1]))
            self.assertLess(abs(pair-np.linalg.det(incoming)*(wc[0]-wc[1])),1e-14)
