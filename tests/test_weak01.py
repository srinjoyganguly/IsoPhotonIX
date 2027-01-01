"""Small algebraic controls for the weak-channel studies. No native launcher."""
import gzip
import json
from itertools import product
from pathlib import Path
import unittest
import numpy as np
from scripts import fold_weak01 as z, phase_weak01 as q, flux_weak01 as u
from scripts import map_weak01 as m, parity_weak01 as p, review_register_weak01 as r


class WeakPort(unittest.TestCase):
    def test_registration_masks(self):
        # A vanishing mean error must not hide the opposite extreme shifts.
        vals = dict(zip(r.COORDS,[1,1.00006,.99994,1]))
        z = r.diameter(vals,1)
        self.assertAlmostEqual(z["mean"],1)
        self.assertTrue(all(z["index_mask"]))
        self.assertEqual(z["pair_mask"],[True,True,True,False,True,True])
        for invalid in ({},dict(vals,extra=1),dict(vals,**{"11":float("nan")})):
            with self.assertRaises(ValueError):
                r.diameter(invalid,1)

    def test_fourier_branch(self):
        for n in (10,11):
            e = np.zeros((n,n,3),complex)
            wave = np.exp(2j*np.pi*(n//2)*np.arange(n)/n)[:,None]
            e[:,:,2] = wave
            h = np.cross([1,n//2,0],e)
            rows = p.faraday(e,h,1,1,1/n)
            self.assertLess(rows[-1][0],1e-12)
            self.assertEqual(len(rows),2 if n==10 else 1)
            if n==10:
                self.assertGreater(rows[0][0],1)
                self.assertAlmostEqual(rows[0][1],1.)
        with self.assertRaises(ValueError):
            p.faraday(e,h*0,1,1,1/n)
        with self.assertRaises(ValueError):
            p.faraday(e[:1],h,1,1,1/n)

    def test_independent_boxes(self):
        for r,a,b in product((32,40),(.46,.5),(.46,.5)):
            for site in product((0,-.01,.004),(-.244,.233,.251,0),(-.11,.105,0)):
                expected = [m.reference(r,a,b,site,d) for d in range(3)]
                actual = m.diagonal(r,a,b,*site)
                np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-12)
                # Reflecting x and exchanging the leads preserves the local tensor.
                x,y,z = site
                np.testing.assert_allclose(actual,m.diagonal(r,b,a,-x,y,z),atol=1e-12,rtol=0)

    def test_interface_orientation(self):
        a,b = m.g.C,m.g.B
        parallel,normal = (a+b)/2,2*a*b/(a+b)
        for d,point in enumerate(((0,.24,0),(-1,.25,0),(-1,0,.11))):
            row = [parallel]*3
            row[d] = normal
            np.testing.assert_allclose(m.diagonal(80,.5,.46,*point),row,rtol=0,atol=1e-12)

    def test_components_share_positions(self):
        def sample(x,j):
            return np.array([x,j*x])
        np.testing.assert_array_equal(q.tangential(sample,2,3,5,-7),[[2,0],[3,3],[7,7],[5,0]])

    def test_interpolated_power(self):
        f = np.zeros((2,4,2,2),complex)
        f[:,0] = f[:,3] = np.array([1+1j,1-1j])[:,None,None]
        np.testing.assert_array_equal(u.paired(f,f.mean(axis=0),np.ones((2,2)),8),[0,0,8])
        with self.assertRaises(ValueError):
            u.paired(f,f.mean(axis=0),np.ones((2,2)),0)

    def test_signed_area(self):
        a,b = np.ones((10,13)),np.ones((9,14))
        self.assertEqual(u.staggered((a,b,b,2*a),[2,8,12],0,4),6)
        with self.assertRaises(ValueError):
            u.staggered((a,b,b,a),[2,8,10],0,4)

    def test_recover_unpaired_harmonic(self):
        for n in (8,9):
            c = (n+1)//2
            q = [1,c,c]
            # One vacuum plane wave with q dot E = 0.
            f = np.linalg.norm(q)
            s,t = np.indices((n,n))
            wave = np.exp(2j*np.pi*c*(s+t)/n)
            E = wave[...,None]*[0,1,-1]
            H = np.cross(q,E)/f
            result = z.assess(E,H,E,1,f,1)
            self.assertLess(result["native"]["faraday"],1e-12)
            self.assertLess(result["native"]["ampere"],1e-12)
            self.assertGreater(result["standard"]["faraday"],1)
            for count,value,error in result["axes"]:
                self.assertEqual(count,1)
                self.assertAlmostEqual(value,c)
                self.assertLess(error,1e-12)

    def test_registration_receipt(self):
        root = Path(__file__).resolve().parents[1]
        doc = root/"docs"/"verification"
        row = json.loads(gzip.decompress((doc/"register-weak01.json.gz").read_bytes()))
        self.assertEqual(row["plan"],m.g.digest(doc/"register-weak01.json"))
        self.assertEqual(row["worker"],m.g.digest(root/"scripts"/"register_weak01.py"))
        self.assertEqual(row["review"],m.g.digest(Path(r.__file__)))
        values = {k:row["cases"][k]["n"] for k in r.COORDS}
        for key,v in r.diameter(values,row["reference"]).items():
            self.assertEqual(row[key],v)
        self.assertEqual(sum(row["pair_mask"]),2)
        self.assertEqual(sum(row["index_mask"]),1)
        self.assertEqual(row["stopped"],[120,160])
        self.assertLess(abs(row["full_shift"]),1e-6)
        self.assertGreater(row["full_match"],.999999)
        for k in ("00","22"):
            self.assertGreater(abs(row["cases"][k]["shift"]),1e-6)
            self.assertFalse(row["cases"][k]["ok"])
        self.assertFalse(row["passed"])

    def test_preserve_pilot_failure(self):
        file = Path(__file__).resolve().parents[1]/"docs"/"verification"/"pilot-weak01.json.gz"
        row = json.loads(gzip.decompress(file.read_bytes()))
        self.assertLess(row["axes"]["rejected_overlap"],.95)
        self.assertGreater(row["axes"]["corrected"]["match"],.95)
        self.assertGreater(abs(row["pulse"]["native"]),.0002)
        self.assertLess(abs(row["pulse"]["yee"]),.0002)
        self.assertLess(np.max(abs(np.asarray(row["pulse"]["pairs"]))),1e-8)

    def test_projected_homogeneous_limit(self):
        from scripts import project_weak01 as spectral
        for n in (8,9):
            k,L,eps = .95,2.5,2.25
            op = spectral.setup(n,L,k,lambda x:x/eps)
            rng = np.random.default_rng(224)
            seed = rng.normal(size=(n,n,3))+1j*rng.normal(size=(n,n,3))
            mode = spectral.minimise(op,seed,[])
            _,_,f,power,err,edge = spectral.evaluate(op,mode)
            # Even-even magnetic parity excludes the transverse constant.
            self.assertAlmostEqual(f,np.sqrt((k**2+1/L**2)/eps),places=10)
            self.assertAlmostEqual(power,k/(eps*f),places=9)
            self.assertLess(err,1e-7)
            self.assertLess(edge,1e-10)

    def test_projection_retains_failed_index_gate(self):
        from scripts import project_weak01 as spectral
        doc = Path(__file__).resolve().parents[1]/"docs"/"verification"
        def receipt(name):
            return json.loads(gzip.decompress((doc/(name+"-weak01.json.gz")).read_bytes()))
        a,b,c = map(receipt,("parity","fold","project"))
        self.assertFalse(a["edge"])
        self.assertTrue(b["supported"])
        self.assertEqual(c["worker"],m.g.digest(Path(spectral.__file__)))
        self.assertEqual([x["n"] for x in c["pairs"]],[640,625])
        for old,new in zip(b["pairs"],c["pairs"]):
            self.assertEqual(old["n"],new["n"])
            self.assertTrue(z.evidence(old["even"],old["full"]))
            self.assertTrue(new["consistent"])
            self.assertLess(abs(new["delta"]),1e-6)
            self.assertGreater(new["match"],.999999)
            self.assertFalse(new["reference"])
            for key,error in zip(("even","full"),new["errors"]):
                row = new[key]
                self.assertLess(row["trace"][-1][-2],1e-7)
                self.assertGreater(row["trace"][-1][-1],.02)
                self.assertLess(abs(row["power"]-row["v"]),1e-8)
                self.assertAlmostEqual(error,row["n"]-receipt("register")["reference"])
                self.assertGreater(abs(error),8e-5)

    def test_separate_admission_and_convergence(self):
        p = Path(__file__).resolve().parents[1]/"docs"/"verification"/"map-weak01.json.gz"
        data = json.loads(gzip.decompress(p.read_bytes()))
        self.assertTrue(data["controls"])
        self.assertFalse(data["converged"])
        self.assertEqual(sum(v[0] for r0 in data["sites"] for v in r0["sites"]),24066)
        self.assertTrue(all(m.passed(row["sites"]) for row in data["sites"]))
        self.assertTrue(all(row["admitted"]==[1] for row in data["rows"]))
        self.assertTrue(all(abs(row["aperture"])<=8e-5 for row in data["rows"]))
        self.assertTrue(all(abs(v)>8e-5 for v in data["changes"]))

    def test_signed_modal_reaction(self):
        from scripts import modal_weak01 as a
        x = np.ones((8,7))/5
        y = np.zeros((7,8))
        basis = [x,y,y,x]
        a.check(basis)
        field = [1j*x,2*x.T,-2*x.T,1j*x]
        np.testing.assert_allclose(a.split(field,basis),[1j,0,5,4],atol=1e-13,rtol=0)
        bad = [x[:,:-1],y,y,x]
        with self.assertRaises(ValueError):
            a.cross(bad,basis)

    def test_modal_plane_shift(self):
        from scripts import modal_weak01 as a
        n = [1.5,1.47]
        phase = np.add.outer(n,n)*m.g.K
        matrix = np.array([[.01,.92j],[.92j,-.01]])*np.exp(1.25j*phase)
        def pair(v):
            return [[v.real,v.imag]]
        data = dict(straight=[dict(n=[v]) for v in n],
                    step=[dict(t=pair(matrix[1-i,i]),r=pair(matrix[i,i])) for i in (0,1)])
        face,far = a.face(data)
        np.testing.assert_allclose(face,[[.01,.92j],[.92j,-.01]],rtol=0,atol=1e-13)
        np.testing.assert_allclose(far,face*np.exp(20j*phase),rtol=0,atol=1e-13)

    def test_aligned_lead_series(self):
        from scripts import guide_weak01 as guide
        for r in guide.LEVELS:
            for L in (8,10):
                x = guide.axis(r,L,False)
                self.assertEqual(x[-1],L/2)
                self.assertTrue(np.all(np.diff(x)>0))
                for edge in (.11,.23,.25):
                    self.assertIn(edge,x)
        n = np.array([1.505,1.469])
        series = np.tile(n,(5,2,1))
        face = np.array([[.01,.967],[.967,-.01]])
        self.assertTrue(guide.evaluate(series,n,face)["limits"])
        series[-3,0,0] += .001
        out = guide.evaluate(series,n,face)
        self.assertFalse(out["limits"])
        self.assertGreater(out["propagation"][-2][0],.02)

    def test_guide_receipt(self):
        from scripts import guide_weak01 as lead
        path = Path("docs/verification")
        with gzip.open(path/"guide-weak01.json.gz") as f:
            out = json.load(f)
        with gzip.open(path/"vector-eme-weakgrid30.json.gz") as f:
            ref = json.load(f)["levels"][-1]
        x,y = np.array(ref["face_common"])
        sample = np.array([a["n"] for a in out["cases"][8:28]]).reshape(5,2,2)
        trial = lead.evaluate(sample,np.array(ref["beta"][0])/lead.g.K,x+1j*y)
        for key,val in trial.items():
            np.testing.assert_allclose(out[key],val,atol=1e-12,rtol=0)
        self.assertTrue(all(v["ok"] for v in out["cases"]))
        self.assertFalse(out["passed"])
        self.assertGreater(out["errors"][-1][0][1],8e-5)
        self.assertLess(np.max(np.abs(out["errors"][-1][1])),8e-5)

    def test_combined_extent(self):
        from scripts import extent_weak01 as box
        n = np.array([1.505,1.469])
        scan = np.tile(n,(3,3,1))
        alt = scan[1:].copy()
        face = np.array([[.01,.967],[.967,-.01]])
        self.assertTrue(box.evaluate(scan,alt,n,face)["limits"])
        scan[-1,0,1] += 5e-5
        alt[-1,2,1] -= 5e-5
        trial = box.evaluate(scan,alt,n,face)
        self.assertFalse(trial["limits"])
        self.assertAlmostEqual(trial["span"][-1][1],1e-4)
        with self.assertRaises(ValueError):
            box.evaluate(scan,alt[:1],n,face)

    def test_symmetry_cubature(self):
        from scripts import mirror_weak01 as m
        for r in (8,32,40):
            w = m.weights(r)
            n = 5*r//2
            exterior = np.r_[.125,.875,np.ones(2*n-2),.875,.125]/r
            full = np.outer(exterior,exterior)
            np.testing.assert_allclose(.25*(w+w[::-1]+w[:,::-1]+w[::-1,::-1]),full,atol=1e-15,rtol=0)
            self.assertAlmostEqual(w.sum(),25)
            self.assertAlmostEqual(w[n,n]*r**2,4*.875**2)
            self.assertAlmostEqual(w[n,n+1]*r**2,4*.875*.125)
            p = np.ones_like(w)
            p[n,n] = 2
            self.assertAlmostEqual(m.asymmetry(p)[0,0],.5)
            self.assertEqual(m.asymmetry(p)[0,1],0)
            p[n-1,0] = 5
            self.assertGreater(m.asymmetry(p)[1,1],0)
        with self.assertRaises(ValueError):
            m.weights(7)

    def test_sheet_currents(self):
        from scripts import sheet_pilot_weak01 as pilot
        f = np.exp(-.5j)
        self.assertEqual(pilot.sheets(1,0,0,2,f),(-2*f,0,0,-1))
        self.assertEqual(pilot.sheets(0,1,-2,0,f),(0,-2*f,1,0))
        beta = 6.2
        right = np.exp(.25j*beta)
        data = np.array([[0,1,right],[0,1,right]])
        self.assertTrue(pilot.score(data,beta,True)["ok"])
        self.assertFalse(pilot.score(data,beta,False)["ok"])
        data[:,0] = 1
        self.assertTrue(pilot.score(data,beta,False)["ok"])
        self.assertFalse(pilot.score(data,beta,True)["ok"])
        self.assertFalse(pilot.score(data.conj(),beta,False)["ok"])

    def test_silica_point_dft_failure(self):
        from scripts import sheet_pilot_weak01 as p
        with gzip.open(Path("docs/verification/sheet-pilot-weak01.json.gz")) as f:
            out = json.load(f)
        self.assertFalse(out["passed"])
        self.assertEqual(len(out["rows"]),8)
        for row in out["rows"]:
            raw = np.asarray(row["data"])
            signal = raw[...,0]+1j*raw[...,1]
            result = p.score(signal,row["beta"],row["paired"])
            self.assertEqual(result["ok"],row["pol"]==0)
            if row["pol"]:
                self.assertTrue(np.all(signal==0))

    def test_time_integral_comparison(self):
        from scripts import trace_weak01 as trace
        self.assertEqual(trace.middle(np.arange(4)),1.5)
        self.assertEqual(trace.middle(np.arange(3)),1)
        self.assertEqual(trace.middle(np.arange(4).reshape(4,1)),1.5)
        with self.assertRaises(ValueError):
            trace.middle(np.array([[0.]]))
        raw = np.array([[0.,1.,np.exp(1.5j)]]*2)
        packet = dict(data=np.zeros((2,3,2)),r=16,beta=6,paired=True)
        center = raw*np.cos(6/32)**2
        trial = trace.check(packet,packet,raw,raw,center)
        self.assertTrue(trial["passed"])
        trial = trace.check(packet,packet,raw,raw*1.001,center)
        self.assertFalse(trial["passed"])

    def test_independent_silica_fields(self):
        from scripts import sheet_pilot_weak01 as pilot
        base = Path("docs/verification")
        with gzip.open(base/"trace-weak01.json.gz") as f:
            result = json.load(f)
        with gzip.open(base/"sheet-pilot-weak01.json.gz") as f:
            prior = json.load(f)
        self.assertTrue(result["passed"])
        for old,new in zip(prior["rows"],result["rows"],strict=True):
            self.assertTrue(new["repeat"])
            data = np.array(new["data"])
            actual = data[...,0]+1j*data[...,1]
            for x in actual:
                self.assertTrue(pilot.score(x,old["beta"],old["paired"])["ok"])
            err = np.max(abs((actual[1:]-actual[0])/actual[0,:,1:2]),axis=(1,2))
            self.assertLess(err[0],1e-7)
            self.assertLess(err[1],2e-4)

    def test_yee_component_registration(self):
        from scripts import wire_weak01 as wire
        from types import SimpleNamespace
        for u,v in [(42,41),(41,42)]:
            fields = np.arange(u*v).reshape(u,v)+1j
            grid = wire.Sample(8,fields)
            with self.assertRaises(ValueError):
                grid.control()
            for i,j in product(range(u),range(v)):
                point = SimpleNamespace(x=0,y=(i-(u-1)/2)/8,z=(j-(v-1)/2)/8)
                self.assertEqual(grid(point),fields[i,j])
            self.assertEqual(grid.control(),[u*v,0,0])
            grid(SimpleNamespace(x=0,y=0,z=0))
            with self.assertRaises(ValueError):
                grid.control()

    def test_current_branches(self):
        from scripts import sheet_weak01 as sheet
        prior = Path("prior")/"r32"
        root = sheet.Branch(32,prior)
        for name in ("THIRD-500-500.npz","probes","phase-460-10"):
            self.assertEqual(root/name,prior/name)
        for name in ("THIRD-500-500","THIRD-460-500-state","currents-500.npz","admit.json"):
            self.assertEqual(root/name,sheet.wire.ROOT/"r32"/name)
        for mode,a,b in (("new",450,500),("reuse",460,460)):
            with self.assertRaises(ValueError):
                from types import SimpleNamespace
                sheet.drive(None,SimpleNamespace(R=(32,40),PAIRS=((460,460),)),None,None,mode,32,a,b)

    def test_launch_contrast(self):
        from scripts.review_sheet_weak01 import paired
        def errors(wide,weak):
            waves = [dict(w=500,error=[wide]),dict(w=460,error=[weak])]
            return dict(scans=[dict(r=r,straight=waves) for r in (32,40)])
        old = dict(drift=[[0,0,-.009,0],[0,0,.007,0]])
        new = dict(drift=[[0,0,.001,0],[0,0,-.006,0]])
        result = paired(old,new,errors(0,-.01),errors(.001,.002))
        self.assertTrue(result["weak"])
        self.assertEqual(result["closer"],[False,True,False,True])
        self.assertTrue(result["reduced"])
        self.assertFalse(result["stable"])
        with self.assertRaises(ValueError):
            paired(old,new,errors(.01,.02),errors(.005,np.nan))

    def test_closed_box_receivers(self):
        from hashlib import sha256
        root = Path("docs/verification")
        p = root/"flux-weak01.json.gz"
        with gzip.open(p) as f:
            old = json.load(f)
        with gzip.open(root/"mirror-weak01.json.gz") as f:
            corrected = json.load(f)
        self.assertEqual(sha256(p.read_bytes()).hexdigest(),corrected["source"])
        self.assertFalse(old["joint"])
        self.assertEqual(sum(v["passed"] for v in old["box"]),4)
        self.assertEqual(sum(abs(t)<=2e-4 for v in old["box"] for t in v["sum"]),14)
        self.assertEqual(len(old["samples"]),16)
        for a,b in zip(old["samples"],corrected["epochs"],strict=True):
            self.assertAlmostEqual(sum(a["flux"]),a["closure"])
            self.assertLessEqual(abs(a["closure"]),2e-4)
            self.assertTrue(a["closed"])
            self.assertFalse(a["paired"])
            self.assertGreater(a["power"],1e-8)
            self.assertLess(max(b["field"],b["power"],abs(b["ratio"])),1e-8)
            self.assertTrue(b["passed"])
        self.assertTrue(corrected["pilot"] and corrected["others"])

    def test_modal_power_replay(self):
        from scripts import modal_weak01 as m
        base = Path("docs/verification")
        with gzip.open(base/"modal-weak01.json.gz") as f:
            data = json.load(f)
        with gzip.open(base/"flux-weak01.json.gz") as f:
            native = json.load(f)
        (a,p),(b,q) = map(m.face,data["scans"])
        self.assertEqual([v["passed"] for v in m.compare(a,b,True)],[True,False])
        self.assertAlmostEqual(abs(p-q).max(),data["drift_20"])
        self.assertFalse(data["stable_20"])
        for j,d in enumerate(native["drift"]):
            change = np.diff([row[j]["calibrated_modal_T"] for row in native["drives"]])[0]
            self.assertAlmostEqual(change,d[2])
            self.assertGreater(abs(change),.005)
        for scan in data["scans"]:
            self.assertEqual([v["n_ok"] for v in scan["straight"]],[True,False])
            for v in scan["straight"]:
                recovered = 1-np.array(v["residual"])/v["net"]
                np.testing.assert_allclose(recovered,v["fraction"],rtol=1e-13,atol=0)
                self.assertTrue(v["passed"])

    def test_ordering(self):
        from scripts.order_weak01 import dissection
        for n in (8,9,20,37,479):
            p = dissection(n)
            np.testing.assert_array_equal(np.sort(p),np.arange(2*n*n))
            np.testing.assert_array_equal(p[1::2]-p[::2],n*n)

    def test_propagation_split(self):
        from scripts import cross_weak01 as c
        f = np.array([[.01,.97],[.97,-.01]])
        n = np.array([1.505,1.469])
        fem = np.stack([n,n+.00001])
        result = c.split([f,f],np.stack([n,n+.001]),f,fem)
        self.assertTrue(result["dominant"])
        self.assertEqual(result["step"],0)
        result = c.split([f,f*.9],np.stack([n,n]),f,fem)
        self.assertFalse(result["dominant"])
        self.assertEqual(result["phase"],0)
        self.assertAlmostEqual(result["step"],.097)

    def test_fem_crossed_phases(self):
        from scripts import cross_weak01 as c
        trial = c.study(False)
        self.assertTrue(trial["within"] and trial["checks"])
        observed = trial["native"]
        self.assertTrue(observed["dominant"])
        self.assertGreater(observed["fixed"],.02)
        self.assertLess(np.max(observed["cross"]),.02)
        with gzip.open(c.DOC/"cross-weak01.json.gz") as f:
            saved = json.load(f)
        np.testing.assert_allclose(observed["cross"],saved["native"]["cross"],atol=1e-12,rtol=0)

    def test_wall_contrasts(self):
        from scripts import wall_weak01 as wall
        a = dict(error=[1e-3,-2e-4],guards=True)
        b = dict(error=[8e-5,5e-5],guards=True)
        self.assertTrue(wall.contrast(a,b,True)["credit"])
        self.assertFalse(wall.contrast(a,b,False)["credit"])
        self.assertFalse(wall.contrast(a,b|dict(guards=False),True)["credit"])
        self.assertFalse(wall.contrast(a,b|dict(error=[9e-5,0]),True)["credit"])
        n = 1.47
        t = np.exp(2.5j*wall.wire.g.K*n)
        rows = [[1,0,1,0],[t,0,1,0]]
        obs = wall.measure([rows,rows],n)
        np.testing.assert_allclose(obs["error"],0,atol=1e-13)
        self.assertTrue(obs["guards"])

    def test_factor_split(self):
        from scripts.factor_weak01 import change
        x = np.ones((2,4))
        x[1,3] = 1.006
        trial = change(x,.006)
        self.assertEqual(trial["decisive"],[False,False,False,True])
        np.testing.assert_allclose(trial["increments"],[0,0,0,.006],atol=1e-14)
        x[1,:2] = [.8,1.25]
        forward = change(x,.006)
        reverse = change(x[::-1],-.006)
        np.testing.assert_allclose(forward["increments"],-np.array(reverse["increments"]),atol=1e-14)

    def test_sheet_receivers(self):
        from scripts import cross_weak01 as c, review_sheet_weak01 as q
        def load(k):
            with gzip.open(c.DOC/(k+"-weak01.json.gz")) as f:
                return json.load(f)
        d = load("sheet")
        compared = q.paired(load("flux"),d["launch"],load("modal"),d["modal"])
        self.assertEqual(compared,d["comparison"])
        self.assertTrue(compared["weak"] and compared["reduced"])
        self.assertFalse(compared["stable"] or d["joint"])
        self.assertTrue(d["readouts"] and all(v["passed"] for v in d["modal"]["mesh"]))
        self.assertTrue(c.study(True)["sheet"]["dominant"])
        from scripts.factor_weak01 import change
        for row in load("factor")["trials"]:
            x = np.array([v["NFCMPI"] for v in row["scans"]])
            for i,old in enumerate(row["trial"]):
                trial = change(x[:,i,:4],row["drift"][i][2])
                np.testing.assert_allclose(trial["increments"],old["increments"],atol=1e-12,rtol=0)
                self.assertEqual(trial["decisive"],old["decisive"])

    def test_receiver_signs(self):
        from scripts.receiver_weak01 import metrics
        w = np.ones((2,2,3,2),complex)
        w[:,:,0] = .002
        w[1,:,0] *= .9
        w[1,:,1] *= np.exp(-.07j)
        t = np.ones((2,2,2))
        t[1,0] = .996
        row = metrics(w,t)
        np.testing.assert_allclose(row["delta"][0],[.0002,-.1,-.004,-.07])
        self.assertTrue(row["ok"])
        t[1,1,1] = 1.0051
        self.assertFalse(metrics(w,t)["ok"])
        t[1,1,1] = 1
        w[1,1,1,0] += .006
        self.assertFalse(metrics(w,t)["ok"])

    def test_wide_receivers(self):
        from scripts.span_weak01 import score
        t = [dict(n=[1.5,1.5]),dict(n=[1.4,1.4])]
        def scan(f):
            return dict(straight=t,step=[dict(w=w,t=[[f,0]],r=[[.02,0]],late=True) for w in (460,500)])
        old = scan(1.)
        from scripts.modal_weak01 import face
        ref,_ = face(dict(straight=t,step=old["step"][::-1]))
        a,b = score([old,scan(.998)],ref)
        self.assertTrue(a["local"] and b["local"])
        self.assertAlmostEqual(a["mesh"]["errors"][0],.998**2-1)
        x = scan(.997)
        self.assertFalse(score([old,x],ref)[0]["local"])
        for q in (old,x):
            q["step"].pop()
        self.assertEqual(len(score([old,x],ref)),1)

    def test_native_receiver_receipts(self):
        from scripts import receiver_weak01 as v
        d = json.loads(gzip.decompress(Path("docs/verification/receiver-weak01.json.gz").read_bytes()))
        waves = np.array(d["real"])+1j*np.array(d["imag"])
        for x,checks in zip(waves,d["checks"],strict=True):
            for row,p in zip(checks,d["factors"],strict=True):
                if p is None:
                    self.assertIsNone(row)
                else:
                    y = v.metrics(x,x[:,:,2,:].real*p)
                    np.testing.assert_allclose(y["delta"],row["delta"],atol=1e-13,rtol=0)
                    self.assertEqual(y["ok"],row["ok"])
        self.assertFalse(d["checks"][0][0]["ok"])
        self.assertTrue(d["checks"][1][1]["ok"])
        self.assertFalse(d["checks"][1][2]["ok"])
        self.assertIsNone(d["checks"][1][3])
        wall = json.loads(gzip.decompress(Path("docs/verification/wall-weak01.json.gz").read_bytes()))
        self.assertEqual(wall["credited"],[False,True,True,True])
        self.assertTrue(all(v["closed"] for g in wall["runs"] for v in g))

    def test_hybrid_extrema(self):
        from scripts.hybrid_weak01 import bounds
        a = np.ones((2,2),complex)
        k = np.array([1.,2.])
        z,q = bounds(a,k,a,k+[.19,-.03])
        self.assertEqual(abs(z[1]),np.pi)
        self.assertAlmostEqual(z[-1],2.)
        self.assertGreater(z[-1],q[-1])
        b,d = bounds(a,k-1e-6j,a,k)
        self.assertAlmostEqual(b[-1],np.expm1(40e-6))
        self.assertAlmostEqual(b[0],-np.expm1(80e-6))
        with self.assertRaises(ValueError):
            bounds(a,k,a,k+1e-7j)

    def test_directional_powers(self):
        from scripts.polar_weak01 import polar
        e,h = np.ones((4,3)),np.zeros((3,4))
        a,b = .8+.2j,.03-.09j
        z = polar([(a+b)*e,h,h,(a-b)*e],[e,h,h,e],2,1)
        np.testing.assert_allclose(z,[a,b],atol=1e-15,rtol=0)

    def test_lead_decisions(self):
        from scripts import hybrid_weak01 as h
        def load(k):
            return json.loads(gzip.decompress((h.DOC/(k+".json.gz")).read_bytes()))
        span = load("span-review-weak01")
        self.assertTrue(span["bilateral"])
        self.assertFalse(span["far"] or span["index"] or span["joint"])
        live = load("live-weak01")
        self.assertTrue(live["passed"] and len(live["rows"])==4)
        self.assertLessEqual(np.max(abs(np.array(live["difference"]))),1e-8)
        record = load("hybrid-weak01")
        fresh = h.study()
        self.assertTrue(fresh["local"])
        self.assertFalse(fresh["prior_fem"])
        for name,expected,n in (("raw",False,1),("hybrid",True,6)):
            a,b = fresh[name],record[name]
            self.assertEqual(a["passes"],expected)
            self.assertEqual(a["passes"],b["passes"])
            self.assertEqual(a["diameter"]<=8e-5,expected)
            for k,count in (("mesh",n*n),("reference",2*n)):
                self.assertEqual(a[k]["count"],count)
                self.assertEqual(a[k]["ok"],expected)
                for label in ("dense","extrema"):
                    np.testing.assert_allclose(a[k][label],b[k][label],atol=1e-12,rtol=0)
