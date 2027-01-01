"""Public source materials and compact, safe benchmark-source expansion."""
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.check_benchmark_manifest import include_sdist_evidence
from scripts.check_sdist_contents import audit_tree, expected_paths

ROOT=Path(__file__).resolve().parents[1]


def scenario(root, rows=None):
    evidence=root/'docs/verification'
    evidence.mkdir(parents=True,exist_ok=True)
    p=evidence/'slab-protocol.json';p.write_text('{"physical":"passive slab"}\n')
    q=evidence/'slab-native.json';q.write_text(json.dumps({'passed':True,'protocol_sha256':hashlib.sha256(p.read_bytes()).hexdigest()}))
    row={'id':'slab-mode','observable':'Effective index','targets':['CPU'],'protocol':'verification/slab-protocol.json',
         'result':'verification/slab-native.json','scope':'Independent mode control'}
    index=root/'docs/benchmarks.json'
    index.write_text(json.dumps({'schema':'isophotonix-benchmark-index-v1','entries':rows or [row]}))
    return index,row


class DistributionGovernance(unittest.TestCase):
    def test_native_gpu_timings_include_packed_reports(self):
        from scripts.build_gpu_performance_index import BASE, collect, audit
        from unittest.mock import patch
        from backend.dataset_catalog import catalog
        archived = set(catalog(ROOT))
        tree = [p for p in BASE.glob('v0*.json') if p.relative_to(ROOT).as_posix() not in archived]
        with patch.object(Path, "glob", return_value=tree):
            ledger=collect(BASE)
        self.assertIn("v014-coupler-z-origin-control.json",ledger["source_sha256"])
        self.assertIn("v012-ring3d-lumerical-r16-t1600.json",ledger["source_sha256"])
        audit(ledger,BASE)

    def test_straight_and_bend_controls(self):
        base = ROOT/"docs/verification"
        for name, size, expected in (
                ("straight-registration-historical",26943,"858c96127605cd059f1a8cabb75f06b74ab74dccfdb2c53232fe5202aa44e0bd"),
                ("differential-bend-residual",23874,"1da00273dfa80a01ca1103d7a23c689cef0571da3599f888fb2d63a678b1f355")):
            with self.subTest(report=name):
                raw = gzip.decompress((base/(name+".json.gz")).read_bytes())
                self.assertEqual(len(raw),size)
                self.assertEqual(hashlib.sha256(raw).hexdigest(),expected)
                self.assertEqual(json.loads(raw)["protocol_sha256"],
                                 hashlib.sha256((base/(name+"-protocol.json")).read_bytes()).hexdigest())

    def test_bend_and_multimode_report_identity(self):
        # Original uncompressed JSON from 2b85b00dad4e5c6c7a0f470ab61130efb898aaa1.
        folder=ROOT/'docs/verification'
        for stem, expected in (
                ("differential-bend-geometry","bbeab9a4d986dc5c022916d429c750bb1ce820467b9f050e04f8be9aa9075ed5"),
                ("differential-bend-historical-source","84c270aaa79d3e68f0d422b9a8a4d4bff3f201988a52891c39b1a62abdd84237"),
                # Original bytes also verified against d951361bee3090c34092bf3ccc1a2acabe3569f9.
                ("slab-modes","4cf5d347dedc93aa411b1920f54a06846c15a0836604b204f823602523a00694"),
                ("v014-reciprocal-ring-comparison","32f1d8170415ce65ae9410489b46ef6e381d05f6c5162082d3700469597e1120"),
                ("periodic-independent-audit","be4f17d5b46b3d9f354921b976865e660e1d40ff2c7d2029d5e381dd135856c0"),
                ("fixed-current-yee-interface","b6aa0bc1a5900c3bda2f480925c6852cd26d01b05e7ea3433fd559f05ac6ff35"),
                ("v012-example-exports","5e59cb1b1ad442b78263a039145c04209c2309443d390216fa11928af327fefa"),
                ("v011-meep-multiport-coupler-electric","eba899e783e5b20a4750fdbfe753304f813172a1cd70df081b09c9b0e28616ac"),
                ("v011-meep-multiport-splitter-electric","5d73fd1029d2d773475c7e037a19b8c90051880162ae6bd0e93c7b7da5fe1f43"),
                ("v011-fdtdx-coupler-gpu","249c2f4db5a676c7b5c7852894feffbaf8e4e0eadb0a21b4015863997c6dcfd3"),
                ("v011-fdtdx-splitter-gpu","9d9e146e1695edbcefb5c73d6e082180808a25026d3880033d5f4fbec61888df"),
                ("project-modal-gpu-physics","bd4815dc3506cb544f7a4690917d7732cc005bb5f9a2ae6074e1c6af67deb508"),
                ("ring-three-mesh-bend","5a80aa43606e07ea25dd0b603976105a7022562bebfd59491afece522928b5bb"),
                ("ring-wall-angular","1d18815bc5fcd5fb68378a0a40b8ef2e7986bcae0d8dbfa3577919b93b34382a"),
                ("v011-fdtdx-yee-coupler-cpu12","13c860c00b8397c9fc49a84803aa1377df5628ed0253228518f500056d88a302"),
                ("v011-fdtdx-yee-coupler-cpu16","3f34154316adcd4d9d290b275879c0f8f11d8312a94e90498498ac30737c52b3"),
                ("v014-splitter-polygon-matrix-gui16","cafad34729421c09ec16e6daed28253d45dcd3382dfd2d7703ba21c17309bdf2"),
                ("v011-fdtdx-yee-coupler-gpu12","8cc54d0a6afdd91d6d35a35603ccbe994eb4c490aeb3d1e37880ad4a66ae66f9"),
                ("v011-fdtdx-yee-splitter-cpu12","2d0ab6e31209559a6facdbe31ab6253429f2be8cc3f592d3c9e296edd30f852b"),
                ("v011-fdtdx-yee-splitter-cpu16","46c6547680cf0f4a2c8da5ca6bfd0ad0536d50e10ef4488b5fcee714acb56ac9"),
                ("v011-fdtdx-yee-splitter-gpu16","25e121982d29866bbaa7bd0a1c0b64b3c356a09bd56ee761acdd054969d8c113"),
                ("guide-sheet-two-band-gpu","06ab4d940aa4b307be901b05f655763884eee7a24af98e79844a6c7a59052ae0"),
                ("v012-layout-ports3d-modes","6939e8545a4345edd92c92ad0b8da07dade4414feb1c02ce55ed2ad8eac40993"),
                ("v011-fdtdx-yee-coupler-gpu16","2a6b9ebb2563dced418fe4f1e38b713700d66a5b888edfdc7281566101034274"),
                ("guide-multimode","3f16af45287d7cd95f3ec1d21ef2d0ce7b2f551874829db641866595952362e1")):
            raw=gzip.decompress((folder/(stem+'.json.gz')).read_bytes())
            self.assertEqual(hashlib.sha256(raw).hexdigest(),expected)
            data=json.loads(raw)
            pins=data.get("protocols",{})
            if "protocol_sha256" in data:
                pins[stem+"-protocol.json"]=data["protocol_sha256"]
            for name, digest in pins.items():
                self.assertEqual(hashlib.sha256((folder/name).read_bytes()).hexdigest(),digest)

    def test_blue_forecast_and_crossover_offline(self):
        from backend.dataset_catalog import historical_report_bytes
        folder=ROOT/"docs/verification"
        def report(name,expected):
            target=folder/(name+".json")
            data=historical_report_bytes(target)
            self.assertEqual(gzip.decompress(target.with_suffix(".json.gz").read_bytes()),data)
            self.assertEqual(hashlib.sha256(data).hexdigest(),expected)
            return json.loads(data)
        pin="99e6e75600c01c7dfc6c458d044fd634d57bded220904776a9259bd7980523f0"
        forecast=report("ring-blue-tail-forecast",pin)
        observed=report("ring-blue-tail-observed","8f0722bde02493f6af2f94a811ab0675762cdda065b164908ed15278d3268358")
        crossover=report("differential-bend-source-crossover","743a04b58726f82989aa04e9c0def36743f6a39d5193bdb27a3a40c9d8c9e8db")
        self.assertEqual(observed["frozen_prediction_sha256"],pin)
        self.assertNotEqual(forecast["acquisition_id"],observed["new_native_acquisition_id"])
        self.assertEqual(forecast["analysis_sha256"],hashlib.sha256((ROOT/"scripts/check_ring_blue_tail.py").read_bytes()).hexdigest())
        self.assertEqual(crossover["matched_8_and_12_sigma_stage_count"],17)
        report("ring-azimuth-meep","892caf51c8a97daf9551d166e87358038e1daa82d9c9f06bb6d3f3ecbc927022")
        report("v014-coupler-z-origin-control","b2907712c54855b1a7416fb6f2d3185a943d44bdd210d2b90c296043dd454369")
        report("ring-matched-wall-meshes","75872df47c5303116d85e08892cf1d3621a9e33e76fe4503c61e778be9168c9e")

    def test_packed_benchmarks_are_individually_pinned_and_bounded(self):
        from scripts.check_benchmark_manifest import document, MAX_BYTES, PACKED
        docs=ROOT/'docs'
        paths={e['result'] for e in json.loads((docs/'benchmarks.json').read_bytes())['entries']}
        self.assertEqual({p for p in paths if p.endswith('.gz')},set(PACKED))
        with TemporaryDirectory() as temp:
            base=Path(temp)
            (base/'verification').mkdir()
            for name,expected in PACKED.items():
                payload=(docs/name).read_bytes()
                target=base/name
                target.write_bytes(payload)
                self.assertEqual(document(base,name)[1],expected)
                for bad in (payload[:-2],gzip.compress(b'{}'),gzip.compress(b' '*(MAX_BYTES+1))):
                    target.write_bytes(bad)
                    with self.assertRaises(ValueError):
                        document(base,name)
            alien='verification/unknown.json.gz'
            (base/alien).write_bytes(payload)
            with self.assertRaises(ValueError):
                document(base,alien)

    def test_required_public_materials_and_benchmark_index(self):
        result=audit_tree(ROOT)
        self.assertGreaterEqual(result['benchmark_entries'],22)
        self.assertGreater(result['protocol_digests_verified'],0)
        self.assertIn('scripts/check_installed_studio.cjs',result['ci_programs'])
        self.assertEqual(result['checkout_only_targets'],['DEVELOPMENT_STATUS.md'])

    def test_registered_material_tables_and_documented_gap_are_required(self):
        required,_,_=expected_paths(ROOT)
        protocol=ROOT/'docs/verification/material-fit-refinement-protocol.json'
        tables=json.loads(protocol.read_bytes())['datasets']['observational']
        self.assertIn('examples/material-fit/silicon-disjoint-control.json',tables)
        self.assertTrue(set(tables) <= required)
        self.assertIn('examples/parametric-gap.isophotonix.json',required)

    def test_only_registered_files_and_exact_protocol_identities_are_included(self):
        with TemporaryDirectory() as temp:
            root=Path(temp).resolve();src=root/'src';stage=root/'out';stage.mkdir()
            index,row=scenario(src)
            (src/'docs/verification/local-extra.json').write_text('{"extra":true}')
            (stage/'docs').mkdir();(stage/'docs/benchmarks.json').write_bytes(index.read_bytes())
            self.assertEqual(include_sdist_evidence(src,stage),(1,1))
            self.assertEqual({f.name for f in (stage/'docs/verification').iterdir()},{'slab-protocol.json','slab-native.json'})
            (src/'docs/verification/slab-protocol.json').write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError,'different preregistered protocol'):
                include_sdist_evidence(src,stage)

    def test_refuses_unreviewed_parent_and_unsafe_evidence_paths(self):
        with TemporaryDirectory() as temp:
            root=Path(temp).resolve();src=root/'src';stage=root/'out';stage.mkdir()
            index,row=scenario(src);(stage/'docs').mkdir()
            for value in ('../private.json','verification/../../private.json','verification/raw.npz'):
                bad={**row,'result':value}
                (stage/'docs/benchmarks.json').write_text(json.dumps({'schema':'isophotonix-benchmark-index-v1','entries':[bad]}))
                with self.assertRaisesRegex(ValueError,'Invalid benchmark evidence path'):
                    include_sdist_evidence(src,stage)
            (stage/'docs/benchmarks.json').write_bytes(index.read_bytes())
            (src/'docs/verification').rename(root/'elsewhere')
            (src/'docs/verification').symlink_to(root/'elsewhere',target_is_directory=True)
            with self.assertRaisesRegex(ValueError,'regular, reviewed'):
                include_sdist_evidence(src,stage)


if __name__=='__main__':
    unittest.main()
