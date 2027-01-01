"""Audit public source-distribution materials and their native benchmark receipts offline."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import tarfile
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit

try:
    from scripts.check_benchmark_manifest import verify, payload_bytes
except ModuleNotFoundError:  # direct invocation inside an extracted source archive
    from check_benchmark_manifest import verify, payload_bytes

ROOT = Path(__file__).resolve().parents[1]
ENTRY_GUIDES = ('README.md','SECURITY.md','CONTRIBUTING.md','CHANGELOG.md','CODE_OF_CONDUCT.md',
                'docs/ARCHITECTURE.md','docs/PACKAGING.md','docs/PROJECT_FILE.md','docs/PROJECT_SWEEPS.md','docs/SPECTRAL_RESONANCES.md',
                'docs/SOURCE_DISTRIBUTION.md','docs/MEASURED_MATERIALS.md','docs/STRIP_VECTOR_MODES.md',
                'docs/COMPONENT_REFERENCE_CHECKS.md','docs/FDTDX_DISPERSIVE_LAYOUT.md',
                'docs/PERIODIC_FDFD_VALIDATION.md','docs/datasets/README.md')
GOVERNANCE = ('.github/workflows/checkpoint.yml','.github/PULL_REQUEST_TEMPLATE.md','.github/ISSUE_TEMPLATE/bug.md',
              '.github/ISSUE_TEMPLATE/numerical-discrepancy.md','CITATION.cff','LICENSE','CREDITS.md',
              'scripts/check_benchmark_manifest.py','scripts/check_sdist_contents.py','docs/benchmarks.json')
CHECKOUT_ONLY = {'DEVELOPMENT_STATUS.md'}
FORBIDDEN_PARTS = {'.git','.venv','.local','__pycache__','node_modules','.isophotonix-scratch-v1','runs'}
PRIVATE_PATH = re.compile(r'(?:/home/[^/\s]+/|/mnt/[a-z]/Users/[^/\s]+/|[A-Z]:[\\/]Users[\\/][^\\/]+[\\/])',re.I)


def _regular(root, relative):
    p = root/relative
    if p.resolve()!=p or not p.is_file():
        raise ValueError('Expected a regular local source artifact: '+str(relative))
    return p


def expected_paths(root):
    root=Path(root).resolve()
    paths=set(ENTRY_GUIDES)|set(GOVERNANCE)
    checkout_links=set()
    for name in ENTRY_GUIDES:
        doc=_regular(root,name)
        for target in re.findall(r'\]\(([^)\s]+)\)',doc.read_text()):
            url=urlsplit(target)
            if url.scheme or not url.path:
                continue
            dest=(doc.parent/unquote(url.path)).resolve()
            if not dest.is_relative_to(root):
                raise ValueError('Source-guide link leaves the package: '+name)
            rel=dest.relative_to(root).as_posix()
            if rel in CHECKOUT_ONLY:
                checkout_links.add(rel)
            else:
                paths.add(rel)
    material_protocol='docs/verification/material-fit-refinement-protocol.json'
    paths.add(material_protocol)
    tables=json.loads(_regular(root,material_protocol).read_bytes())['datasets']['observational']
    for table in tables:
        if not isinstance(table,str) or not re.fullmatch(r'examples/material-fit/[A-Za-z0-9_-]+[.]json',table):
            raise ValueError('Unexpected source path in the registered material fitting tables.')
        paths.add(table)
    workflow=_regular(root,'.github/workflows/checkpoint.yml').read_text()
    ci_files=sorted(set(re.findall(r'scripts/[A-Za-z0-9_./-]+[.](?:py|cjs)',workflow)))
    if not ci_files:
        raise ValueError('The public workflow contains no package or verification checks.')
    paths.update(ci_files)
    return paths,ci_files,checkout_links


def audit_tree(root):
    root=Path(root).resolve()
    expected,ci_files,checkout_links=expected_paths(root)
    index=_regular(root,'docs/benchmarks.json')
    records,identities=verify(index)
    evidence={'docs/'+r[k] for r in json.loads(index.read_bytes())['entries'] for k in ('protocol','result')}
    paths=expected | evidence
    for name in paths:
        p=_regular(root,name)
        if name in evidence:
            text=payload_bytes(p,name.removeprefix('docs/')).decode('utf-8')
        else:
            text=p.read_text() if p.suffix in ('.json','.md','.cff','.yml') else ''
        if PRIVATE_PATH.search(text):
            raise ValueError('Local account path in distribution-facing material: '+name)
    return {'required_files':len(paths),'benchmark_entries':records,'benchmark_evidence_files':len(evidence),
            'protocol_digests_verified':identities,'ci_programs':ci_files,
            'direct_guides':list(ENTRY_GUIDES),'checkout_only_targets':sorted(checkout_links)}


def audit_archive(path, checkout=ROOT):
    checkout=Path(checkout).resolve()
    expected,_,_=expected_paths(checkout)
    index=json.loads(_regular(checkout,'docs/benchmarks.json').read_bytes())
    required=expected|{'docs/'+r[k] for r in index['entries'] for k in ('protocol','result')}
    recorded={}
    with tarfile.open(path,'r:gz') as archive:
        names=set();roots=set();file_count=0
        for member in archive.getmembers():
            name=PurePosixPath(member.name)
            if (name.is_absolute() or '..' in name.parts or member.name!=name.as_posix()
                    or not name.parts or member.name in names or not (member.isfile() or member.isdir())):
                raise ValueError('Noncanonical or repeated source archive entry.')
            roots.add(name.parts[0]);names.add(member.name)
            file_count+=member.isfile()
            rel='/'.join(name.parts[1:])
            if (FORBIDDEN_PARTS.intersection(name.parts[1:]) or rel in CHECKOUT_ONLY or rel.startswith('datasets/')
                    or '.private' in rel.casefold() or name.suffix.lower() in {'.npz','.whl','.pyc','.h5','.docx','.blend','.mp4'}):
                raise ValueError('Unexpected private or heavyweight source member: '+rel)
            if rel in required and member.isfile():
                original=_regular(checkout,rel)
                if member.size!=original.stat().st_size:
                    raise ValueError('Expected source file differs in length: '+rel)
                data=archive.extractfile(member).read()
                if hashlib.sha256(data).digest()!=hashlib.sha256(original.read_bytes()).digest():
                    raise ValueError('Expected source file differs in content: '+rel)
                recorded[rel]=data
        if len(roots)!=1 or required!=set(recorded):
            missing=', '.join(sorted(required-set(recorded)))
            raise ValueError('Missing public source or benchmark materials: '+missing)
    with TemporaryDirectory(prefix='isophotonix-source-policy-') as temp:
        tree=Path(temp)
        for name,raw in recorded.items():
            dest=tree/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(raw)
        result=audit_tree(tree)
    result.update(archive_file_count=file_count,archive_members=len(names),archive_bytes=path.stat().st_size,
                  archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--archive',type=Path);source.add_argument('--tree',type=Path)
    parser.add_argument('--checkout',type=Path,default=ROOT)
    args=parser.parse_args()
    report=audit_tree(args.tree) if args.tree else audit_archive(args.archive,args.checkout)
    print(json.dumps(report,indent=2))
