"""Audit the public pinned application and build dependencies against the OSV advisory API."""
import json
import re
from pathlib import Path
from urllib.request import Request, urlopen

root = Path(__file__).resolve().parents[1]
requirements = root/'requirements-api.txt'
pins = [line.split('==') for line in requirements.read_text().splitlines() if line and not line.startswith('#')]
queries = [{'package':{'name':name, 'ecosystem':'PyPI'}, 'version':version} for name, version in pins]
# pnpm lock format v9 uses top-level name@version entries for all OS variants.
lock = (root/'frontend/pnpm-lock.yaml').read_text()
packages = lock.split('\npackages:\n', 1)[1].split('\nsnapshots:\n', 1)[0]
frontend = [line.strip("'").rsplit('@', 1) for line in re.findall(r'^  (\S+):$', packages, re.M)]
if not frontend:
    raise ValueError('No npm package versions found in the lockfile.')
queries.extend({'package':{'name':name, 'ecosystem':'npm'}, 'version':version} for name, version in frontend)
request = Request('https://api.osv.dev/v1/querybatch', json.dumps({'queries':queries}).encode(),
                  headers={'Content-Type':'application/json'})
with urlopen(request, timeout=30) as response:
    rows = json.load(response)['results']
findings = []
for query, row in zip(queries, rows, strict=True):
    name, version = query['package']['name'], query['version']
    findings.extend(f'{name} {version}: {issue["id"]}' for issue in row.get('vulns', []))
print(f'Checked {len(pins)} pinned controller and {len(frontend)} locked frontend package versions.')
if findings:
    raise SystemExit('\n'.join(findings))
