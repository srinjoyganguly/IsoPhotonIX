"""Check checkout-relative links in the project's principal entry guides."""
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

root = Path(__file__).resolve().parents[1]
guides = ['README.md', 'DEVELOPMENT_STATUS.md', 'docs/PROJECT_FILE.md', 'docs/datasets/README.md']
failures = []
count = 0
for guide in guides:
    origin = root / guide
    for target in re.findall(r'\]\(([^)\s]+)\)', origin.read_text()):
        url = urlsplit(target)
        if url.scheme or not url.path:
            continue
        resolved = (origin.parent / unquote(url.path)).resolve()
        if not resolved.is_relative_to(root) or not (resolved.is_file() or resolved.is_dir()):
            failures.append(f'{guide}: {target}')
        count += 1
if failures:
    raise SystemExit('\n'.join(failures))
print(f'{count} local documentation references resolved.')
