"""Check links, heading fragments and actual HTML targets in project-facing guides."""
from argparse import ArgumentParser
from functools import lru_cache
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
REPO_PREFIX = '/srinjoyganguly/isophotonix/'
MD_LINK = re.compile(r'\]\(\s*(?:<([^>]+)>|([^\s()]+))(?:\s+["\'][^)]*["\'])?\s*\)')


class HTMLReferences(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.anchors = set()
        self.urls = []

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        for name in ('id', 'name') if tag == 'a' else ('id',):
            if values.get(name):
                self.anchors.add(values[name])
        for name in ('href', 'src', 'poster'):
            if values.get(name):
                self.urls.append(values[name])


def markdown_body(text):
    """Ignore fenced code when checking links and Markdown headings."""
    visible = []
    fence = None
    for line in text.splitlines():
        start = re.match(r'^ {0,3}(' + chr(96) + r'{3,}|~{3,})', line)
        if fence:
            if re.fullmatch(r' {0,3}' + re.escape(fence[0]) + '{' + str(len(fence)) + r',}\s*', line):
                fence = None
        elif start:
            fence = start[1]
        else:
            visible.append(line)
    return '\n'.join(visible)


def markdown_headings(text):
    # GitHub's public section-link rules for the ATX heading syntax used by these guides.
    headings = set()
    for match in re.finditer(r'^ {0,3}#{1,6}[\t ]+(.+)$', text, re.MULTILINE):
        label = re.sub(r'\s+#+\s*$', '', match[1]).strip()
        label = re.sub(r'\[([^\]]+)\]\([^)]*\)', r'\1', unescape(label))
        label = re.sub(r'<[^>]+>|[*~' + chr(96) + r']', '', label)
        label = re.sub(r'(?<!\w)_+([^_]+?)_+(?!\w)', r'\1', label)
        slug = re.sub(r'[^\w -]', '', label.lower()).replace(' ', '-')
        result = slug
        counter = 0
        while result in headings:
            counter += 1
            result = f'{slug}-{counter}'
        headings.add(result)
    return headings


@lru_cache(maxsize=256)
def references(path):
    text = path.read_text(encoding='utf-8')
    markdown = path.suffix.lower() == '.md'
    if markdown:
        text = markdown_body(text)
    html = HTMLReferences()
    html.feed(text)
    html.close()
    anchors = html.anchors
    urls = html.urls
    if markdown:
        anchors |= markdown_headings(text)
        urls.extend(a or b for a,b in MD_LINK.findall(text))
    return anchors, urls


def local_target(root, origin, href):
    url = urlsplit(href)
    path = unquote(url.path)
    if url.scheme in ('http','https') and url.hostname == 'srinjoyganguly.github.io':
        head, _, rel = path.lstrip('/').partition('/')
        if head.casefold() != 'isophotonix':
            return None
        return (root/'docs'/(rel or 'index.html')).resolve(), unquote(url.fragment)
    if url.netloc or url.scheme:
        # Validate current-revision GitHub links from the actual project checkout.
        if url.scheme not in ('http', 'https') or url.hostname != 'github.com':
            return None
        if not path.casefold().startswith(REPO_PREFIX):
            return None
        rel = path[len(REPO_PREFIX):]
        if not rel.startswith(('blob/main/', 'tree/main/')):
            return None
        target = root / rel.split('/', 2)[2]
    else:
        target = (origin.parent / path) if path else origin
    return target.resolve(), unquote(url.fragment)


def audit(root, guides):
    references.cache_clear()
    root = root.resolve()
    errors, count, fragments = [], 0, 0
    for guide in guides:
        origin = (root / guide).resolve()
        for href in references(origin)[1]:
            local = local_target(root, origin, href)
            if local is None:
                continue
            target, fragment = local
            count += 1
            if not target.is_relative_to(root) or not target.exists():
                errors.append(f'{guide}: missing target {href}')
                continue
            if not fragment:
                continue
            fragments += 1
            if target.suffix.lower() in ('.htm','.html','.md'):
                matched = fragment in references(target)[0]
            elif m := re.fullmatch(r'L(\d+)(?:-L(\d+))?', fragment):
                limit = len(target.read_bytes().splitlines())
                matched = 1 <= int(m[1]) <= int(m[2] or m[1]) <= limit
            else:
                matched = False
            if not matched:
                errors.append(f'{guide}: missing anchor {href}')
    return errors,count,fragments


def guides_at(root):
    return sorted(p.relative_to(root).as_posix() for pattern in
                  ('*.md', 'docs/*.md', 'docs/*.html', 'docs/datasets/README.md')
                  for p in root.glob(pattern))


if __name__ == '__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    args=parser.parse_args()
    guides=guides_at(args.root)
    errors,count,fragments=audit(args.root,guides)
    if errors:
        raise SystemExit('\n'.join(errors))
    print(f'{count} checkout links including {fragments} actual fragment targets resolved across {len(guides)} guides.')
