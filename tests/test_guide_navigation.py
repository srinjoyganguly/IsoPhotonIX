"""A real document may exist while its in-page link is broken."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.check_guide_links import audit, markdown_body, markdown_headings


class ProjectGuideLinks(unittest.TestCase):
    def test_explicit_html_ids_and_github_pages_paths(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'docs').mkdir()
            (root/'README.md').write_text('[Film](https://srinjoyganguly.github.io/IsoPhotonIX/#clip)\n'
                                         '[Gone](docs/index.html#absent)\n'
                                         '[English](docs/meaning.md#meaning--units)\n')
            (root/'docs/index.html').write_text('<h2 id="clip">Film</h2><a name="legacy"></a><a href="#legacy">Again</a>')
            (root/'docs/meaning.md').write_text('# Meaning & units\n')
            errors,links,fragments = audit(root, ['README.md', 'docs/index.html'])
            self.assertEqual(errors, ['README.md: missing anchor docs/index.html#absent'])
            self.assertEqual((links,fragments), (4,4))

    def test_duplicate_unicode_formatting_and_fenced_code(self):
        text = '# Labels\n## _Field_ phase (µm)\n## Labels\n## Labels-1\n'
        text += '~~~md\n## Hidden\n[Bad](missing.md)\n~~~\n'
        self.assertEqual(markdown_headings(markdown_body(text)), {'labels','field-phase-µm','labels-1','labels-1-1'})

    def test_git_line_links_and_escaping_checkout_are_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'guide.md').write_text('[Valid](code.py#L2-L3) [Past end](code.py#L7) [Outside](../elsewhere)')
            (root/'code.py').write_text('# one\n# two\n# three\n')
            errors,count,fragments = audit(root, ['guide.md'])
            self.assertEqual((count,fragments), (3,2))
            self.assertEqual(errors, ['guide.md: missing anchor code.py#L7', 'guide.md: missing target ../elsewhere'])
