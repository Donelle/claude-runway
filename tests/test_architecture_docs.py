"""The architecture pages point into the other docs instead of repeating them,
so a renamed file or heading silently breaks them.

Checks that every relative link (and `#anchor`) in `docs/architecture/*.md`
resolves, and that the README links each page.

Stdlib only, no network.
"""

import re
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGES_DIR = ROOT / "docs" / "architecture"

_FENCE = re.compile(r"^(```|~~~).*?^\1\s*$", re.MULTILINE | re.DOTALL)
_LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
_HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*$", re.MULTILINE)


def _prose(path: Path) -> str:
    """The page without fenced code blocks, where a `# comment` line would look
    like a heading."""
    return _FENCE.sub("", path.read_text(encoding="utf-8"))


def _slug(heading: str) -> str:
    """GitHub's anchor for a heading: link markup reduced to its text,
    lowercased, punctuation removed, spaces turned into hyphens."""
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading)
    return re.sub(r"[^\w\- ]", "", text.lower()).replace(" ", "-")


def _anchors(path: Path) -> set[str]:
    """Every anchor on a page; a repeated heading gets `-1`, `-2`, ..."""
    seen: dict[str, int] = {}
    anchors = set()
    for heading in _HEADING.findall(_prose(path)):
        slug = _slug(heading)
        count = seen.get(slug, 0)
        seen[slug] = count + 1
        anchors.add(f"{slug}-{count}" if count else slug)
    return anchors


def broken_links(page: Path) -> list[str]:
    broken = []
    for target in _LINK.findall(_prose(page)):
        if target.startswith(("http://", "https://", "mailto:")):
            continue
        file_part, _, anchor = target.partition("#")
        dest = (page.parent / file_part).resolve() if file_part else page
        if not dest.exists():
            broken.append(f"{page.name}: {target} (no such file)")
        elif anchor and anchor not in _anchors(dest):
            broken.append(f"{page.name}: {target} (no such heading)")
    return broken


class ArchitectureDocs(unittest.TestCase):
    def setUp(self):
        self.pages = sorted(PAGES_DIR.glob("*.md"))

    def test_the_pages_exist(self):
        # Guards the two tests below against passing on an empty list.
        names = {p.name for p in self.pages}
        self.assertLessEqual({"overview.md", "python-primer.md", "glossary.md"}, names)

    def test_every_relative_link_resolves(self):
        self.assertEqual([b for page in self.pages for b in broken_links(page)], [])

    def test_the_readme_links_every_page(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        linked = {target.partition("#")[0] for target in _LINK.findall(readme)}
        missing = [p.name for p in self.pages if p.relative_to(ROOT).as_posix() not in linked]
        self.assertEqual(missing, [], "architecture pages not linked from README.md")


class LinkCheckerItself(unittest.TestCase):
    """A checker that finds nothing would pass every page, so show it failing."""

    def test_slugs_follow_github(self):
        self.assertEqual(_slug("`~/.claude/claude-runway/`"), "claudeclaude-runway")
        self.assertEqual(_slug("Why `mcpservers/` has no `__init__.py`"), "why-mcpservers-has-no-__init__py")

    def test_missing_file_and_heading_are_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            page = Path(tmp) / "page.md"
            page.write_text("# Real\n\n[a](gone.md) [b](#nope) [c](#real)\n", encoding="utf-8")
            self.assertEqual(
                broken_links(page),
                ["page.md: gone.md (no such file)", "page.md: #nope (no such heading)"],
            )


if __name__ == "__main__":
    unittest.main()
