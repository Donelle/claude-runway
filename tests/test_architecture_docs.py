"""The architecture pages point into the other docs instead of repeating them,
so a renamed file or heading silently breaks them.

Checks that every relative link (and `#anchor`) in `docs/architecture/*.md`
resolves, and that the README links each page.

The reference pages are also checked against the code, so that adding one of
these without its docs entry fails:
- a server in `mcpservers/`: a section in `servers.md` naming its script;
- a module in `libs/`: a table row in `libraries.md`;
- a script in `hooks/`: a section in `hooks.md` headed with its file name;
- a SQLite table created under `libs/`, `mcpservers/`, `hooks/` or `tools/`:
  a table row in `storage.md`.

`flows.md` and `design-decisions.md` are checked for shape: every flow section
holds a Mermaid sequence diagram, and every decision names its source.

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
# The "(" is what tells a statement from prose that mentions CREATE TABLE.
_CREATE_TABLE = re.compile(r"CREATE TABLE(?:\s+IF NOT EXISTS)?\s+(\{\w*\}|\w+)\s*\(")
_FORMATTED_NAME = re.compile(r"\.format\(name=[\"'](\w+)[\"']\)")
# A migration builds `<table>_v<n>` beside a table and then renames it over it.
_SIDE_TABLE = re.compile(r"_v\d+$")
_SEQUENCE_DIAGRAM = re.compile(r"^```mermaid\nsequenceDiagram\n.*?^```$", re.MULTILINE | re.DOTALL)
_SOURCE_LINE = re.compile(r"^Source: \[", re.MULTILINE)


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


def created_tables(source: str) -> set[str]:
    """The names of the tables one Python source creates. A DDL template spelled
    `{name}` takes its names from the literal `.format(name=...)` calls beside
    it; any other placeholder is returned as written, so that it shows up as
    undocumented instead of being skipped."""
    names = set(_CREATE_TABLE.findall(source))
    if "{name}" in names:
        formatted = set(_FORMATTED_NAME.findall(source))
        if formatted:
            names = (names - {"{name}"}) | formatted
    return {n for n in names if not _SIDE_TABLE.search(n)}


def sections(text: str) -> dict[str, str]:
    """`## heading` -> the text under it, up to the next `## ` heading."""
    parts = re.split(r"^## +(.+?)\s*$", text, flags=re.MULTILINE)
    return dict(zip(parts[1::2], parts[2::2], strict=True))


def missing_rows(names, text: str) -> list[str]:
    """The names with no table row whose first cell is that name in backticks."""
    return sorted(n for n in names if not re.search(rf"^\| `{re.escape(n)}` \|", text, re.MULTILINE))


def sections_without(pattern: re.Pattern[str], text: str) -> list[str]:
    """The `## ` headings whose section holds no match for `pattern`."""
    return [heading for heading, body in sections(text).items() if not pattern.search(body)]


def _page(name: str) -> str:
    return (PAGES_DIR / name).read_text(encoding="utf-8")


def _scripts(folder: str) -> list[str]:
    return sorted(p.name for p in (ROOT / folder).glob("*.py") if p.name != "__init__.py")


class ArchitectureDocs(unittest.TestCase):
    def setUp(self):
        self.pages = sorted(PAGES_DIR.glob("*.md"))

    def test_the_pages_exist(self):
        # Guards the two tests below against passing on an empty list.
        names = {p.name for p in self.pages}
        expected = {"overview.md", "python-primer.md", "glossary.md"}
        expected |= {"servers.md", "libraries.md", "hooks.md", "storage.md"}
        expected |= {"flows.md", "design-decisions.md"}
        self.assertLessEqual(expected, names)

    def test_every_relative_link_resolves(self):
        self.assertEqual([b for page in self.pages for b in broken_links(page)], [])

    def test_the_readme_links_every_page(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        linked = {target.partition("#")[0] for target in _LINK.findall(readme)}
        missing = [p.name for p in self.pages if p.relative_to(ROOT).as_posix() not in linked]
        self.assertEqual(missing, [], "architecture pages not linked from README.md")


class ReferencePagesCoverTheCode(unittest.TestCase):
    def test_every_server_has_a_section(self):
        servers = _scripts("mcpservers")
        self.assertTrue(servers)
        bodies = sections(_page("servers.md")).values()
        missing = [s for s in servers if not any(f"mcpservers/{s}" in body for body in bodies)]
        self.assertEqual(missing, [], "servers without a section in docs/architecture/servers.md")

    def test_every_library_has_a_row(self):
        libs = [Path(name).stem for name in _scripts("libs")]
        self.assertTrue(libs)
        self.assertEqual(
            missing_rows(libs, _page("libraries.md")), [], "libs without a row in docs/architecture/libraries.md"
        )

    def test_every_hook_has_a_section(self):
        hooks = _scripts("hooks")
        self.assertTrue(hooks)
        headings = sections(_page("hooks.md"))
        missing = [h for h in hooks if h not in headings]
        self.assertEqual(missing, [], "hooks without a section in docs/architecture/hooks.md")

    def test_every_sqlite_table_has_a_row(self):
        tables: set[str] = set()
        for folder in ("libs", "mcpservers", "hooks", "tools"):
            for path in (ROOT / folder).glob("*.py"):
                tables |= created_tables(path.read_text(encoding="utf-8"))
        # Guards the scan: a literal DDL, a `{name}` template and one in a hook.
        self.assertLessEqual({"metrics", "session_models", "webfetch_denied_urls"}, tables)
        self.assertEqual(
            missing_rows(tables, _page("storage.md")), [], "tables without a row in docs/architecture/storage.md"
        )


class FlowsAndDecisions(unittest.TestCase):
    def test_every_flow_has_a_sequence_diagram(self):
        page = _page("flows.md")
        self.assertTrue(sections(page))
        self.assertEqual(sections_without(_SEQUENCE_DIAGRAM, page), [], "flows without a sequence diagram")

    def test_every_decision_links_its_source(self):
        page = _page("design-decisions.md")
        self.assertTrue(sections(page))
        self.assertEqual(sections_without(_SOURCE_LINE, page), [], "decisions without a `Source:` link")


class CoverageCheckersThemselves(unittest.TestCase):
    """As below: show that each reader finds things and reports what is missing."""

    def test_created_tables(self):
        source = (
            '"""Callers run their own CREATE TABLE IF NOT EXISTS against it."""\n'
            'A = "CREATE TABLE IF NOT EXISTS plain (id INTEGER)"\n'
            'B = "CREATE TABLE IF NOT EXISTS {name} (id INTEGER)"\n'
            'B.format(name="templated")\n'
            'B.format(name="templated_v8")\n'
        )
        self.assertEqual(created_tables(source), {"plain", "templated"})

    def test_a_placeholder_with_no_known_name_is_not_dropped(self):
        self.assertEqual(created_tables('"CREATE TABLE {table} (id INTEGER)"'), {"{table}"})
        self.assertEqual(created_tables('"CREATE TABLE {name} (id INTEGER)"'), {"{name}"})

    def test_missing_rows_and_sections(self):
        page = "## one.py\n\n| `a` | x |\n\nmentions `b` in prose\n\n## two.py\n"
        self.assertEqual(missing_rows(["a", "b"], page), ["b"])
        self.assertEqual(sorted(sections(page)), ["one.py", "two.py"])

    def test_sections_without_a_diagram_or_a_source_are_reported(self):
        page = (
            "## drawn\n\n```mermaid\nsequenceDiagram\n    A->>B: x\n```\n\nSource: [a](a.md)\n\n"
            "## other\n\n```mermaid\nflowchart LR\n```\n\nSource: none\n"
        )
        self.assertEqual(sections_without(_SEQUENCE_DIAGRAM, page), ["other"])
        self.assertEqual(sections_without(_SOURCE_LINE, page), ["other"])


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
