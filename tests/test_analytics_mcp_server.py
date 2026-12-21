#!/usr/bin/env python3
"""Tests for mcpservers/analytics_mcp_server.py.

Stdlib-only (unittest, no pytest) and no network -- needs neither a live model
nor a real database (every test points the metrics/savings DB at a temp path):

    .venv/bin/python -m unittest discover -s tests

The five tools were moved here from the compression server, so most of the
coverage below is that server's old test classes for them, retargeted.
"""

import importlib.util
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, str(REPO_ROOT / "libs"))
sys.path.insert(0, str(REPO_ROOT / "mcpservers"))


def _load_analytics_mcp_server():
    """Loads a FRESH copy of the module per call (its own MCPServer instance)."""
    spec = importlib.util.spec_from_file_location(
        "analytics_mcp_server", REPO_ROOT / "mcpservers" / "analytics_mcp_server.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class RegisteredToolSet(unittest.TestCase):
    def test_the_registered_tool_set_is_the_documented_one(self):
        mod = _load_analytics_mcp_server()
        tool_names = {info.name for info in mod.mcp._tool_manager.list_tools()}
        self.assertEqual(
            tool_names,
            {"savings_summary", "savings_detail", "savings_trend", "get_metrics", "record_metric"},
        )

    def test_the_server_is_named_analytics(self):
        # The name is the `mcp__analytics__` prefix permission rules and the
        # compress hook's exemption key off.
        mod = _load_analytics_mcp_server()
        self.assertEqual(mod.mcp.name, "analytics")

    def test_loading_it_imports_no_model_client_or_qdrant_stack(self):
        # The point of a separate server: it needs only `mcp` and the two SQLite
        # libraries, so it must not pull in the compression or Qdrant stacks.
        source = (REPO_ROOT / "mcpservers" / "analytics_mcp_server.py").read_text()
        for forbidden in ("openai", "lmstudio_client", "local_compress_lib", "qdrant_client", "fastembed", "trafilatura"):
            self.assertNotIn(f"import {forbidden}", source)
            self.assertNotIn(f"from {forbidden}", source)


class SavingsToolsReportTrackingOff(unittest.TestCase):
    """With tracking off the three savings tools return an explanatory string
    (not an exception), and never touch the database."""

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self._env_patch = mock.patch.dict(
            os.environ,
            {
                "CLAUDE_RUNWAY_TRACK_SAVINGS": "",
                "CLAUDE_RUNWAY_SAVINGS_DB": str(Path(self._tmpdir.name) / "savings.db"),
            },
        )
        self._env_patch.start()

    def tearDown(self):
        self._env_patch.stop()
        self._tmpdir.cleanup()

    def test_each_savings_tool_says_tracking_is_off(self):
        mod = _load_analytics_mcp_server()
        for result in (mod.savings_summary(), mod.savings_detail(), mod.savings_trend()):
            self.assertIn("Savings tracking is off", result)
        self.assertFalse((Path(self._tmpdir.name) / "savings.db").exists())

    def test_savings_summary_reads_the_ledger_when_tracking_is_on(self):
        with mock.patch.dict(os.environ, {"CLAUDE_RUNWAY_TRACK_SAVINGS": "1"}):
            mod = _load_analytics_mcp_server()
            result = mod.savings_summary(project="no-such-project", format="json")
        data = json.loads(result)
        self.assertIn("project_summary", data)
        self.assertEqual(data["session"]["project"], "no-such-project")

    def test_savings_detail_exports_the_per_model_table(self):
        # No network and no real cache: savings_detail reads the rates.
        env = {"CLAUDE_RUNWAY_TRACK_SAVINGS": "1", "CLAUDE_RUNWAY_FETCH_RATES": "0",
               "CLAUDE_RUNWAY_CACHE_DB": str(Path(self._tmpdir.name) / "cache.db")}
        with mock.patch.dict(os.environ, env):
            mod = _load_analytics_mcp_server()
            out = mod.savings_detail(project="no-such-project", format="csv", csv_table="models")
            error = mod.savings_detail(format="csv", csv_table="nope")
        self.assertTrue(out.startswith("model,requests,input_tokens,"), out)
        self.assertIn("'models'", error)

    def test_bad_arguments_are_input_errors(self):
        with mock.patch.dict(os.environ, {"CLAUDE_RUNWAY_TRACK_SAVINGS": "1"}):
            mod = _load_analytics_mcp_server()
            self.assertIn("unrecognised format", mod.savings_summary(format="xml"))
            self.assertIn("unrecognised bucket", mod.savings_trend(bucket="month"))


class SavingsToolsReportAReadFailure(unittest.TestCase):
    """A failed read names the real error and the database, and does not guess
    at corruption: the failure may well be a schema one."""

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self._db_path = Path(self._tmpdir.name) / "savings.db"
        self._env_patch = mock.patch.dict(
            os.environ,
            {"CLAUDE_RUNWAY_TRACK_SAVINGS": "1", "CLAUDE_RUNWAY_SAVINGS_DB": str(self._db_path)},
        )
        self._env_patch.start()

    def tearDown(self):
        self._env_patch.stop()
        self._tmpdir.cleanup()

    def test_each_savings_tool_reports_the_error_and_the_database_path(self):
        mod = _load_analytics_mcp_server()
        failure = sqlite3.OperationalError("no such column: raw_chars_sum")
        # current_session_id is stubbed so no live session on this machine is read.
        with mock.patch.object(mod.savings_ledger, "current_session_id", return_value=None), \
             mock.patch.object(mod.savings_ledger, "query_project_summary", side_effect=failure), \
             mock.patch.object(mod.savings_ledger, "query_trend", side_effect=failure):
            for tool in (mod.savings_summary, mod.savings_detail, mod.savings_trend):
                with self.subTest(tool=tool.__name__):
                    self.assertEqual(
                        tool(project="p"),
                        "Error: could not read savings data (OperationalError: no such column: raw_chars_sum). "
                        f"Database: {self._db_path}. This doesn't affect anything else.",
                    )

    def test_a_file_that_is_not_a_database_keeps_sqlites_own_wording(self):
        self._db_path.write_bytes(b"this is not a sqlite database" * 100)
        mod = _load_analytics_mcp_server()
        with mock.patch.object(mod.savings_ledger, "current_session_id", return_value=None):
            result = mod.savings_trend(project="p")
        self.assertIn("DatabaseError: file is not a database", result)
        self.assertIn(str(self._db_path), result)


class RecordMetricAcceptsDictOrJsonStringMetadata(unittest.TestCase):
    """record_metric's `metadata` parameter was previously documented and
    typed as a JSON string only, but some MCP clients (confirmed live:
    Claude Code itself) silently coerce a string argument that happens to
    parse as a JSON object into a native dict before this tool ever sees
    it -- bypassing that declared `string` schema type entirely. The fix
    below widens the parameter to accept either shape directly, rather than
    erroring on the coerced-dict case with "metadata must be valid JSON" (a
    `TypeError` from `json.loads(dict)`, caught and misreported as a
    JSON-parse failure even though the value was never invalid to begin
    with)."""

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self._db_path = str(Path(self._tmpdir.name) / "metrics.db")
        self._env_patch = mock.patch.dict(os.environ, {"CLAUDE_RUNWAY_METRICS_DB": self._db_path})
        self._env_patch.start()

    def tearDown(self):
        self._env_patch.stop()
        self._tmpdir.cleanup()

    def test_metadata_as_json_string_still_works(self):
        mod = _load_analytics_mcp_server()
        result = mod.record_metric(
            "autowork", "ticket_merged", metadata='{"issue": 211, "pr": 260}'
        )
        self.assertEqual(result, "OK")
        rows = mod.metrics_lib.MetricsStore().detail("autowork")
        self.assertEqual(rows[0]["metadata"], {"issue": 211, "pr": 260})

    def test_metadata_as_already_parsed_dict_is_accepted(self):
        mod = _load_analytics_mcp_server()
        result = mod.record_metric(
            "autowork", "ticket_merged", metadata={"issue": 211, "pr": 260}
        )
        self.assertEqual(result, "OK")
        rows = mod.metrics_lib.MetricsStore().detail("autowork")
        self.assertEqual(rows[0]["metadata"], {"issue": 211, "pr": 260})

    def test_metadata_as_list_is_still_rejected(self):
        mod = _load_analytics_mcp_server()
        result = mod.record_metric("autowork", "ticket_merged", metadata='["not", "a", "dict"]')
        self.assertTrue(result.startswith("Error:"))
        self.assertIn("must be a JSON object", result)

    def test_metadata_as_invalid_json_string_is_still_rejected(self):
        mod = _load_analytics_mcp_server()
        result = mod.record_metric("autowork", "ticket_merged", metadata="{not valid json")
        self.assertTrue(result.startswith("Error:"))
        self.assertIn("must be valid JSON", result)

    def test_metadata_omitted_still_works(self):
        mod = _load_analytics_mcp_server()
        result = mod.record_metric("autowork", "ticket_merged")
        self.assertEqual(result, "OK")


class GetMetricsSessionIdFilter(unittest.TestCase):
    """get_metrics gained an optional session_id passthrough for
    view="summary"/"by_event_type" -- covers the MCP tool surface on top of
    tests/test_metrics_lib.py's own MetricsStore-level coverage of the
    underlying filter."""

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self._db_path = str(Path(self._tmpdir.name) / "metrics.db")
        self._env_patch = mock.patch.dict(os.environ, {"CLAUDE_RUNWAY_METRICS_DB": self._db_path})
        self._env_patch.start()

    def tearDown(self):
        self._env_patch.stop()
        self._tmpdir.cleanup()

    def test_summary_view_narrows_to_session_id(self):
        mod = _load_analytics_mcp_server()
        store = mod.metrics_lib.MetricsStore()
        store.record("autowork", "ticket_merged", value=1.0, session_id="issue-248-100000")
        store.record("autowork", "ticket_merged", value=1.0, session_id="issue-249-110000")

        result = mod.get_metrics("autowork", view="summary", session_id="issue-248-100000", format="json")
        import json as _json
        data = _json.loads(result)["data"]
        self.assertEqual(data["event_count"], 1)
        self.assertEqual(data["total_value"], 1.0)

    def test_by_event_type_view_narrows_to_session_id(self):
        mod = _load_analytics_mcp_server()
        store = mod.metrics_lib.MetricsStore()
        store.record("autowork", "ticket_merged", value=1.0, session_id="issue-248-100000")
        store.record("autowork", "ticket_blocked", value=1.0, session_id="issue-249-110000")

        result = mod.get_metrics("autowork", view="by_event_type", session_id="issue-248-100000", format="json")
        import json as _json
        data = _json.loads(result)["data"]
        self.assertEqual(len(data), 1)
        self.assertEqual(data[0]["event_type"], "ticket_merged")

    def test_omitting_session_id_keeps_unfiltered_summary(self):
        mod = _load_analytics_mcp_server()
        store = mod.metrics_lib.MetricsStore()
        store.record("autowork", "ticket_merged", value=1.0, session_id="issue-248-100000")
        store.record("autowork", "ticket_merged", value=1.0, session_id="issue-249-110000")

        result = mod.get_metrics("autowork", view="summary", format="json")
        import json as _json
        data = _json.loads(result)["data"]
        self.assertEqual(data["event_count"], 2)

    def test_trend_view_ignores_session_id_without_erroring(self):
        # session_id has no effect on trend() --
        # passing it must not raise or otherwise break the trend view.
        mod = _load_analytics_mcp_server()
        store = mod.metrics_lib.MetricsStore()
        store.record("autowork", "ticket_merged", value=1.0, session_id="issue-248-100000")
        store.record("autowork", "ticket_merged", value=1.0, session_id="issue-249-110000")

        result = mod.get_metrics("autowork", view="trend", bucket="day", session_id="issue-248-100000", format="json")
        import json as _json
        data = _json.loads(result)["data"]
        # Both rows count toward the trend regardless of session_id -- it's
        # simply not applied there.
        self.assertEqual(sum(r["event_count"] for r in data), 2)

    def test_summary_view_empty_filter_names_the_session_not_the_whole_metric(self):
        """Copilot review (round 4): a session_id filter that
        matches nothing must not claim the metric_id as a whole has no
        events -- it has plenty, just not under this session_id."""
        mod = _load_analytics_mcp_server()
        store = mod.metrics_lib.MetricsStore()
        store.record("autowork", "ticket_merged", value=1.0, session_id="issue-249-110000")

        result = mod.get_metrics("autowork", view="summary", session_id="no-such-session", format="text")
        self.assertIn("no-such-session", result)
        self.assertNotIn("No events recorded yet for this metric_id.", result)

    def test_by_event_type_view_empty_filter_names_the_session_not_the_whole_metric(self):
        mod = _load_analytics_mcp_server()
        store = mod.metrics_lib.MetricsStore()
        store.record("autowork", "ticket_merged", value=1.0, session_id="issue-249-110000")

        result = mod.get_metrics("autowork", view="by_event_type", session_id="no-such-session", format="text")
        self.assertIn("no-such-session", result)
        self.assertNotIn("No events recorded yet for this metric_id.", result)


class GetMetricsDetailView(unittest.TestCase):
    """get_metrics gained a "detail" view -- raw per-event rows
    with deserialized metadata, most recent first. Covers the MCP tool
    surface on top of tests/test_metrics_lib.py's own MetricsStore-level
    coverage of the underlying detail()/format_detail_view()."""

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self._db_path = str(Path(self._tmpdir.name) / "metrics.db")
        self._env_patch = mock.patch.dict(os.environ, {"CLAUDE_RUNWAY_METRICS_DB": self._db_path})
        self._env_patch.start()

    def tearDown(self):
        self._env_patch.stop()
        self._tmpdir.cleanup()

    def test_detail_view_returns_rows_with_metadata(self):
        mod = _load_analytics_mcp_server()
        store = mod.metrics_lib.MetricsStore()
        store.record("autowork", "ticket_merged", value=1.0, metadata={"model": "claude-sonnet-5", "rounds": 5})

        result = mod.get_metrics("autowork", view="detail", format="json")
        import json as _json
        data = _json.loads(result)["data"]
        self.assertEqual(len(data), 1)
        self.assertEqual(data[0]["metadata"], {"model": "claude-sonnet-5", "rounds": 5})

    def test_n_is_reused_as_the_row_limit(self):
        mod = _load_analytics_mcp_server()
        store = mod.metrics_lib.MetricsStore()
        for i in range(5):
            store.record("autowork", "x", value=1.0, event_timestamp=f"2026-09-0{i + 1}T00:00:00Z")

        result = mod.get_metrics("autowork", view="detail", n=2, format="json")
        import json as _json
        data = _json.loads(result)["data"]
        self.assertEqual(len(data), 2)
        self.assertEqual(data[0]["event_timestamp"], "2026-09-05T00:00:00Z")

    def test_detail_view_narrows_to_session_id(self):
        mod = _load_analytics_mcp_server()
        store = mod.metrics_lib.MetricsStore()
        store.record("autowork", "ticket_merged", value=1.0, session_id="issue-249-100000")
        store.record("autowork", "ticket_merged", value=1.0, session_id="issue-250-110000")

        result = mod.get_metrics("autowork", view="detail", session_id="issue-249-100000", format="json")
        import json as _json
        data = _json.loads(result)["data"]
        self.assertEqual(len(data), 1)
        self.assertEqual(data[0]["session_id"], "issue-249-100000")

    def test_detail_view_empty_filter_names_the_session_not_the_whole_metric(self):
        mod = _load_analytics_mcp_server()
        store = mod.metrics_lib.MetricsStore()
        store.record("autowork", "ticket_merged", value=1.0, session_id="issue-249-110000")

        result = mod.get_metrics("autowork", view="detail", session_id="no-such-session", format="text")
        self.assertIn("no-such-session", result)
        self.assertNotIn("No events recorded yet for this metric_id.", result)

    def test_unrecognised_view_error_lists_detail_as_valid(self):
        mod = _load_analytics_mcp_server()
        result = mod.get_metrics("autowork", view="bogus")
        self.assertIn("detail", result)

    def test_direct_negative_limit_is_rejected_not_unbounded(self):
        # get_metrics's own n<1 check already prevents this via the MCP
        # surface -- this exercises detail()'s own independent guard (see
        # test_metrics_lib.py's Detail class for the direct-library-call
        # reproduction this backs).
        mod = _load_analytics_mcp_server()
        store = mod.metrics_lib.MetricsStore()
        store.record("autowork", "x", value=1.0)
        with self.assertRaises(ValueError):
            store.detail("autowork", limit=-1)


class GetMetricsBucketAndNScopedToRelevantViews(unittest.TestCase):
    """Copilot review: bucket/n are documented as "ignored" for
    views that don't consume them, but were validated unconditionally --
    an irrelevant bucket="month" or n=0 alongside view="summary" rejected
    an otherwise-valid call. Scoped so only the views that actually use
    each argument validate it."""

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self._db_path = str(Path(self._tmpdir.name) / "metrics.db")
        self._env_patch = mock.patch.dict(os.environ, {"CLAUDE_RUNWAY_METRICS_DB": self._db_path})
        self._env_patch.start()

    def tearDown(self):
        self._env_patch.stop()
        self._tmpdir.cleanup()

    def test_summary_ignores_irrelevant_bad_bucket(self):
        mod = _load_analytics_mcp_server()
        store = mod.metrics_lib.MetricsStore()
        store.record("autowork", "ticket_merged", value=1.0)
        result = mod.get_metrics("autowork", view="summary", bucket="month", format="json")
        self.assertNotIn("Error:", result)

    def test_summary_ignores_irrelevant_bad_n(self):
        mod = _load_analytics_mcp_server()
        store = mod.metrics_lib.MetricsStore()
        store.record("autowork", "ticket_merged", value=1.0)
        result = mod.get_metrics("autowork", view="summary", n=0, format="json")
        self.assertNotIn("Error:", result)

    def test_by_event_type_ignores_irrelevant_bad_bucket(self):
        mod = _load_analytics_mcp_server()
        store = mod.metrics_lib.MetricsStore()
        store.record("autowork", "ticket_merged", value=1.0)
        result = mod.get_metrics("autowork", view="by_event_type", bucket="month", format="json")
        self.assertNotIn("Error:", result)

    def test_detail_ignores_irrelevant_bad_bucket(self):
        mod = _load_analytics_mcp_server()
        store = mod.metrics_lib.MetricsStore()
        store.record("autowork", "ticket_merged", value=1.0)
        result = mod.get_metrics("autowork", view="detail", bucket="month", format="json")
        self.assertNotIn("Error:", result)

    def test_trend_still_validates_bucket(self):
        mod = _load_analytics_mcp_server()
        result = mod.get_metrics("autowork", view="trend", bucket="month")
        self.assertIn("Error:", result)

    def test_trend_still_validates_n(self):
        mod = _load_analytics_mcp_server()
        result = mod.get_metrics("autowork", view="trend", n=0)
        self.assertIn("Error:", result)

    def test_detail_still_validates_n_since_n_is_its_row_limit(self):
        mod = _load_analytics_mcp_server()
        result = mod.get_metrics("autowork", view="detail", n=0)
        self.assertIn("Error:", result)


class WordingForTheMovedToolsStaysInSync(unittest.TestCase):
    """The template and the two skills name the five tools and say where they
    live; this pins that wording so it cannot drift from the server again."""

    _TOOLS = ("savings_summary", "savings_detail", "savings_trend", "get_metrics", "record_metric")

    def _read(self, *parts):
        return (REPO_ROOT.joinpath(*parts)).read_text(encoding="utf-8")

    def test_claude_md_template_has_an_opt_in_analytics_section(self):
        text = self._read("templates", "CLAUDE.md.template")
        self.assertIn("## Analytics (opt-in MCP server)", text)
        section = text.split("## Analytics (opt-in MCP server)", 1)[1]
        for name in self._TOOLS:
            self.assertIn(f"`{name}", section)
        # A missing block means an error, not missing data.
        self.assertIn("unknown-tool error", section)
        self.assertIn("init --track-savings", section)
        for cli in ("tools/memory_bank_report.py", "tools/autowork_cost.py report",
                    "tools/context_breakdown.py", "tools/report_tool_counts.py"):
            self.assertIn(cli, section)

    def test_local_compression_section_no_longer_claims_the_moved_tools(self):
        text = self._read("templates", "CLAUDE.md.template")
        compression = text.split("## Local compression (LM Studio MCP)", 1)[1].split("## Analytics", 1)[0]
        self.assertIn("Five tools from the `local-compress` server", compression)
        self.assertNotIn("Four tools", compression)

    def test_cr_savings_names_the_three_savings_tools_and_the_analytics_server(self):
        text = self._read("skills", "cr-savings", "SKILL.md")
        for name in ("savings_summary", "savings_detail", "savings_trend"):
            self.assertIn(name, text)
        self.assertIn("`analytics`", text)
        self.assertNotIn("from the `local-compress` server", text)

    def test_cr_metrics_lists_writers_points_at_savings_and_the_clis(self):
        text = self._read("skills", "cr-metrics", "SKILL.md")
        self.assertIn("`autowork`", text)
        self.assertIn("ticket_cost", text)
        self.assertIn("`memory-bank`", text)
        self.assertIn("/cr-savings", text)
        self.assertIn("`analytics`", text)
        self.assertNotIn("from the `local-compress` server", text)
        for cli in ("tools/autowork_cost.py report", "tools/memory_bank_report.py",
                    "tools/context_breakdown.py", "tools/report_tool_counts.py"):
            self.assertIn(cli, text)

    def test_autowork_skill_says_record_metric_needs_the_analytics_server(self):
        text = self._read(".claude", "skills", "cr-gh-autowork", "SKILL.md")
        self.assertIn("`analytics` MCP server", text)
        self.assertNotIn("mcp__local-compress__record_metric", text)

    def test_setup_skill_reads_the_metrics_override_from_every_block_that_can_hold_it(self):
        text = self._read("skills", "cr-setup", "SKILL.md")
        line = next(l for l in text.splitlines() if l.startswith("- `CLAUDE_RUNWAY_METRICS_DB` from"))
        for block in ("analytics.env", "memory-bank.env", "local-compress.env"):
            self.assertIn(block, line)

    def test_the_mcp_template_has_an_opt_in_analytics_block(self):
        template = json.loads(self._read("templates", "mcp.json.template"))
        block = template["mcpServers"]["analytics"]
        self.assertEqual(block["args"], ["/absolute/path/to/mcpservers/analytics_mcp_server.py"])
        self.assertIn("OPTIONAL", block["_comment"])


if __name__ == "__main__":
    unittest.main()
