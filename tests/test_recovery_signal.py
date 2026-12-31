"""The recovery record must be auditable, not just well-formed.

The journals in the run corpus showed the shape being obeyed while the content
was empty: ``fallback`` set by nobody, ``validation`` blank on degraded records,
and a review flag with nothing to review.  These tests pin the signal, not the
schema.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agent_common import recovery as r


def degraded(**overrides):
    payload = dict(
        run_id="run",
        event_id="run-0001",
        timestamp="2026-01-01T00:00:00Z",
        sequence=1,
        code="PARTIAL_RESULT",
        tier=2,
        operation="repair",
        failure="the repair left two findings unverified",
        recovery_action="continue with the verified subset",
        outcome="degraded",
        omissions=["R02 nox wrapper not exercised"],
        affected_outputs=["/run/repair.md"],
        validation="12 checks: 1 passed, 0 failed, 11 not pass/fail",
        human_review=True,
    )
    payload.update(overrides)
    return r.RecoveryRecord(**payload)


class StatusTests(unittest.TestCase):
    def test_a_canonical_status_has_no_detail(self):
        self.assertEqual(r.normalize_status("completed"), ("completed", ""))
        self.assertEqual(r.normalize_status("Completed"), ("completed", ""))

    def test_a_variant_keeps_its_detail(self):
        self.assertEqual(
            r.normalize_status("interrupted (operator)"),
            ("interrupted", "interrupted (operator)"),
        )

    def test_an_unknown_status_is_unknown_not_failed(self):
        # Recording "failed" would assert a failure nobody observed (and turned
        # "completed with warnings" into "failed" in the report).
        status, detail = r.normalize_status("mystery")
        self.assertEqual(status, "unknown")
        self.assertEqual(detail, "mystery")

    def test_an_empty_status_is_unknown(self):
        self.assertEqual(r.normalize_status(""), ("unknown", "no status was recorded"))

    def test_an_unknown_status_never_renders_as_failed(self):
        text = r.render_run_markdown(
            "run-1", status="completed with warnings", records=[]
        )
        self.assertIn("Status: **unknown**", text)
        self.assertIn("Status detail: `completed with warnings`", text)


class ReviewTests(unittest.TestCase):
    def test_the_continuing_outcomes_need_no_review(self):
        for outcome in ("recorded", "continued", "retried", "recovered"):
            self.assertFalse(r.review_required(outcome), outcome)

    def test_every_other_outcome_needs_review(self):
        for outcome in ("degraded", "skipped", "paused", "exhausted", "failed", "terminated"):
            self.assertTrue(r.review_required(outcome), outcome)

    def test_an_unknown_outcome_fails_safe(self):
        self.assertTrue(r.review_required("unheard-of"))


class AuditGapTests(unittest.TestCase):
    def test_a_complete_degraded_record_has_no_gaps(self):
        self.assertEqual(r.audit_gaps(degraded()), [])

    def test_an_empty_degraded_record_names_every_gap(self):
        gaps = r.audit_gaps(
            degraded(
                omissions=[],
                affected_outputs=[],
                validation="",
                human_review=False,
            )
        )
        self.assertIn("degraded result without omissions", gaps)
        self.assertIn("degraded result without affected outputs", gaps)
        self.assertIn("degraded result without a validation line", gaps)
        self.assertIn("a review-required outcome is not flagged for review", gaps)

    def test_a_retried_record_needs_only_a_recovery_action(self):
        record = degraded(outcome="retried", omissions=[], affected_outputs=[], validation="", human_review=False)
        self.assertEqual(r.audit_gaps(record), [])


class RenderTests(unittest.TestCase):
    def test_the_render_names_the_canonical_status_and_the_detail(self):
        text = r.render_run_markdown(
            "run-1", status="interrupted (operator)", records=[]
        )
        self.assertIn("Status: **interrupted**", text)
        self.assertIn("Status detail: `interrupted (operator)`", text)

    def test_a_review_checklist_is_rendered(self):
        text = r.render_run_markdown("run-1", status="partial", records=[degraded()])
        self.assertIn("### Review checklist", text)
        self.assertIn("omission: R02 nox wrapper not exercised", text)

    def test_the_configuration_is_json(self):
        text = r.render_run_markdown(
            "run-1",
            status="completed",
            records=[],
            configuration={"exit_code": 0, "fail_tier": "CRITICAL"},
        )
        self.assertIn('{"exit_code": 0, "fail_tier": "CRITICAL"}', text)


class SupersedeTests(unittest.TestCase):
    def test_a_stale_in_progress_manifest_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            journal = r.RecoveryJournal(Path(directory) / "rec", "run-a")
            journal.start({"command": "first"})
            second = r.RecoveryJournal(Path(directory) / "rec", "run-a")
            second.start({"command": "second"})
            superseded = json.loads(
                (Path(directory) / "rec" / "run.superseded.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(superseded["status"], "interrupted")
            self.assertIn("superseded", superseded["status_detail"])
            live = json.loads(
                (Path(directory) / "rec" / "run.json").read_text(encoding="utf-8")
            )
            self.assertEqual(live["status"], "in_progress")

    def test_finalize_stores_the_canonical_status(self):
        with tempfile.TemporaryDirectory() as directory:
            journal = r.RecoveryJournal(Path(directory) / "rec", "run-a")
            journal.start({})
            journal.finalize("interrupted (operator)")
            manifest = json.loads(
                (Path(directory) / "rec" / "run.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["status"], "interrupted")
            self.assertEqual(manifest["status_detail"], "interrupted (operator)")


class UnknownStatusRenderTests(unittest.TestCase):
    def test_a_family_with_a_note_keeps_the_family(self):
        # "partial (recovered)" names a family the caller stated precisely; it
        # kept that family even when unknown values still rendered as "unknown".
        text = r.render_run_markdown(
            "run-1", status="partial (recovered)", records=[]
        )
        self.assertIn("Status: **partial**", text)
        self.assertIn("partial (recovered)", text)

    def test_an_unrecognised_variant_is_unknown(self):
        text = r.render_run_markdown(
            "run-1", status="completed with warnings", records=[]
        )
        self.assertIn("Status: **unknown**", text)
        self.assertIn("completed with warnings", text)


class PortedStatusTests(unittest.TestCase):
    """Spellings paper-refine actually records must keep their family."""

    def test_the_human_spelling_of_in_progress_is_canonical(self):
        for spelling in ("IN PROGRESS", "in progress", "in-progress"):
            self.assertEqual(r.normalize_status(spelling)[0], "in_progress")

    def test_a_family_with_a_note_keeps_the_family(self):
        status, detail = r.normalize_status(
            "partial (not every configured round is complete)"
        )
        self.assertEqual(status, "partial")
        self.assertIn("not every configured round", detail)

    def test_paper_refine_run_statuses_are_canonical(self):
        for status in ("degraded", "terminated"):
            self.assertEqual(r.normalize_status(status), (status, ""))

    def test_mark_interrupted_marks_a_canonically_rendered_live_section(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "RECOVERY.md"
            report = r.MarkdownReport(path)
            report.upsert_section(
                "crashed",
                r.render_run_markdown("crashed", status="in_progress", records=[]),
            )
            report.upsert_section(
                "live",
                r.render_run_markdown("live", status="in_progress", records=[]),
            )
            self.assertEqual(report.mark_interrupted("live"), 1)
            text = path.read_text(encoding="utf-8")
            self.assertIn("INTERRUPTED", text)
            self.assertIn("Status: **in_progress**", text)  # the live one


class JournalAppendRedactionTests(unittest.TestCase):
    """The public journal append is redacted, not only the controller path (F40)."""

    def test_a_direct_append_cannot_write_a_credential(self):
        with tempfile.TemporaryDirectory() as directory:
            journal = r.RecoveryJournal(Path(directory) / "rec", "r1")
            journal.start({"command": "x"})
            self.assertTrue(
                journal.append(
                    {
                        "event_id": "r1-0001",
                        "sequence": 1,
                        "message": "api_key=SECRET",
                        "context": {"api_key": "SECRET"},
                        "nested": {"token": "SECRET"},
                    }
                )
            )
            text = (Path(directory) / "rec" / "recovery.jsonl").read_text(
                encoding="utf-8"
            )
        self.assertNotIn("SECRET", text)
        self.assertIn("<redacted>", text)



class _Fixes20261215RecoveryTests(unittest.TestCase):
    """Regression tests for the 2026-12-15 verified recovery findings."""

    def test_status_detail_and_run_id_are_redacted_in_report_and_manifest(self):
        import tempfile
        from pathlib import Path

        rendered = r.render_run_markdown(
            "run-token=ID",
            status="failed (token=SECRET)",
            records=[],
        )
        self.assertNotIn("SECRET", rendered)
        self.assertNotIn("token=ID", rendered)
        with tempfile.TemporaryDirectory() as directory:
            journal = r.RecoveryJournal(Path(directory) / "rec", "r1")
            journal.start()
            manifest = journal.finalize("failed (token=SECRET)")
            saved = (Path(directory) / "rec" / "run.json").read_text(encoding="utf-8")
        self.assertNotIn("SECRET", saved)
        self.assertNotIn("SECRET", manifest["status_detail"])

    def test_journal_coerced_timestamp_and_ids_are_sanitized(self):
        md = r.render_run_markdown(
            "r",
            status="completed",
            records=[{
                "run_id": "r",
                "event_id": "r-1",
                "timestamp": "2026-01-01\ntoken=SECRET",
                "sequence": 1,
                "code": "X",
                "tier": 3,
                "operation": "op",
                "failure": "f",
                "recovery_action": "a",
                "outcome": "recorded",
            }],
        )
        self.assertNotIn("SECRET", md)
        self.assertNotIn("2026-01-01\ntoken", md)
        record = r.RecoveryRecord(
            run_id="r",
            event_id="e",
            timestamp="2026-01-01\ntoken=SECRET",
            sequence=1,
            code="X",
            tier=3,
            operation="op",
            failure="f",
            recovery_action="a",
        )
        self.assertNotIn("SECRET", record.to_markdown())

    def test_failed_fallback_keeps_the_validation_field(self):
        controller = r.RecoveryController(run_id="r")

        def fallback(error):
            raise ValueError("fallback failed")

        def operation(attempt):
            raise RuntimeError("boom")

        result = controller.run_with_recovery(
            r.Diagnostic(r.TIER_ERROR, "X", "op", "m"),
            "retry",
            operation,
            max_attempts=1,
            fallback=fallback,
            validation="checked",
        )
        self.assertEqual(result.record.validation, "checked")

    def test_flush_audit_logs_audit_failure_alerts(self):
        import tempfile
        from pathlib import Path

        logs = []
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            blocker = root / "not-a-dir"
            blocker.write_text("x", encoding="utf-8")
            journal = r.RecoveryJournal(
                blocker, "r1", fallback_directory=root / "fallback"
            )
            journal.start()
            controller = r.RecoveryController(
                run_id="r1", journal=journal, logger=logs.append
            )
            controller.warn("CODE", "op", "msg", recovery_action="x")
            alerts = controller.flush_audit()
        self.assertTrue(alerts)
        self.assertTrue(
            any("TIER-WARNING-AUDIT_WRITE_FAILED" in line for line in logs)
        )

    def test_markdown_report_fallback_does_not_create_missing_parents(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            primary = root / "missing" / "RECOVERY.md"
            fallback = root / "missing-fallback" / "deep" / "RECOVERY.md"
            with self.assertRaises(r.ReportWriteError):
                r.MarkdownReport(primary, fallback_path=fallback).upsert_section(
                    "r1", "body"
                )
            self.assertFalse(fallback.parent.exists())

    def test_an_infinite_journal_sequence_is_tolerated(self):
        self.assertEqual(r.record_sequence({"sequence": 1e400}), 0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "j"
            path.mkdir()
            (path / "recovery.jsonl").write_text(
                '{"event_id":"r-1","sequence":1e400}\n', encoding="utf-8"
            )
            journal = r.RecoveryJournal(path, "r")
            self.assertEqual(len(journal.records()), 1)
            self.assertEqual(journal.next_event_id(), "r-0002")

    def test_identical_records_without_event_id_both_survive(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "j"
            journal = r.RecoveryJournal(path, "r")
            journal.append({"sequence": 1, "x": "a"})
            with open(path / "recovery.jsonl", "a", encoding="utf-8") as handle:
                handle.write('{"sequence": 1, "x": "a"}\n')
            self.assertEqual(len(journal.records()), 2)


class _VerifiedRecoveryFixes20261227Tests(unittest.TestCase):
    """Regression cases for the 2026-12-27 verified recovery findings."""

    def test_unicode_line_separators_round_trip_in_journal(self):
        with tempfile.TemporaryDirectory() as directory:
            journal = r.RecoveryJournal(Path(directory) / "rec", "run-1")
            journal.start()
            controller = r.RecoveryController(
                run_id="run-1", journal=journal, logger=lambda line: None
            )
            controller.emit(
                r.Diagnostic(
                    r.TIER_WARNING,
                    "BAD",
                    "op",
                    "problem",
                    context={"note": "a\u2028b\u2029c\u0085d"},
                ),
                recovery_action="retry",
                outcome="degraded",
                omissions=["x"],
                affected_outputs=["y"],
                validation="v",
                human_review=True,
            )
            self.assertEqual(len(journal.records()), 1)
            self.assertEqual(journal.finalize("completed")["status"], "partial")
        self.assertEqual(r._one_line("a\u0085b"), "a b")

    def test_fallback_report_title_is_preserved_on_fallback_write(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            primary = root / "missing-parent" / "RECOVERY.md"
            fallback = root / "fb" / "RECOVERY.md"
            fallback.parent.mkdir()
            fallback.write_text(
                "# Recovery report (fallback)\n\n"
                "<!-- recovery-run:r1 -->\nold\n<!-- /recovery-run:r1 -->\n",
                encoding="utf-8",
            )
            report = r.MarkdownReport(
                primary, fallback_path=fallback, title="Recovery report"
            )
            self.assertTrue(
                report.read().startswith("# Recovery report (fallback)\n")
            )
            report.upsert_section("r2", "body")
            self.assertTrue(
                fallback.read_text(encoding="utf-8").startswith(
                    "# Recovery report (fallback)\n"
                )
            )

    def test_orphan_start_marker_does_not_swallow_later_sections(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "RECOVERY.md"
            path.write_text(
                "# Recovery report\n\n<!-- recovery-run:rA -->\npartial old\n",
                encoding="utf-8",
            )
            report = r.MarkdownReport(path)
            report.upsert_section("rB", "body B")
            report.upsert_section("rA", "body A1")
            report.upsert_section("rA", "body A2")
            text = path.read_text(encoding="utf-8")
            self.assertIn("body B", text)
            self.assertIn("body A2", text)

    def test_concurrent_process_appenders_keep_unique_event_ids(self):
        import os
        import subprocess
        import sys

        root = Path(__file__).resolve().parents[1]
        code = (
            "import sys\n"
            "from agent_common import recovery\n"
            "j=recovery.RecoveryJournal(sys.argv[1],'run1'); j.start()\n"
            "for i in range(15):\n"
            "    j.append({'code':'C','tier':2,'operation':'op',"
            "'failure':'f'+sys.argv[2]+str(i),'recovery_action':'a',"
            "'sequence':i+1})\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            journal_dir = Path(directory) / "rec"
            env = dict(os.environ)
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
            processes = [
                subprocess.Popen(
                    [sys.executable, "-c", code, str(journal_dir), tag],
                    env=env,
                )
                for tag in ("A", "B")
            ]
            for process in processes:
                self.assertEqual(process.wait(timeout=30), 0)
            lines = (journal_dir / "recovery.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
            records = r.RecoveryJournal(journal_dir, "run1").records()
            self.assertEqual(len(lines), 30)
            self.assertEqual(len(records), 30)
            self.assertEqual(
                len({record.get("event_id") for record in records}), 30
            )

    def test_append_keeps_event_id_and_sequence_consistent(self):
        with tempfile.TemporaryDirectory() as directory:
            journal = r.RecoveryJournal(directory, "r")
            journal.start()
            journal.append({"sequence": 5, "code": "A", "outcome": "recorded"})
            journal.append(
                {"event_id": "r-0006", "code": "B", "outcome": "recorded"}
            )
            records = journal.records()
            self.assertEqual(
                [(item.get("event_id"), item.get("sequence")) for item in records],
                [("r-0005", 5), ("r-0006", 6)],
            )

    def test_start_preserves_malformed_previous_manifest_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            journal_dir = Path(directory) / "rec"
            journal_dir.mkdir()
            (journal_dir / "run.json").write_text("{not json", encoding="utf-8")
            journal = r.RecoveryJournal(journal_dir, "r")
            self.assertTrue(journal.start())
            self.assertEqual(
                (journal_dir / "run.superseded.json").read_text(encoding="utf-8"),
                "{not json",
            )
            self.assertIn(
                "JOURNAL_MANIFEST_SUPERSEDED",
                [alert["code"] for alert in journal.audit_errors],
            )


class _RepairRecoveryFixes20261228Tests(unittest.TestCase):
    """Regression cases for the 2026-12-28 repair round (R01)."""

    def test_pending_event_ids_survive_seed_refresh(self):
        import os

        with tempfile.TemporaryDirectory() as directory:
            journal_dir = Path(directory) / "rec"
            journal = r.RecoveryJournal(journal_dir, "r")
            journal.start()
            os.chmod(journal_dir, 0o500)
            try:
                journal.append({"code": "A", "outcome": "recorded"})
                journal.append(
                    {"sequence": 1, "code": "B", "outcome": "recorded"}
                )
            finally:
                os.chmod(journal_dir, 0o700)
            journal.flush_pending()
            records = journal.records()
        self.assertEqual(len(records), 2)
        self.assertEqual(
            len({item.get("event_id") for item in records}), 2
        )

class JournalSupersessionTests(unittest.TestCase):
    def test_completed_manifest_keeps_finish_and_detail(self):
        import datetime

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = r.RecoveryJournal(root, "first", clock=lambda: datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc))
            first.start()
            original = first.finalize("completed (validated)")
            second = r.RecoveryJournal(root, "second", clock=lambda: datetime.datetime(2020, 1, 2, tzinfo=datetime.timezone.utc))
            second.start()
            archived = json.loads((root / "run.superseded.json").read_text())
            self.assertEqual(archived["finished_at"], original["finished_at"])
            self.assertIn(original["status_detail"], archived["status_detail"])


class JournalRunScopeTests(unittest.TestCase):
    def test_finalize_uses_only_its_run_records(self):
        with tempfile.TemporaryDirectory() as directory:
            first = r.RecoveryJournal(directory, "first")
            first.start()
            first.append({"run_id": "first", "outcome": "degraded"})
            self.assertEqual(first.finalize("completed")["status"], "partial")
            second = r.RecoveryJournal(directory, "second")
            second.start()
            self.assertEqual(second.finalize("completed")["status"], "completed")
            self.assertEqual(len(second.records()), 1)
            second.append({"outcome": "degraded"})
            self.assertEqual(second.finalize("completed")["status"], "partial")


class ControllerIdentityTests(unittest.TestCase):
    def test_journal_lock_is_released_before_logging(self):
        with tempfile.TemporaryDirectory() as directory:
            journal = r.RecoveryJournal(directory, "same")
            depths = []
            controller = r.RecoveryController(
                run_id="same", journal=journal,
                logger=lambda line: depths.append(journal._file_lock_depth),
            )
            controller.emit(r.Diagnostic(2, "BAD", "op", "failure"),
                            recovery_action="retry")
            self.assertEqual(depths, [0])

    def test_concurrent_emit_returns_persisted_ids(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as directory:
            first = r.RecoveryJournal(directory, "same")
            second = r.RecoveryJournal(directory, "same")
            controllers = [
                r.RecoveryController(run_id="same", journal=j, logger=lambda line: None)
                for j in (first, second)
            ]
            allocated = Event()
            second_done = Event()
            original = first._allocate_event_id

            def pause_after_allocation():
                result = original()
                allocated.set()
                second_done.wait(0.5)
                return result

            def emit(controller):
                return controller.emit(r.Diagnostic(2, "BAD", "op", "failure"),
                                       recovery_action="retry")

            def emit_second():
                try:
                    return emit(controllers[1])
                finally:
                    second_done.set()

            with patch.object(first, "_allocate_event_id", side_effect=pause_after_allocation):
                with ThreadPoolExecutor(max_workers=2) as executor:
                    one = executor.submit(emit, controllers[0])
                    self.assertTrue(allocated.wait(5))
                    two = executor.submit(emit_second)
                    returned = [one.result(5), two.result(5)]
            self.assertEqual(
                sorted((item.event_id, item.sequence) for item in returned),
                sorted((item["event_id"], item["sequence"]) for item in first.records()),
            )


class JournalFilenameTests(unittest.TestCase):
    @unittest.skipUnless(r.fcntl is not None, "requires POSIX flock")
    def test_journal_lock_refuses_symlinked_parent_and_leaf(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            outside = root / "outside"
            outside.mkdir()
            linked = root / "linked"
            linked.symlink_to(outside, target_is_directory=True)
            fallback = root / "fallback"
            journal = r.RecoveryJournal(linked, "r", fallback_directory=fallback)
            with journal._journal_write_lock():
                self.assertEqual(list(outside.iterdir()), [])
                self.assertTrue((fallback / "run.json.lock").is_file())

            primary = root / "primary"
            primary.mkdir()
            victim = outside / "victim"
            (primary / "run.json.lock").symlink_to(victim)
            journal = r.RecoveryJournal(primary, "r", fallback_directory=fallback)
            with journal._journal_write_lock():
                self.assertFalse(victim.exists())

    def test_reserved_manifest_and_lock_names_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            for filename in ("run.json", "run.superseded.json",
                             "run.superseded-2.json", "recovery.jsonl.lock"):
                with self.subTest(filename=filename):
                    with self.assertRaises(r.RecoveryPolicyError):
                        r.RecoveryJournal(directory, "r", filename=filename)


class FallbackReportHistoryTests(unittest.TestCase):
    def test_aliased_report_paths_lock_once(self):
        import contextlib
        import os
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as directory:
            primary = Path(directory) / "RECOVERY.md"
            report = r.MarkdownReport(primary, fallback_path=os.path.relpath(primary))
            locks = []

            @contextlib.contextmanager
            def record_lock(path):
                locks.append(Path(path).resolve())
                yield

            with patch.object(r, "_report_write_lock", side_effect=record_lock):
                report.upsert_section("first", "body")
            self.assertEqual(locks, [primary.resolve()])

    def test_fallback_updates_survive_stale_primary(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as directory:
            primary = Path(directory) / "RECOVERY.md"
            fallback = Path(directory) / "fallback.md"
            report = r.MarkdownReport(primary, fallback_path=fallback)
            report.upsert_section("first", "first body")
            original = r._atomic_write_text

            def fail_primary(path, text):
                if path == primary:
                    raise OSError("primary is read-only")
                return original(path, text)

            with patch.object(r, "_atomic_write_text", side_effect=fail_primary):
                report.upsert_section("second", "second body")
                report.upsert_section("third", "third body")
            for body in ("first body", "second body", "third body"):
                self.assertIn(body, fallback.read_text())
            report.upsert_section("fourth", "fourth body")
            for body in ("first body", "second body", "third body", "fourth body"):
                self.assertIn(body, primary.read_text())


class RecoveredOmissionTests(unittest.TestCase):
    def test_recovered_with_omission_is_degraded_and_reviewable(self):
        from types import SimpleNamespace

        record = degraded(outcome="recovered", human_review=False)
        self.assertTrue(record.needs_review)
        self.assertEqual(record.outcome, "degraded")
        self.assertTrue(record.human_review)
        legacy = SimpleNamespace(outcome="recovered", omissions=["missing"],
                                 recovery_action="continue", human_review=False)
        self.assertIn("recovered result with omissions", r.audit_gaps(legacy))
        with tempfile.TemporaryDirectory() as directory:
            journal = r.RecoveryJournal(directory, "run")
            journal.start()
            journal.append({"outcome": "recovered", "omissions": ["missing"]})
            self.assertEqual(journal.finalize("completed")["status"], "partial")


class ControllerSequenceTextTests(unittest.TestCase):
    def test_single_string_fields_are_single_entries(self):
        controller = r.RecoveryController(run_id="r", logger=lambda line: None)
        record = controller.emit(r.Diagnostic(2, "BAD", "op", "failure"),
                                 recovery_action="continue", omissions="missing",
                                 substitutions="alternate", affected_outputs="file")
        self.assertEqual(record.omissions, ["missing"])
        self.assertEqual(record.substitutions, ["alternate"])
        self.assertEqual(record.affected_outputs, ["file"])


class JournalTailTests(unittest.TestCase):
    def test_append_after_partial_or_complete_tail(self):
        for tail, valid in ((b'{"outcome":"degraded"', False),
                            (b'{"event_id":"old","outcome":"recorded"}', True)):
            with self.subTest(tail=tail), tempfile.TemporaryDirectory() as directory:
                journal = r.RecoveryJournal(directory, "r")
                journal.start()
                journal.events_path.write_bytes(tail)
                self.assertTrue(journal.append({"outcome": "degraded"}))
                self.assertEqual(len(journal.records()), 2 if valid else 1)
                self.assertEqual(journal.finalize("completed")["status"], "partial")
                codes = [alert["code"] for alert in journal.audit_errors]
                self.assertEqual("JOURNAL_TRUNCATED_TAIL" in codes, not valid)


class JournalReopenTests(unittest.TestCase):
    def test_legacy_seed_override_refreshes_before_allocating(self):
        class LegacyJournal(r.RecoveryJournal):
            def _seed_sequence(self):
                super()._seed_sequence()

        with tempfile.TemporaryDirectory() as directory:
            journal = LegacyJournal(directory, "r")
            self.assertTrue(journal.start())
            controller = r.RecoveryController(
                run_id="r", journal=journal, logger=lambda line: None
            )
            first = controller.emit(
                r.Diagnostic(2, "BAD", "op", "first"), recovery_action="continue"
            )
            other = r.RecoveryJournal(directory, "r")
            self.assertTrue(other.append({"outcome": "recorded"}))
            last = controller.emit(
                r.Diagnostic(2, "BAD", "op", "last"), recovery_action="continue"
            )
            self.assertEqual((first.sequence, last.sequence), (1, 3))
            self.assertEqual([item["sequence"] for item in journal.records()], [1, 2, 3])

    def test_finalize_restores_start_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            first = r.RecoveryJournal(directory, "r")
            first.start({"command": "first", "extra": "original"})
            reopened = r.RecoveryJournal(directory, "r")
            reopened.metadata = {"extra": "updated"}
            manifest = reopened.finalize("completed")
            self.assertEqual(manifest["metadata"], {"command": "first", "extra": "updated"})
            self.assertEqual(manifest["started_at"], first._started_at)


class JournalManifestOwnershipTests(unittest.TestCase):
    def test_stale_finalize_does_not_overwrite_active_run(self):
        with tempfile.TemporaryDirectory() as directory:
            first = r.RecoveryJournal(directory, "first")
            first.start()
            second = r.RecoveryJournal(directory, "second")
            second.start()
            first.finalize("completed")
            current = json.loads(second.run_path.read_text())
            self.assertEqual(current["run_id"], "second")
            self.assertEqual(current["status"], "in_progress")
            self.assertIn("JOURNAL_STALE_FINALIZE", [x["code"] for x in first.audit_errors])


class DiagnosticCodeNewlineTests(unittest.TestCase):
    def test_trailing_newline_is_not_a_diagnostic_code(self):
        with self.assertRaises(r.RecoveryPolicyError):
            r.diagnostic_code("ABC\n")
        self.assertEqual(r.diagnostic_code("ABC_123"), "ABC_123")


class OversizedTierTests(unittest.TestCase):
    def test_oversized_decimal_is_a_fail_tier_error(self):
        with self.assertRaises(r.FailTierError):
            r.parse_fail_tier("9" * 5000)


class FailTierRedactionTests(unittest.TestCase):
    def test_invalid_tier_does_not_expose_credentials(self):
        with self.assertRaises(r.FailTierError) as error:
            r.parse_fail_tier("api_key=FAKE_SECRET")
        self.assertNotIn("FAKE_SECRET", str(error.exception))
        self.assertIn("unknown severity tier", str(error.exception))


class MalformedRecordReportTests(unittest.TestCase):
    def test_raw_review_requiring_record_cannot_become_clean_report(self):
        for raw in ({"outcome": "degraded"}, {"outcome": "recorded", "human_review": True}):
            with self.subTest(raw=raw):
                report = r.render_run_markdown("run", status="completed", records=[raw])
                self.assertIn("Status: **partial**", report)
                self.assertIn("1 malformed recovery event", report)
                self.assertIn("human review", report)
                self.assertNotIn("No recovery events were recorded", report)
        report = r.render_run_markdown("run", status="completed", records=[{"outcome": "unknown"}, degraded()])
        self.assertIn("1 malformed recovery event", report)
        self.assertIn("PARTIAL_RESULT", report)


if __name__ == "__main__":
    unittest.main()
