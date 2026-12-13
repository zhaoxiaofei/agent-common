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


if __name__ == "__main__":
    unittest.main()
