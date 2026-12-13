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

    def test_an_unknown_status_is_not_a_success(self):
        status, detail = r.normalize_status("mystery")
        self.assertEqual(status, "failed")
        self.assertEqual(detail, "mystery")

    def test_an_empty_status_is_not_a_success(self):
        self.assertEqual(r.normalize_status(""), ("failed", "no status was recorded"))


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


if __name__ == "__main__":
    unittest.main()
