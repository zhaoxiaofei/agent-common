"""Tests for the shared chat budgeting/response helpers."""

from __future__ import annotations

import unittest

from agent_common.chat import (
    ANSWER_EMPTY,
    ANSWER_OK,
    ANSWER_REASONING_STARVED,
    ANSWER_TRUNCATED,
    ANSWER_UNFINISHED,
    CONTEXT_RESERVE_TOKENS,
    classify_answer,
    completion_budget,
    effort_ladder,
    estimated_prompt_tokens,
    finish_reason_error,
    message_text,
    next_lower_effort,
    reasoning_text,
)


class BudgetTests(unittest.TestCase):
    def test_prompt_estimate_uses_the_conservative_ratio(self):
        self.assertEqual(estimated_prompt_tokens(340), 100)
        self.assertEqual(estimated_prompt_tokens(341), 101)
        self.assertEqual(estimated_prompt_tokens(-5), 0)

    def test_no_declared_window_leaves_the_output_cap(self):
        self.assertEqual(completion_budget(0, 4096, 10_000), 4096)

    def test_the_answer_is_capped_by_the_remaining_room(self):
        # 1000 chars -> 295 prompt tokens; 10000 - 295 - 2048 = 7657 room.
        self.assertEqual(completion_budget(10_000, 16_000, 1_000), 7_657)
        self.assertEqual(
            completion_budget(10_000, 16_000, 1_000, reserve_tokens=0),
            10_000 - estimated_prompt_tokens(1_000),
        )

    def test_a_prompt_that_cannot_fit_has_no_budget(self):
        self.assertEqual(completion_budget(1_000, 4_096, 10_000), 0)

    def test_an_unreachable_minimum_does_not_overflow_room_or_cap(self):
        # 3000-window, 100-char prompt -> 922 tokens of room; the 1000 cap is
        # the smaller limit.  A 5000 minimum cannot override either.
        self.assertEqual(completion_budget(3_000, 1_000, 100, minimum=5_000), 922)
        self.assertEqual(completion_budget(0, 100, 10, minimum=200), 100)
        self.assertEqual(
            completion_budget(3_000, 1_000, 100, minimum=500), 922
        )

    def test_the_reserve_default_is_exposed(self):
        self.assertEqual(CONTEXT_RESERVE_TOKENS, 2048)


class ResponseTests(unittest.TestCase):
    def test_message_text_accepts_a_string_or_typed_parts(self):
        self.assertEqual(message_text("hello"), "hello")
        self.assertEqual(
            message_text(
                [
                    {"type": "text", "text": "a"},
                    {"type": "image", "text": "ignored"},
                    {"type": "text", "text": "b"},
                ]
            ),
            "ab",
        )
        self.assertEqual(message_text(None), "")
        self.assertEqual(message_text({"type": "text"}), "")

    def test_length_and_unknown_finish_reasons_are_errors(self):
        self.assertIn("truncated", finish_reason_error("length", 99))
        self.assertIn("did not finish normally", finish_reason_error("content_filter", 99))

    def test_normal_finish_reasons_are_accepted(self):
        for reason in (None, "stop", "end_turn", "stop_sequence", "tool_calls"):
            self.assertEqual(finish_reason_error(reason, 99), "")

    def test_a_non_string_finish_reason_is_a_controlled_error(self):
        self.assertIn(
            "did not finish normally", finish_reason_error(["length"], 99)
        )


class EffortLadderTests(unittest.TestCase):
    def test_the_ladder_starts_at_the_level_that_failed(self):
        self.assertEqual(
            effort_ladder("medium"), ("medium", "low", "minimal", "none")
        )
        self.assertEqual(effort_ladder("none"), ("none",))
        self.assertEqual(effort_ladder("off"), ("none",))

    def test_an_unknown_level_tries_the_whole_ladder(self):
        self.assertEqual(effort_ladder("turbo"), effort_ladder("max"))
        self.assertEqual(effort_ladder(None)[-1], "none")

    def test_the_ladder_never_steps_up(self):
        self.assertEqual(next_lower_effort("medium"), "low")
        self.assertEqual(next_lower_effort("minimal"), "none")
        self.assertIsNone(next_lower_effort("none"))


class ReasoningTextTests(unittest.TestCase):
    def test_both_reasoning_spellings_are_read(self):
        self.assertEqual(
            reasoning_text({"reasoning_content": "a", "reasoning": "b"}), "ab"
        )

    def test_a_reasoning_content_part_is_read(self):
        self.assertEqual(
            reasoning_text(
                {"content": [{"type": "reasoning", "text": "r"}, {"type": "text", "text": "a"}]}
            ),
            "r",
        )

    def test_the_answer_channel_is_not_the_reasoning_channel(self):
        message = {"content": "answer", "reasoning_content": "trace"}
        self.assertEqual(message_text(message["content"]), "answer")
        self.assertEqual(reasoning_text(message), "trace")


class ClassifyAnswerTests(unittest.TestCase):
    def test_a_normal_answer_is_ok(self):
        problem = classify_answer(
            {"finish_reason": "stop", "message": {"content": "done"}}, 1024
        )
        self.assertEqual(problem.kind, ANSWER_OK)
        self.assertTrue(problem.ok)
        self.assertEqual(problem.message, "")

    def test_reasoning_starvation_is_its_own_kind(self):
        problem = classify_answer(
            {
                "finish_reason": "length",
                "message": {"content": "", "reasoning_content": "x" * 4000},
            },
            80_000,
            effort="medium",
        )
        self.assertEqual(problem.kind, ANSWER_REASONING_STARVED)
        self.assertFalse(problem.ok)
        self.assertEqual(problem.retry_effort, "low")
        # The message is self-contained: budget, reasoning size, advice.
        self.assertIn("80000", problem.message)
        self.assertIn("4000", problem.message)
        self.assertIn("lower the reasoning effort", problem.message)

    def test_starvation_at_the_bottom_of_the_ladder_has_no_retry(self):
        problem = classify_answer(
            {
                "finish_reason": "length",
                "message": {"content": "", "reasoning_content": "x"},
            },
            100,
            effort="none",
        )
        self.assertEqual(problem.kind, ANSWER_REASONING_STARVED)
        self.assertIsNone(problem.retry_effort)

    def test_a_truncated_answer_is_not_starvation(self):
        problem = classify_answer(
            {"finish_reason": "length", "message": {"content": "half a sen"}},
            512,
            effort="high",
        )
        self.assertEqual(problem.kind, ANSWER_TRUNCATED)
        self.assertIn("truncated", problem.message)

    def test_a_truncation_without_reasoning_is_not_starvation(self):
        problem = classify_answer(
            {"finish_reason": "length", "message": {"content": ""}}, 512
        )
        self.assertEqual(problem.kind, ANSWER_TRUNCATED)

    def test_an_empty_answer_is_reported_as_empty(self):
        problem = classify_answer(
            {"finish_reason": "stop", "message": {"content": "", "reasoning_content": "r"}},
            512,
            effort="high",
        )
        self.assertEqual(problem.kind, ANSWER_EMPTY)
        self.assertEqual(problem.retry_effort, "medium")

    def test_an_unknown_reason_is_unfinished(self):
        problem = classify_answer(
            {"finish_reason": "content_filter", "message": {"content": ""}}, 10
        )
        self.assertEqual(problem.kind, ANSWER_UNFINISHED)

    def test_a_non_object_choice_is_a_controlled_failure(self):
        self.assertEqual(classify_answer(None, 10).kind, ANSWER_UNFINISHED)


class MalformedChoiceTests(unittest.TestCase):
    """Remote input must produce a verdict, never an AttributeError."""

    def test_a_non_object_message_is_not_a_crash(self):
        for message in ("oops", ["x"], None, 7):
            problem = classify_answer(
                {"finish_reason": "stop", "message": message}, 100
            )
            self.assertEqual(problem.kind, ANSWER_EMPTY, message)

    def test_a_non_object_choice_is_unfinished(self):
        self.assertEqual(classify_answer("nonsense", 10).kind, ANSWER_UNFINISHED)


class HostileFinishReasonTests(unittest.TestCase):
    """A provider's terminal state is remote data, never a hashable guarantee.

    An unhashable ``finish_reason`` (a list or a dict) raised TypeError from the
    allowlist membership test -- the same class as the ``message`` crash, in the
    sibling field.  Anything that is not None or a string is "did not finish
    normally": the shared ``finish_reason_error`` wording, classified as
    unfinished.
    """

    def test_an_unhashable_finish_reason_is_unfinished(self):
        for reason in ([], {}, ["length"], {"kind": "error"}):
            problem = classify_answer(
                {"finish_reason": reason, "message": {"content": "x"}}, 100
            )
            self.assertEqual(problem.kind, ANSWER_UNFINISHED, reason)
            self.assertIn("did not finish normally", problem.message)

    def test_a_non_string_finish_reason_is_unfinished(self):
        for reason in (1, True, 3.5):
            self.assertEqual(
                classify_answer(
                    {"finish_reason": reason, "message": {"content": "x"}}, 100
                ).kind,
                ANSWER_UNFINISHED,
                reason,
            )

    def test_the_documented_reasons_still_classify(self):
        self.assertEqual(
            classify_answer(
                {"finish_reason": "stop", "message": {"content": "x"}}, 100
            ).kind,
            ANSWER_OK,
        )
        self.assertEqual(
            classify_answer(
                {"finish_reason": "length", "message": {"content": "x"}}, 100
            ).kind,
            ANSWER_TRUNCATED,
        )



class UnknownEffortTests(unittest.TestCase):
    def test_an_unknown_or_absent_level_has_no_lower_step(self):
        # The full ladder starts at ``max``: recommending ``xhigh`` for an unknown level
        # retried *above* whatever the caller asked for.
        self.assertIsNone(next_lower_effort("turbo"))
        self.assertIsNone(next_lower_effort(None))
        self.assertIsNone(next_lower_effort(""))

class ProviderErrorPayloadTests(unittest.TestCase):
    def test_blank_message_cannot_mask_nonempty_error(self):
        for payload in ({"message": "  ", "code": "BAD"}, {"message": "  "}):
            with self.subTest(payload=payload):
                choice = {"finish_reason": "stop", "message": {"content": "answer"},
                          "error": payload}
                problem = classify_answer(choice, 100)
                self.assertEqual(problem.kind, ANSWER_UNFINISHED)
                self.assertIn("BAD" if "code" in payload else "error payload", problem.message)


if __name__ == "__main__":
    unittest.main()
