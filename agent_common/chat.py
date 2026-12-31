"""Provider-neutral chat-completion budgeting and response parsing.

paper-refine's direct adapters and paper-refine-eval's ``pr_eval.llm`` both
estimate prompt tokens, reserve room for the answer, and validate the
provider's terminal state.  Keeping the arithmetic and the allowlist here
prevents the two checkouts from drifting on a context-window edge case.
"""

from __future__ import annotations

import math
from typing import Optional

#: Code, JSON and tool output run closer to 3.4 characters per token than to
#: four; dividing by four underestimates a long agent prompt.
CHARS_PER_TOKEN = 3.4

#: Room reserved for protocol overhead and the provider's own formatting.
CONTEXT_RESERVE_TOKENS = 2048

#: finish_reason values that mean the answer is complete.
ACCEPTED_FINISH_REASONS = frozenset(
    {None, "stop", "end_turn", "stop_sequence", "tool_calls", "function_call"}
)


def estimated_prompt_tokens(chars: int) -> int:
    """A conservative input-token estimate from a character count.

    Example:
        ``estimated_prompt_tokens(340) == 100``.

    Counterexample:
        Dividing code/tool prompts by four underestimates them; this helper uses
        3.4 characters per token on purpose.  Negative counts return 0 instead of
        raising.
    """
    return int(math.ceil(max(0, chars) / CHARS_PER_TOKEN))


def completion_budget(
    context_window: int,
    output_cap: int,
    prompt_chars: int,
    *,
    reserve_tokens: int = CONTEXT_RESERVE_TOKENS,
    minimum: int = 1,
) -> int:
    """The usable output budget, or ``0`` when the prompt cannot fit.

    ``context_window == 0`` means the caller supplied no window (older
    regression fixtures do); in that case the output cap is the only limit.
    ``minimum`` is kept for callers that ask for a floor, but a floor larger
    than the usable limit cannot be met: the result is always capped at
    ``min(output_cap, room)`` so it never overflows the context or the cap.  A
    negative ``reserve_tokens`` is treated as zero rather than adding room
    beyond the declared context window.

    Example:
        With a 10,000-token window, a 16,000-token cap and a 1,000-character
        prompt, ``completion_budget(...)`` returns 7,657.

    Counterexample:
        ``context_window=0`` does not mean "no room"; it means the caller supplied
        no window, so the output cap is returned unchanged.
    """
    context = int(context_window or 0)
    cap = int(output_cap or 0)
    if not context:
        limit = cap
    else:
        # A negative reserve would add room beyond the declared context and
        # break the "never overflows the window" promise; a bad configuration
        # must not silently enlarge the answer budget.
        reserve = max(0, int(reserve_tokens))
        room = context - estimated_prompt_tokens(prompt_chars) - reserve
        if room <= 0:
            return 0
        limit = min(cap, room)
    if limit <= 0:
        return 0
    return limit


def message_text(content: object) -> str:
    """The text of an OpenAI-style message ``content`` value.

    Providers may return a string or a list of typed content parts.  A
    non-text part (an image, a tool object) is not an answer and is ignored.

    Example:
        ``message_text([{"type":"text","text":"a"}, {"type":"text","text":"b"}])``
        returns ``"ab"``.

    Counterexample:
        A dict, ``None`` or an image-only part returns ``""``; those values are not
        answers and must not be ``str()``-ified into one.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        return "".join(
            part["text"]
            for part in content
            if isinstance(part, dict)
            and part.get("type") == "text"
            and isinstance(part.get("text"), str)
        )
    return ""


def finish_reason_error(finish_reason: object, max_tokens: int) -> str:
    """Why ``finish_reason`` is not a deliverable answer, or ``""`` when it is.

    ``length`` is a max_tokens prefix and every unknown reason is a partial
    answer the provider refused to finish; neither may be returned as success.

    Example:
        ``finish_reason_error("stop", 4096) == ""``.

    Counterexample:
        ``"length"`` means the answer is a truncated prefix, and an unknown or
        non-string reason is also an error; neither may be returned as success.
    """
    if finish_reason is not None and not isinstance(finish_reason, str):
        return (
            "the chat completion did not finish normally "
            "(finish_reason=%r): the answer is incomplete" % (finish_reason,)
        )
    if finish_reason == "length":
        return (
            "the chat completion was truncated (finish_reason='length', "
            "max_tokens=%d): the answer is incomplete" % max_tokens
        )
    if finish_reason not in ACCEPTED_FINISH_REASONS:
        return (
            "the chat completion did not finish normally "
            "(finish_reason=%r): the answer is incomplete" % (finish_reason,)
        )
    return ""


#: The reasoning-effort vocabulary, highest first.  ``none`` means the provider
#: reasons not at all; ``off`` is the operator's spelling of it.
EFFORT_LADDER = ("max", "xhigh", "high", "medium", "low", "minimal", "none")

#: ``classify_answer`` outcomes.  ``ok`` is the only deliverable one.
ANSWER_OK = "ok"
#: The provider returned ``finish_reason='length'`` with no visible answer while
#: its reasoning channel was non-empty: the reasoning trace consumed the budget.
ANSWER_REASONING_STARVED = "reasoning_starved"
#: The provider truncated a real answer at the completion budget.
ANSWER_TRUNCATED = "truncated"
#: A normally finished completion with no visible answer text.
ANSWER_EMPTY = "empty"
#: Any other terminal state (unknown reason, error channel, refusal).
ANSWER_UNFINISHED = "unfinished"


def reasoning_text(message: object) -> str:
    """The reasoning channel of an OpenAI-style message, as text.

    Providers expose the trace inconsistently: DeepSeek puts a string in
    ``reasoning_content``, some gateways use ``reasoning``, and a content-part
    list may carry ``{"type": "reasoning"}`` parts.  All three shapes are read
    here so the caller does not have to guess which one the route uses.

    Example:
        ``reasoning_text({"reasoning_content": "step 1"})`` returns ``"step 1"``.

    Counterexample:
        This is not the answer.  ``message_text`` returns the visible content only;
        a non-empty reasoning channel must never be returned to a caller as the
        requested text.
    """
    if not isinstance(message, dict):
        return ""
    parts = []
    for key in ("reasoning_content", "reasoning"):
        value = message.get(key)
        if isinstance(value, str) and value:
            parts.append(value)
    content = message.get("content")
    if isinstance(content, (list, tuple)):
        parts.extend(
            part["text"]
            for part in content
            if isinstance(part, dict)
            and part.get("type") == "reasoning"
            and isinstance(part.get("text"), str)
        )
    return "".join(parts)


def effort_ladder(level: object) -> tuple:
    """The efforts to try, from ``level`` downward, ending at ``none``.

    A route that spends the whole completion budget on reasoning usually answers
    with a lower effort, so the useful retry sequence is the ladder below the
    level that failed.  An unknown or absent level yields the full ladder: there
    is nothing to step down from.

    Example:
        ``effort_ladder("medium") == ("medium", "low", "minimal", "none")``.

    Counterexample:
        The ladder never steps *up*.  Retrying a starved answer at a higher effort
        spends even more of the budget on the trace and cannot succeed; an
        operator who wants ``xhigh`` passes it explicitly.
    """
    text = str(level or "").strip().lower()
    if text in {"off", "none"}:
        return ("none",)
    if text not in EFFORT_LADDER:
        return EFFORT_LADDER
    return EFFORT_LADDER[EFFORT_LADDER.index(text):]


def next_lower_effort(level: object) -> Optional[str]:
    """The next effort below ``level``, or ``None`` at the bottom.

    ``None`` is the caller's signal that the ladder is exhausted: there is no
    cheaper retry, and the answer must be reported as a failure rather than
    retried again.

    Example:
        ``next_lower_effort("medium") == "low"`` and
        ``next_lower_effort("minimal") == "none"``.

    Counterexample:
        ``next_lower_effort("none") is None`` is not an error; it means the
        provider was already asked to answer without reasoning.
    """
    text = str(level or "").strip().lower()
    if not text or (text not in EFFORT_LADDER and text not in {"off", "none"}):
        # An unknown/absent level gives no direction to step in: the full ladder starts at
        # ``max``, so recommending ``xhigh`` would retry *above* whatever the caller used.
        return None
    ladder = effort_ladder(level)
    return ladder[1] if len(ladder) > 1 else None


class AnswerProblem:
    """A typed verdict on one chat completion choice.

    ``kind`` is one of the ``ANSWER_*`` constants, ``message`` is a self-contained
    one-line explanation (it names the budget, the reasoning size and the retry
    advice, so a journal reader does not need the JSON stream), and
    ``retry_effort`` is the effort to retry at, or ``None`` when no effort
    level was supplied or retrying cannot help.  ``ok`` is true only for
    ``ANSWER_OK``.

    Example:
        A choice with ``finish_reason="stop"`` and ``"text"`` content classifies as
        ``AnswerProblem(kind="ok", ...)``.

    Counterexample:
        Do not treat ``retry_effort=None`` as "retry at the same level"; it means no
        lower level exists (or no effort was supplied), and the caller must
        surface the failure.
    """

    __slots__ = ("kind", "message", "retry_effort")

    def __init__(self, kind: str, message: str, retry_effort: Optional[str] = None):
        self.kind = kind
        self.message = message
        self.retry_effort = retry_effort

    @property
    def ok(self) -> bool:
        """Whether the completion is a deliverable answer (``ANSWER_OK``).

        Example: ``AnswerProblem(kind=ANSWER_OK, message="").ok`` is ``True``
        so a caller can accept the response without inspecting the kind.

        Counterexample: a retryable or refused answer (for example
        ``ANSWER_TRUNCATED``) reports ``False`` even when it carries a useful
        message; the message explains the problem, not success.
        """
        return self.kind == ANSWER_OK

    def __repr__(self) -> str:
        return "AnswerProblem(kind=%r, retry_effort=%r)" % (
            self.kind,
            self.retry_effort,
        )


def _refusal_text(value: object) -> str:
    """A non-empty refusal payload, or ``""`` when the channel is absent."""
    if value is None or value is False:
        return ""
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in ("false", "none", "null"):
            return ""
        return text
    if isinstance(value, (list, tuple, dict)) and not value:
        return ""
    if value is True:
        return "refused"
    text = str(value).strip()
    return text if text and text.lower() not in ("false", "none", "null") else ""


def _error_text(value: object) -> str:
    """A non-empty error-channel payload, or ``""`` when absent."""
    if value is None or value is False:
        return ""
    if isinstance(value, dict):
        for field in ("message", "code", "detail"):
            message = value.get(field)
            if message:
                text = str(message).strip()
                if text:
                    return text
        return "error payload" if value else ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        return "error payload" if value else ""
    text = str(value).strip()
    return text if text and text.lower() not in ("false", "none", "null") else ""


def classify_answer(
    choice: object, max_tokens: int, *, effort: Optional[str] = None
) -> AnswerProblem:
    """Classify one completion choice, naming reasoning starvation explicitly.

    ``finish_reason='length'`` with no visible content and a non-empty reasoning
    channel is the failure the eval corpus records thousands of times: the model
    reasoned until the completion budget ran out and never answered.  It is not
    the same as a truncated answer and it is not fixed by a larger prompt, so it
    gets its own kind and its own advice.

    Example:
        ``classify_answer({"finish_reason": "stop", "message": {"content": "ok"}},
        1024).ok`` is ``True``.

    Counterexample:
        ``classify_answer({"finish_reason": "length", "message": {"content": "",
        "reasoning_content": "..."}}, 80000, effort="medium").kind`` is
        ``"reasoning_starved"`` — never ``"ok"`` and never reported as a plain
        truncation.
    """
    if not isinstance(choice, dict):
        return AnswerProblem(
            ANSWER_UNFINISHED,
            "the chat completion choice is not an object: no answer is available",
        )
    message = choice.get("message")
    if not isinstance(message, dict):
        # A provider may answer with a bare string, a list or null.  Treating it
        # as a message object raised AttributeError inside the classifier, which
        # is remote input -- it must produce a verdict, not a crash.
        message = {}
    finish_reason = choice.get("finish_reason")
    # The documented unfinished channels are inspected before the accepted
    # finish-reason branch: a refusal or an error payload is not a deliverable
    # answer however the completion "finished".
    refusal = _refusal_text(message.get("refusal"))
    if not refusal:
        refusal = _refusal_text(choice.get("refusal"))
    if refusal:
        return AnswerProblem(
            ANSWER_UNFINISHED,
            "the provider refused the request: %s" % refusal,
        )
    error = _error_text(choice.get("error"))
    if not error:
        error = _error_text(message.get("error"))
    if error:
        return AnswerProblem(
            ANSWER_UNFINISHED,
            "the chat completion reported an error: %s" % error,
        )
    # A non-string reason is remote garbage; membership in the accepted
    # frozenset would raise TypeError for an unhashable one (a list or dict),
    # and `finish_reason_error` already reports it as "did not finish
    # normally".  Only None and str are safe to test against the allowlist.
    known_reason = finish_reason is None or isinstance(finish_reason, str)
    content = message_text(message.get("content"))
    reasoning = reasoning_text(message)
    has_answer = bool(content.strip())
    if known_reason and finish_reason in ACCEPTED_FINISH_REASONS:
        if has_answer:
            return AnswerProblem(ANSWER_OK, "")
        return AnswerProblem(
            ANSWER_EMPTY,
            "the chat completion finished with no answer characters "
            "(%d reasoning character(s)); a reasoning channel is not the answer"
            % (len(reasoning),),
            next_lower_effort(effort) if effort else None,
        )
    if finish_reason == "length" and not has_answer and reasoning.strip():
        return AnswerProblem(
            ANSWER_REASONING_STARVED,
            "the completion budget (%d tokens) was consumed by reasoning: "
            "%d reasoning character(s) and 0 answer characters; lower the "
            "reasoning effort or raise the answer budget"
            % (max_tokens, len(reasoning)),
            next_lower_effort(effort) if effort else None,
        )
    return AnswerProblem(
        ANSWER_TRUNCATED if finish_reason == "length" else ANSWER_UNFINISHED,
        finish_reason_error(finish_reason, max_tokens),
        next_lower_effort(effort) if effort else None,
    )
