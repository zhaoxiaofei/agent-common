"""The credential vocabulary is one file, one predicate, one answer.

Before :mod:`agent_common.redaction` existed each of ``model_runtime``,
``recovery`` and ``llm_retry`` carried its own frozenset and its own predicate.
They drifted: ``tokens`` was a credential in two of the three, and the retry
proxy did not split a dotted ``db.password`` key, so the same secret could be
masked in a journal and forwarded by the proxy.  These tests fail if the
vocabulary is forked again.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agent_common import endpoint, llm_retry, model_runtime, recovery, redaction

HERE = Path(__file__).resolve().parents[1]
PACKAGE = HERE / "agent_common"


class OneVocabularyTests(unittest.TestCase):
    def test_the_json_file_loads_without_a_problem(self):
        names, suffixes, problem = redaction.load_vocabulary()
        self.assertEqual(problem, "")
        self.assertIn("password", names)
        self.assertIn("_token", suffixes)

    def test_the_file_is_the_loaded_vocabulary(self):
        document = json.loads(
            (PACKAGE / "credential_names.json").read_text(encoding="utf-8")
        )
        self.assertEqual(
            sorted(document["names"]), sorted(redaction.CREDENTIAL_KEY_NAMES)
        )
        self.assertEqual(
            list(document["suffixes"]), list(redaction.CREDENTIAL_KEY_SUFFIXES)
        )

    def test_all_three_modules_share_the_vocabulary(self):
        """URL paths take the whole vocabulary; records exclude one counter.

        `tokens` is a credential name in a URL (`?tokens=SECRET`) and a usage
        counter in a record (`{"tokens": 5}`).  The difference is explicit here
        so a future "sync the sets" change cannot silently re-open either side.
        """
        shared = frozenset(redaction.CREDENTIAL_KEY_NAMES)
        self.assertEqual(set(model_runtime._CREDENTIAL_KEY_NAMES), set(shared))
        self.assertEqual(set(llm_retry._CREDENTIAL_QUERY_NAMES), set(shared))
        # Recovery keeps two derived sets: the URL/free-text predicate uses the whole
        # vocabulary (``?tokens=SECRET`` is a URL credential), and only the record-mapping
        # predicate drops the counter.
        self.assertEqual(set(recovery._CREDENTIAL_KEY_NAMES), set(shared))
        self.assertEqual(
            set(recovery._RECORD_CREDENTIAL_KEY_NAMES), set(shared) - {"tokens"}
        )

    def test_no_module_carries_its_own_frozenset(self):
        """A literal ``= frozenset({...})`` beside credential names is a fork.

        A *derived* frozenset is legitimate: recovery subtracts its documented
        record-counter exception from the shared vocabulary, and the assertion
        must not confuse that with a hand-copied list.
        """
        for name in ("model_runtime.py", "recovery.py", "llm_retry.py"):
            text = (PACKAGE / name).read_text(encoding="utf-8")
            self.assertNotIn(
                "_CREDENTIAL_KEY_NAMES = frozenset({",
                text,
                "%s re-defines the credential vocabulary" % name,
            )
            self.assertNotIn(
                "_CREDENTIAL_QUERY_NAMES = frozenset({",
                text,
                "%s re-defines the credential vocabulary" % name,
            )


class SharedPredicateTests(unittest.TestCase):
    def test_a_dotted_credential_key_is_a_credential_on_every_path(self):
        for name in ("db.password", "db/password", "db-password", "db password"):
            self.assertTrue(model_runtime._credential_key(name), name)
            self.assertTrue(recovery._credential_key(name), name)
            self.assertTrue(llm_retry._credential_query_key(name), name)

    def test_signed_url_spellings_are_credentials(self):
        for name in (
            "X-Amz-Signature",
            "X-Amz-Credential",
            "X-Amz-Security-Token",
            "X-Goog-Signature",
            "X-Goog-Credential",
        ):
            self.assertTrue(model_runtime._credential_key(name), name)
            self.assertTrue(recovery._credential_key(name), name)
            self.assertTrue(llm_retry._credential_query_key(name), name)

    def test_generation_counters_are_not_credentials(self):
        """``max_tokens``/``prompt_tokens``/``completion_tokens`` are counters."""
        for name in ("max_tokens", "prompt_tokens", "completion_tokens"):
            self.assertFalse(model_runtime._credential_key(name), name)
            self.assertFalse(recovery._credential_key(name), name)
            self.assertFalse(llm_retry._credential_query_key(name), name)

    def test_tokens_is_a_url_credential_and_a_record_counter(self):
        # The URL paths must split it out (0.9.0-0.9.6 dropped it everywhere);
        # the record path must keep `{"tokens": 5}` readable.
        self.assertTrue(model_runtime._credential_key("tokens"))
        self.assertTrue(llm_retry._credential_query_key("tokens"))
        self.assertTrue(recovery._credential_key("tokens"))
        self.assertFalse(recovery._record_credential_key("tokens"))
        # The URL path in recovery must actually redact it, not only classify it.
        self.assertEqual(
            recovery.redact_text("https://h/v1?tokens=SECRET"),
            "https://h/v1?tokens=<redacted>",
        )
        self.assertEqual(recovery.redact_value({"tokens": 5}), {"tokens": 5})

    def test_a_tokens_query_credential_is_split_out_of_the_url(self):
        safe, secret = model_runtime.split_endpoint_credentials(
            "https://h/v1?tokens=SECRET"
        )
        self.assertEqual(safe, "https://h/v1")
        self.assertEqual(secret, "SECRET")
        self.assertEqual(
            model_runtime.endpoint_credentials("https://h/v1?tokens=SECRET"),
            "query parameter 'tokens'",
        )


class ExtensionPointTests(unittest.TestCase):
    def test_an_extended_vocabulary_reaches_the_predicate(self):
        """The module global stays assignable, so a live extension still works."""
        original = model_runtime._CREDENTIAL_KEY_NAMES
        try:
            # A plain list of ordinary spellings: the predicate compacts it,
            # so a hyphenated addition still matches the compacted input.
            model_runtime._CREDENTIAL_KEY_NAMES = list(original) + ["x-custom-ticket"]
            self.assertTrue(model_runtime._credential_key("x-custom-ticket"))
        finally:
            model_runtime._CREDENTIAL_KEY_NAMES = original
        self.assertFalse(model_runtime._credential_key("x-custom-ticket"))


class FailClosedTests(unittest.TestCase):
    def test_a_missing_vocabulary_reports_a_problem_and_still_masks(self):
        with tempfile.TemporaryDirectory() as directory:
            names, suffixes, problem = redaction.load_vocabulary(
                Path(directory) / "absent.json"
            )
        self.assertTrue(problem)
        self.assertIn("password", names)
        self.assertIn("_token", suffixes)

    def test_a_malformed_vocabulary_does_not_raise(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "credential_names.json"
            path.write_text("{not json", encoding="utf-8")
            names, _suffixes, problem = redaction.load_vocabulary(path)
        self.assertTrue(problem)
        self.assertIn("token", names)


class VocabularySpellingTests(unittest.TestCase):
    def test_a_hyphenated_name_in_the_file_still_matches(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "credential_names.json"
            path.write_text(
                json.dumps({"names": ["X-Amz-Signature"], "suffixes": ["_token"]}),
                encoding="utf-8",
            )
            names, suffixes, problem = redaction.load_vocabulary(path)
        self.assertEqual(problem, "")
        self.assertEqual(names, ("xamzsignature",))
        self.assertTrue(
            redaction.credential_key(
                "X-Amz-Signature", names=names, suffixes=suffixes
            )
        )



class AuthorizationSchemeTests(unittest.TestCase):
    """Every Authorization scheme is masked, not only Bearer/Basic (F19)."""

    def test_non_bearer_schemes_do_not_leave_the_token(self):
        cases = (
            ("authorization: Digest abc123", "abc123"),
            ("Authorization: Negotiate YIIabc", "YIIabc"),
            (
                "authorization: AWS4-HMAC-SHA256 Credential=AK/2024, Signature=SECRET",
                "SECRET",
            ),
        )
        for text, secret in cases:
            with self.subTest(text=text):
                redacted = recovery.redact_text(text)
                self.assertNotIn(secret, redacted)
                self.assertIn("<redacted>", redacted)
                endpoint_redacted = endpoint._redact_free_text_credentials(text)
                self.assertNotIn(secret, endpoint_redacted)
                self.assertIn("<redacted>", endpoint_redacted)

    def test_bearer_and_ordinary_prose_are_not_regressed(self):
        self.assertNotIn("SECRET123", recovery.redact_text("Authorization: Bearer SECRET123"))
        for text in ("the token expired", "max_tokens=512", "basic validation passed"):
            with self.subTest(text=text):
                self.assertEqual(recovery.redact_text(text), text)

    def test_the_compact_proxy_authorization_spelling_is_masked(self):
        for key in ("proxyAuthorization", "ProxyAuthorization", "proxyauthorization"):
            text = "%s: Digest SECRET" % key
            with self.subTest(key=key):
                redacted = recovery.redact_text(text)
                self.assertNotIn("SECRET", redacted)
                self.assertIn("<redacted>", redacted)
                endpoint_redacted = endpoint._redact_free_text_credentials(text)
                self.assertNotIn("SECRET", endpoint_redacted)
                self.assertIn("<redacted>", endpoint_redacted)
                self.assertEqual(
                    recovery.redact_value({key: "Digest SECRET"}),
                    {key: "<redacted>"},
                )


class NonStringCredentialTests(unittest.TestCase):
    """Bytes keys and values are scanned, not passed through (F20)."""

    def test_a_bytes_key_is_still_a_credential(self):
        self.assertEqual(
            recovery.redact_value({b"api_key": "sk-live"}),
            {b"api_key": "<redacted>"},
        )

    def test_a_bytes_value_is_scanned(self):
        redacted = recovery.redact_value({"k": b"api_key=SECRET"})
        self.assertNotIn(b"SECRET", redacted["k"])
        self.assertIn(b"<redacted>", redacted["k"])

    def test_the_journal_safe_form_has_no_secret(self):
        result = recovery._json_safe(
            recovery.redact_value({b"api_key": b"api_key=SECRET"})
        )
        self.assertNotIn("SECRET", json.dumps(result))


class TokensCounterExceptionTests(unittest.TestCase):
    """The ``tokens`` record exception is by value, not by name only (F21)."""

    def test_numeric_tokens_are_still_counters(self):
        self.assertEqual(recovery.redact_value({"tokens": 5}), {"tokens": 5})
        self.assertEqual(
            recovery.redact_value({"tokens": [1, 2]}), {"tokens": [1, 2]}
        )

    def test_a_real_token_under_tokens_is_masked(self):
        for value in ("sk-live", ["sk-live"], {"nested": "sk-live"}):
            with self.subTest(value=value):
                self.assertEqual(
                    recovery.redact_value({"tokens": value}),
                    {"tokens": "<redacted>"},
                )


class FrozensetExtensionTests(unittest.TestCase):
    def test_a_frozenset_extension_is_compacted_like_a_list(self):
        self.assertTrue(
            redaction.credential_key(
                "x-custom-ticket", names=frozenset({"x-custom-ticket"})
            )
        )
        self.assertTrue(
            redaction.credential_key(
                "x-custom-ticket", names=["x-custom-ticket"]
            )
        )


if __name__ == "__main__":
    unittest.main()
