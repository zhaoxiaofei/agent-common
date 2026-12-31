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
from unittest import mock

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



class _Fixes20261215RedactionTests(unittest.TestCase):
    """Regression tests for the 2026-12-15 verified redaction findings."""

    def test_quoted_assignments_are_escape_aware(self):
        payload = r'{"api_key": "abc\"def"}'
        for name, redactor in (
            ("recovery", recovery.redact_text),
            ("endpoint", endpoint._redact_free_text_credentials),
            ("model_runtime", model_runtime._redacted_endpoint_text),
        ):
            with self.subTest(redactor=name):
                redacted = redactor(payload)
                self.assertNotIn("def", redacted)
                self.assertEqual(json.loads(redacted), {"api_key": "<redacted>"})

    def test_bare_userinfo_forms_are_redacted_consistently(self):
        import check_cross_repo_consistency
        from agent_common import dsh_events

        for value in ("user:p:w@host/v1", "user:pw@[bad/v1", "TOKEN@host/v1"):
            with self.subTest(value=value):
                redacted = recovery.redact_text("connect %s failed" % value)
                self.assertNotIn(value, redacted)
                self.assertNotIn("p:w", redacted)
                self.assertNotIn("TOKEN", redacted)
        self.assertEqual(endpoint.endpoint_credentials("TOKEN@host/v1"), "userinfo")
        self.assertEqual(
            endpoint.split_endpoint_credentials("TOKEN@host/v1"),
            ("host/v1", "TOKEN"),
        )
        # Plain @-containing model ids and addresses stay readable.
        for value in ("user@host/model", "meta-llama@3-8b", "contact user@example.com"):
            with self.subTest(value=value):
                self.assertEqual(recovery.redact_text(value), value)
        self.assertNotIn(
            "p:w",
            check_cross_repo_consistency._redacted_text("connect user:p:w@host/v1 failed"),
        )
        failure = dsh_events.classify_turn_end(
            {"type": "turn_end", "status": "error",
             "message": "connect user:p:w@host/v1 failed"}
        )
        self.assertNotIn("p:w", failure.message)

    def test_path_credentials_are_extracted_and_removed_not_redacted_literal(self):
        from agent_common import llm_retry

        safe, secret = endpoint.split_endpoint_credentials(
            "https://host/v1/api_key=SECRET"
        )
        self.assertEqual(safe, "https://host/v1")
        self.assertEqual(secret, "SECRET")
        self.assertEqual(endpoint.endpoint_base("https://host/v1/api_key=SECRET"),
                         "https://host/v1")
        self.assertEqual(endpoint.redact_endpoint_url("https://host/v1/api_key=SECRET"),
                         "https://host/v1")
        selection = model_runtime.resolve_agent_selection(
            harness="dsh", model="https://host/v1/api_key=SECRET"
        )
        patch = model_runtime.dsh_patch_text(selection)
        self.assertNotIn("SECRET", patch)
        self.assertNotIn("<redacted>", patch)
        self.assertIn('baseURL: "https://host/v1"', patch)
        self.assertNotIn("SECRET", json.dumps(selection.to_record()))
        self.assertNotIn("SECRET", llm_retry.RetryProxy(
            "https://host/v1/api_key=SECRET").upstream_base)

    def test_percent_encoded_path_credentials_are_scrubbed_everywhere(self):
        from agent_common import llm_retry

        for url in (
            "https://host/v1/api%5Fkey=SECRET",
            "https://host/v1/api_key%3DSECRET",
        ):
            with self.subTest(url=url):
                self.assertEqual(endpoint.endpoint_base(url), "https://host/v1")
                self.assertEqual(endpoint.redact_endpoint_url(url), "https://host/v1")
                self.assertEqual(recovery.redact_text(url), "https://host/v1")
                self.assertEqual(llm_retry._overlay_base_url(url), "https://host/v1")
                self.assertNotIn(
                    "SECRET",
                    llm_retry.RetryProxy(url).upstream_base,
                )
                _safe, secret = endpoint.split_endpoint_credentials(url)
                self.assertEqual(secret, "SECRET")

    def test_credentials_inside_non_secret_query_values_are_scrubbed(self):
        from agent_common import llm_retry

        raw = "https://host/v1?redirect=api_key=SECRET&next=https://user:pw@evil/v1"
        redacted = recovery.redact_text(raw)
        self.assertNotIn("SECRET", redacted)
        self.assertNotIn("pw", redacted)
        self.assertNotIn(
            "SECRET",
            model_runtime._normalized_patch_base_url(
                "https://host/v1?redirect=api_key=SECRET"
            ),
        )
        safe, _secret = endpoint.split_endpoint_credentials(
            "https://host/v1?redirect=api_key=SECRET"
        )
        self.assertNotIn("SECRET", safe)
        with self.assertRaises(ValueError):
            llm_retry.RetryProxy("https://host/v1?redirect=api_key=SECRET")
        overlay = llm_retry.dots_dsh_overlay(
            model="m",
            base_url="https://host/v1?redirect=api_key=SECRET",
            context_window=100,
            max_tokens=10,
        )
        self.assertNotIn("SECRET", overlay)

    def test_non_http_and_scheme_relative_path_credentials_are_split_out(self):
        cases = {
            "ftp://host/v1/api_key=SECRET": "ftp://host/v1",
            "//host/v1/api_key=SECRET": "//host/v1",
            "host/v1/api_key=SECRET": "host/v1",
        }
        for url, expected_safe in cases.items():
            with self.subTest(url=url):
                safe, secret = endpoint.split_endpoint_credentials(url)
                self.assertEqual(safe, expected_safe)
                self.assertEqual(secret, "SECRET")
                self.assertNotIn("SECRET", safe)

    def test_embedded_query_credentials_in_non_http_urls_are_split_out(self):
        for url, expected_safe in (
            ("ftp://host/v1?redirect=api_key=SECRET", "ftp://host/v1"),
            ("//host/v1?redirect=api_key=SECRET", "//host/v1"),
        ):
            with self.subTest(url=url):
                safe, secret = endpoint.split_endpoint_credentials(url)
                self.assertEqual(safe, expected_safe)
                self.assertEqual(secret, "SECRET")
                self.assertTrue(endpoint.endpoint_credentials(url))

    def test_embedded_query_and_fragment_credentials_are_reported_and_extracted(self):
        for url in (
            "https://host/v1?redirect=api_key=SECRET",
            "https://host/v1#redirect=api_key=SECRET",
        ):
            with self.subTest(url=url):
                safe, secret = endpoint.split_endpoint_credentials(url)
                self.assertNotIn("SECRET", safe)
                self.assertEqual(secret, "SECRET")
                description = endpoint.endpoint_credentials(url)
                self.assertIn("embedded credential", description)
                with mock.patch.object(
                    model_runtime, "REJECT_ENDPOINT_CREDENTIALS", True
                ), self.assertRaises(model_runtime.ConfigError) as caught:
                    model_runtime.resolve_agent_selection(
                        harness="dsh", model=url
                    )
                self.assertIn("--agent-model-api-key", str(caught.exception))

    def test_catalog_overlay_stores_credential_free_non_http_base_urls(self):
        from agent_common import catalog

        base = json.loads(
            (PACKAGE / "model_catalog.json").read_text(encoding="utf-8")
        )
        for url in (
            "ftp://gateway.example/v1/api_key=SECRET",
            "//gateway.example/v1/api_key=SECRET",
            "//gateway.example/v1?redirect=api_key=SECRET",
        ):
            with self.subTest(url=url):
                document = json.loads(json.dumps(base))
                for entry in document["models"]:
                    if entry["id"] == "dots3-note-prev":
                        entry["base_url"] = url
                mapping = {
                    "qwen38-27b": "qwen3.8-27b",
                    "dots3-note-preview": "dots3-note-prev",
                    "deepseek-flash": "deepseek-flash",
                    "gpt-sol": "gpt-6.1-sol",
                    "claude-opus": "claude-opus-5-5",
                }
                table = {
                    key: {"id": value, "context_window": 1, "max_tokens": 1}
                    for key, value in mapping.items()
                }
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "model_catalog.json"
                    path.write_text(json.dumps(document), encoding="utf-8")
                    secrets = catalog.overlay_catalog(
                        table, path, missing_is_fatal=True
                    )
                self.assertNotIn(
                    "SECRET", json.dumps(table["dots3-note-preview"])
                )
                self.assertEqual(secrets.get("dots3-note-preview"), "SECRET")

    def test_cli_flag_without_value_does_not_mask_the_next_option(self):
        self.assertEqual(
            recovery.redact_text("run --api-key --verbose"),
            "run --api-key --verbose",
        )
        redacted = recovery.redact_text('--api-key "abc\\"def"')
        self.assertNotIn("def", redacted)
        self.assertIn("<redacted>", redacted)

    def test_path_credentials_past_the_decoding_bound_do_not_leak(self):
        import functools
        import urllib.parse
        from agent_common import llm_retry

        def encode_layers(layers):
            return functools.reduce(
                lambda text, _layer: urllib.parse.quote(text, safe=""),
                range(layers),
                "api_key=SECRET",
            )

        for layers in (17, 24):
            url = "https://host/v1/" + encode_layers(layers)
            with self.subTest(layers=layers):
                self.assertEqual(endpoint.endpoint_base(url), "https://host/v1")
                self.assertEqual(
                    endpoint.redact_endpoint_url(url), "https://host/v1"
                )
                self.assertEqual(recovery.redact_text(url), "https://host/v1")
                self.assertEqual(
                    llm_retry._overlay_base_url(url), "https://host/v1"
                )
                self.assertNotIn(
                    "SECRET", llm_retry.RetryProxy(url).upstream_base
                )
                overlay = llm_retry.dots_dsh_overlay(
                    model="m",
                    base_url=url,
                    context_window=100,
                    max_tokens=10,
                )
                self.assertNotIn("SECRET", overlay)
                safe, secret = endpoint.split_endpoint_credentials(url)
                self.assertNotIn("SECRET", safe)
                self.assertEqual(secret, "SECRET")

        deeply_encoded = "https://host/v1/" + encode_layers(80)
        with self.subTest(layers=80):
            self.assertEqual(
                endpoint.endpoint_base(deeply_encoded), "https://host/v1"
            )
            self.assertEqual(
                endpoint.redact_endpoint_url(deeply_encoded), "https://host/v1"
            )
            self.assertEqual(
                recovery.redact_text(deeply_encoded), "https://host/v1"
            )
            self.assertEqual(
                llm_retry._overlay_base_url(deeply_encoded), "https://host/v1"
            )
            self.assertNotIn(
                "SECRET", llm_retry.RetryProxy(deeply_encoded).upstream_base
            )
            safe, _secret = endpoint.split_endpoint_credentials(deeply_encoded)
            self.assertNotIn("SECRET", safe)

    def test_nested_url_query_values_are_bounded_and_not_reencoded(self):
        for base in ("https://h/?x=", "//h/?x="):
            with self.subTest(base=base):
                deep = base * 300 + "end"
                self.assertEqual(redaction._redact_value_text(deep), deep)
                nested = base * 50 + "end"
                self.assertEqual(redaction._redact_value_text(nested), nested)
                self.assertEqual(recovery.redact_text(nested), nested)

    def test_query_carries_credential_doc_matches_malformed_escaping(self):
        doc = redaction.query_carries_credential.__doc__ or ""
        self.assertIn("%ZZ", doc)
        self.assertNotIn("no pairs found", doc)


class _VerifiedRedactionFixes20261227Tests(unittest.TestCase):
    """Regression cases for the 2026-12-27 verified redaction findings."""

    def test_nested_url_credentials_are_redacted_past_the_depth_bound(self):
        import urllib.parse

        secret = "SECRET123"
        nested = "api_key=" + secret
        for _ in range(6):
            nested = "https://h/v1?q=" + urllib.parse.quote(nested, safe="")
        self.assertNotIn(secret, recovery.redact_text(nested))
        self.assertNotIn(
            secret, json.dumps(recovery.redact_value({"x": nested}))
        )
        safe, found = endpoint.split_endpoint_credentials(nested)
        self.assertNotIn(secret, safe)
        self.assertEqual(found, secret)

    def test_bracketed_authority_credentials_are_scrubbed(self):
        import check_cross_repo_consistency
        import check_model_catalog

        for url in (
            "https://[::1]:SECRET/v1",
            "https://[bad:SECRET/v1",
        ):
            with self.subTest(url=url):
                with self.assertRaises(model_runtime.ConfigError) as caught:
                    endpoint.endpoint_base(url)
                self.assertNotIn("SECRET", str(caught.exception))
                self.assertNotIn("SECRET", endpoint.redact_endpoint_url(url))
                safe, _secret = endpoint.split_endpoint_credentials(url)
                self.assertNotIn("SECRET", safe)
                self.assertNotIn("SECRET", recovery.redact_text(url))
                self.assertNotIn("SECRET", check_model_catalog._redacted_url(url))
                self.assertNotIn(
                    "SECRET", check_cross_repo_consistency._redacted(url)
                )
        self.assertEqual(
            endpoint.endpoint_base("https://[2001:db8::1]:8080/v1"),
            "https://[2001:db8::1]:8080/v1",
        )

    def test_colon_backslash_tab_credential_keys_are_credentials(self):
        import urllib.parse

        import check_model_catalog

        for key in ("db:password", "db\\password", "db\tpassword"):
            with self.subTest(key=key):
                self.assertTrue(redaction.credential_key(key))
                safe, secret = endpoint.split_endpoint_credentials(
                    "https://h/v1?%s=SECRET"
                    % urllib.parse.quote(key, safe="")
                )
                self.assertNotIn("SECRET", safe)
                self.assertEqual(secret, "SECRET")
                self.assertTrue(
                    endpoint.endpoint_credentials(
                        "https://h/v1?%s=SECRET"
                        % urllib.parse.quote(key, safe="")
                    )
                )
                self.assertEqual(
                    recovery.redact_value({key: "SECRET"})[key], "<redacted>"
                )
                self.assertEqual(
                    model_runtime.redact_prep_object({key: "SECRET"})[key],
                    "[REDACTED]",
                )
        self.assertNotIn(
            "SECRET",
            check_model_catalog._redacted_url(
                "https://h/v1?db%3Apassword=SECRET"
            ),
        )

    def test_numeric_assignments_masked_while_url_host_ports_preserved(self):
        for text in (
            "password:1234",
            "token:9999=SECRET",
            "api_key:443",
            "secret:65535",
        ):
            with self.subTest(text=text):
                self.assertNotIn("SECRET", recovery.redact_text(text))
                self.assertNotIn("1234", recovery.redact_text("password:1234"))
                self.assertIn("<redacted>", recovery.redact_text(text))
        for text in (
            "https://auth:8080/v1",
            "https://host/v1/auth:8080/x",
            "auth:8080/v1",
        ):
            with self.subTest(text=text):
                self.assertEqual(recovery.redact_text(text), text)

    def test_authorization_suffix_keys_are_credentials_everywhere(self):
        import check_model_catalog

        for key in ("x_myauthorization", "X-MyAuthorization"):
            with self.subTest(key=key):
                self.assertTrue(redaction.credential_key(key))
                self.assertTrue(
                    redaction.query_carries_credential("%s=SECRET" % key)
                )
                self.assertTrue(
                    llm_retry._query_carries_credential("%s=SECRET" % key)
                )
                self.assertTrue(
                    endpoint.endpoint_credentials("https://h/v1?%s=SECRET" % key)
                )
                safe, secret = endpoint.split_endpoint_credentials(
                    "https://h/v1?%s=SECRET" % key
                )
                self.assertNotIn("SECRET", safe)
                self.assertEqual(secret, "SECRET")
                self.assertEqual(
                    model_runtime.redact_prep_object(
                        {"name": key, "value": "plainsecret"}
                    )["value"],
                    "[REDACTED]",
                )
                self.assertNotIn(
                    "SECRET",
                    check_model_catalog._redacted_url(
                        "https://h/v1?%s=SECRET" % key
                    ),
                )

    def test_deeply_encoded_mapping_key_fails_closed(self):
        import functools

        key = functools.reduce(
            lambda text, _layer: text.replace("%", "%25"),
            range(69),
            "api%5Fkey",
        )
        self.assertTrue(redaction.credential_key(key))
        self.assertNotIn(
            "SECRET", json.dumps(recovery.redact_value({key: "SECRET"}))
        )
        self.assertNotIn(
            "SECRET", json.dumps(model_runtime.redact_prep_object({key: "SECRET"}))
        )

    def test_equals_cli_value_and_single_dash_redaction(self):
        self.assertTrue(
            model_runtime.effective_agent_model(
                ["dsh", "--endpoint", "https://h/v1", "--api-key=-abc"]
            )["api_key_set"]
        )
        self.assertEqual(
            model_runtime.effective_agent_model(
                ["dsh", "--harness", "dsh", "--model=--weird"]
            )["name"],
            "--weird",
        )
        for text in (
            "run --api-key -abc",
            "run --password -secret",
            "--authorization -x",
        ):
            with self.subTest(text=text):
                self.assertNotIn("-abc", recovery.redact_text(text))
                self.assertNotIn("-secret", recovery.redact_text(text))
                self.assertIn("<redacted>", recovery.redact_text(text))
        self.assertEqual(
            recovery.redact_text("run --api-key --verbose"),
            "run --api-key --verbose",
        )

    def test_endpoint_host_whitespace_is_rejected(self):
        for url in ("https://bad host/v1", "https://host /v1"):
            with self.subTest(url=url):
                with self.assertRaises(model_runtime.ConfigError):
                    endpoint.endpoint_base(url)
                self.assertTrue(endpoint._stored_endpoint_problem(url))


class EndpointCredentialPrecedenceTests(unittest.TestCase):
    def test_userinfo_then_path_then_query_then_fragment(self):
        for url, expected in (
            ("https://example.test/api_key=PATHSECRET?api_key=QUERYSECRET", "PATHSECRET"),
            ("https://u:USERSECRET@example.test/api_key=PATHSECRET?api_key=QUERYSECRET", "USERSECRET"),
            ("https://example.test?api_key=QUERYSECRET#api_key=FRAGMENTSECRET", "QUERYSECRET"),
        ):
            with self.subTest(url=url):
                safe, secret = endpoint.split_endpoint_credentials(url)
                self.assertEqual(secret, expected)
                self.assertNotIn("SECRET", safe)


class JsonEscapedCredentialKeyTests(unittest.TestCase):
    def test_json_unicode_escape_names_are_masked_without_breaking_json(self):
        for raw in (r'{"api\u005fkey":"FAKE_SECRET","max_tokens":5}',
                    r'{"\u0061uthorization":"Bearer FAKE_SECRET"}'):
            with self.subTest(raw=raw):
                output = recovery.redact_text(raw)
                self.assertNotIn("FAKE_SECRET", output)
                parsed = json.loads(output)
                self.assertIn("<redacted>", next(iter(parsed.values())))
                if "max_tokens" in parsed:
                    self.assertEqual(parsed["max_tokens"], 5)


class BareQueryCredentialExtractionTests(unittest.TestCase):
    def test_encoded_assignment_is_extracted_in_isolation(self):
        for encoded in ("api_key%3DFAKE_SECRET", "api%255Fkey%253DFAKE_SECRET"):
            with self.subTest(encoded=encoded):
                safe, secret = endpoint.split_endpoint_credentials(
                    "https://example.test/v1?" + encoded + "&model=x")
                self.assertEqual(safe, "https://example.test/v1?model=x")
                self.assertEqual(secret, "FAKE_SECRET")


class InvalidPortPathCredentialTests(unittest.TestCase):
    def test_invalid_port_error_masks_secret_in_path(self):
        for port in ("bad", "65536"):
            with self.subTest(port=port):
                with self.assertRaises(model_runtime.ConfigError) as error:
                    endpoint.endpoint_base("https://example.test:" + port + "/api_key=FAKE_SECRET/v1")
                self.assertIn("invalid port", str(error.exception))
                self.assertNotIn("FAKE_SECRET", str(error.exception))

if __name__ == "__main__":
    unittest.main()
