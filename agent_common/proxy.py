"""Loopback HTTP proxies for the harness providers.

Two proxies: the request-preparation proxy merges the provider's ``prep``
object into the child's outgoing JSON, and the compaction proxy retries the Dots
summariser with the shared retry schedule.  Both bind ``127.0.0.1`` only, refuse
redirects and hop-by-hop headers, and bound their request bodies.

They read the two stateful facts they need -- the selection's provider settings
and the retry schedule -- through :func:`_runtime` (a call-time import), because
``model_runtime`` imports these public start/stop functions and the state lives
there.  Everything else (the credential predicate, the query helpers, the
retry-proxy registry) is imported directly.

Example:
    ``start_prep_proxy("https://host/v1", {"temperature": 0})`` returns a base
    URL whose loopback port answers for the child; ``stop_prep_proxy(url)``
    shuts it down.

Counterexample:
    Do not pass a proxied base URL to a record: it names ``127.0.0.1`` and a
    live port, not the provider.
"""

from __future__ import annotations

import contextlib
import http.server
import json
import re
import threading
import urllib.parse
import urllib.request
from typing import Any, Dict, Mapping, Optional, Tuple

from . import redaction as _redaction
from .endpoint import (
    _query_pairs,
    _secret_query_key,
    endpoint_base,
    endpoint_credentials,
    split_endpoint_credentials,
)
from .errors import config_error
from .llm_retry import (
    MAX_RESPONSE_BODY_BYTES,
    ResponseBodyTooLargeError,
    _PROXY_REGISTRY as _SHARED_PROXY_REGISTRY,
    _append_merged_query as _append_query,
    _declared_content_length,
    _forwardable_request_headers,
    _forwardable_response_headers,
    _parse_content_length_value,
    _query_carries_credential,
    _read_bounded_body,
    _read_request_body,
    _reject_dot_segments,
    _relay_response_body,
    _request_is_chunked,
    start_retry_proxy,
    stop_retry_proxy,
)

_RUNTIME = None


def _runtime():
    """The runtime module, imported on first use to break the import cycle."""
    global _RUNTIME
    if _RUNTIME is None:
        from . import model_runtime as runtime

        _RUNTIME = runtime
    return _RUNTIME


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse redirects for the key-bearing ``/models`` probe.

    urllib's default redirect handler reuses the original request headers, including the
    ``Authorization`` header built from ``--agent-model-api-key``.  A redirected probe would
    therefore hand the key to whatever host the endpoint names.  Returning ``None`` makes
    urllib raise ``HTTPError`` (caught below) instead of following the 3xx.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401
        return None


_PREP_OPENER = urllib.request.build_opener(
    _NoRedirectHandler, urllib.request.ProxyHandler({})
)


def _copy_override(value: Any, active: set, depth: int) -> Any:
    """Validate/copy a Mapping/list override with the cycle and depth guards.

    The old merge assigned a Mapping/list override directly when the base key
    was absent, so a cyclic or too-deep object bypassed both guards.
    """
    if not isinstance(value, (Mapping, list, tuple)):
        return value
    if depth > 64:
        raise config_error("the request preparation object is nested too deeply")
    marker = id(value)
    if marker in active:
        raise config_error("the request preparation object is cyclic")
    active.add(marker)
    try:
        if isinstance(value, Mapping):
            copied: Dict[str, Any] = {}
            for key, item in value.items():
                copied[key] = _copy_override(item, active, depth + 1)
            return copied
        items = [_copy_override(item, active, depth + 1) for item in value]
        return tuple(items) if isinstance(value, tuple) else items
    finally:
        active.discard(marker)


def _deep_merge(
    base: Dict[str, Any],
    override: Mapping[str, Any],
    active: set,
    depth: int,
) -> Dict[str, Any]:
    if depth > 64:
        raise config_error("the request preparation object is nested too deeply")
    marker = id(override)
    if marker in active:
        raise config_error("the request preparation object is cyclic")
    active.add(marker)
    try:
        for key, value in override.items():
            if isinstance(value, Mapping):
                if isinstance(base.get(key), dict):
                    _deep_merge(base[key], value, active, depth + 1)
                else:
                    base[key] = _copy_override(value, active, depth + 1)
            elif isinstance(value, (list, tuple)):
                base[key] = _copy_override(value, active, depth + 1)
            else:
                base[key] = value
    finally:
        active.discard(marker)
    return base


def deep_merge(base: Dict[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    """Recursively merge ``override`` into ``base`` in place and return ``base``.

    A missing key in ``override`` leaves the default untouched; a nested object
    is merged key by key; any other value (including a list or a scalar)
    replaces the default.  This is the ``--agent-model-prep-json`` contract: an
    incomplete object is valid because it only overrides the keys it carries.

    Example:
        ``deep_merge({"a":{"b":1}}, {"a":{"c":2}})`` yields
        ``{"a":{"b":1,"c":2}}``.

    Counterexample:
        A list or scalar override replaces the whole value; it is not appended or
        merged element-wise.  A non-mapping override or a cyclic object raises
        ``ConfigError`` instead of an ``AttributeError``/``RecursionError``.
    """
    if not isinstance(base, dict):
        raise config_error("the merge base must be a JSON object")
    if not isinstance(override, Mapping):
        raise config_error(
            "the merge override must be a JSON object, not %s"
            % type(override).__name__
        )
    return _deep_merge(base, override, set(), 0)


class _PrepProxyHandler(http.server.BaseHTTPRequestHandler):
    """Forward DSH's OpenAI-compatible requests, merging the prep object."""

    protocol_version = "HTTP/1.0"

    def log_message(self, *args: Any) -> None:        # keep the adapter's stderr readable
        pass

    def _send_error(self, status: int, message: str) -> None:
        raw = json.dumps({"error": {"message": message}}).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        with contextlib.suppress(OSError):
            self.wfile.write(raw)

    def _target(self) -> str:
        base = str(self.server.target_base).rstrip("/")  # type: ignore[attr-defined]
        path = self.path or "/"
        if "#" in path:
            raise ValueError("request target must not carry a URL fragment")
        try:
            parsed_path = urllib.parse.urlsplit(path)
        except ValueError as exc:
            raise ValueError("invalid request target: %s" % exc) from None
        if parsed_path.scheme or parsed_path.netloc or path.startswith("//"):
            raise ValueError("absolute-form request targets are not supported")
        if not path.startswith("/"):
            raise ValueError("request target must start with '/'")
        # Compare only the path component: ``/v1?x=1`` is under /v1 even
        # though it does not start with ``/v1/``, and prefixing it as well
        # produced ``/v1/v1?x=1`` on the upstream.
        path_only = path.split("?", 1)[0]
        # The configured target was checked at startup, but the client's own query
        # was forwarded verbatim: ``?api_key=SECRET`` reached the provider even though
        # the documented guarantee says a credential-bearing query is never forwarded.
        # Share the retry proxy's predicate so a credential embedded in a non-secret
        # parameter value (``?x=api_key=SECRET``) is refused by both proxies.
        if _query_carries_credential(parsed_path.query):
            raise ValueError(
                "request target must not carry a credential-bearing query parameter"
            )
        _reject_dot_segments(path_only)
        if path_only == "/v1" or path_only.startswith("/v1/"):
            path = path[3:]
        # http.client writes the request line as ASCII; a raw non-ASCII path
        # raised UnicodeEncodeError and killed the handler thread.  Percent
        # encode it, keeping existing escapes and reserved characters.
        target = base + urllib.parse.quote(path, safe="/?&=%:@!$'()*+,;~-._[]")
        query = str(getattr(self.server, "target_query", "") or "")
        return _append_query(target, query)

    def _forward(self, method: str, body: Optional[bytes] = None) -> None:
        headers = _forwardable_request_headers(
            self.headers, extra_skip=("accept-encoding",)
        )
        if body is not None:
            headers["Content-Length"] = str(len(body))
        try:
            target = self._target()
        except ValueError as exc:
            self._send_error(400, str(exc))
            return
        request = urllib.request.Request(
            target, data=body, headers=headers, method=method
        )
        try:
            response = _PREP_OPENER.open(request, timeout=600.0)
        except urllib.error.HTTPError as exc:
            try:
                if 300 <= exc.code < 400:
                    # urllib's default redirect handler would resend the request,
                    # including the Authorization header, to the Location host and
                    # a 302 would even turn the POST into a GET.  Refuse instead.
                    raw = json.dumps(
                        {
                            "error": {
                                "message": "custom endpoint proxy refused a redirect "
                                "(HTTP %d); credentials are not forwarded to another "
                                "host" % exc.code
                            }
                        }
                    ).encode()
                    self.send_response(502)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    with contextlib.suppress(OSError):
                        self.wfile.write(raw)
                    return
                try:
                    raw = _read_bounded_body(exc)
                except (
                    OSError,
                    http.client.HTTPException,
                    ResponseBodyTooLargeError,
                ) as read_error:
                    # A truncated upstream error body makes ``read()`` raise
                    # IncompleteRead.  Without this guard it escaped the handler,
                    # closed the client connection and hid the upstream status.
                    raw = json.dumps(
                        {
                            "error": {
                                "message": "custom endpoint proxy could not read "
                                "the upstream error body: %s" % read_error
                            }
                        }
                    ).encode()
                    self.send_response(502)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    with contextlib.suppress(OSError):
                        self.wfile.write(raw)
                    return
                self.send_response(exc.code)
                forwarded_headers = _forwardable_response_headers(
                    exc.headers.items() if exc.headers else ()
                )
                for key, value in forwarded_headers:
                    self.send_header(key, value)
                if not any(
                    key.lower() == "content-type"
                    for key, _value in forwarded_headers
                ):
                    self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                with contextlib.suppress(OSError):
                    self.wfile.write(raw)
            finally:
                with contextlib.suppress(OSError):
                    exc.close()
            return
        except ValueError as exc:
            # ``http.client`` encodes the request line as ASCII, so a non-ASCII
            # path raises UnicodeEncodeError (a ValueError).  The client must
            # get a 4xx, not an empty response and a dead handler thread.
            self._send_error(400, str(exc))
            return
        except (urllib.error.URLError, OSError, TimeoutError, http.client.HTTPException) as exc:
            # ``BadStatusLine``/``IncompleteRead`` are ``http.client.HTTPException``, not
            # ``OSError``; without them a malformed upstream response escaped ``do_POST`` and
            # the harness saw a closed connection instead of this structured 502 body.
            raw = json.dumps(
                {"error": {"message": "custom endpoint proxy failed: %s" % exc}}
            ).encode()
            self.send_response(502)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            with contextlib.suppress(OSError):
                self.wfile.write(raw)
            return
        try:
            response_header_items = list(response.headers.items())
            declared_length = next(
                (
                    value
                    for name, value in response_header_items
                    if name.lower() == "content-length"
                ),
                None,
            )
            if declared_length is not None and any(
                name.lower() == "transfer-encoding"
                for name, _ in response_header_items
            ):
                self._send_error(502, "upstream response has conflicting framing headers")
                return
            declared_bytes = None
            if declared_length is not None:
                try:
                    declared_bytes = _parse_content_length_value(declared_length)
                except (TypeError, ValueError):
                    # Never forward a malformed or negative framing header with
                    # a relayed body.
                    self._send_error(
                        502,
                        "upstream response has an invalid Content-Length header",
                    )
                    return
                if declared_bytes > MAX_RESPONSE_BODY_BYTES:
                    self._send_error(
                        502,
                        "upstream response body is larger than %d bytes"
                        % MAX_RESPONSE_BODY_BYTES,
                    )
                    return
            status = getattr(response, "status", 200)
            chunked_response = any(
                name.lower() == "transfer-encoding"
                and "chunked" in str(value).lower()
                for name, value in response_header_items
            )
            if declared_length is None and chunked_response and self.request_version >= "HTTP/1.1":
                # Keep streaming, but transmit a downstream chunk terminator
                # only after the upstream framing completes successfully.
                self.close_connection = True
                self.protocol_version = "HTTP/1.1"
                self.send_response(status)
                for key, value in _forwardable_response_headers(
                    response_header_items
                ):
                    self.send_header(key, value)
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Connection", "close")
                self.end_headers()

                def write_chunk(chunk: bytes) -> None:
                    self.wfile.write(("%x\r\n" % len(chunk)).encode("ascii"))
                    self.wfile.write(chunk + b"\r\n")
                    self.wfile.flush()

                try:
                    complete = _relay_response_body(
                        response, write_chunk, limit=MAX_RESPONSE_BODY_BYTES
                    )
                    if complete:
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                except (ResponseBodyTooLargeError, OSError):
                    return
                return
            if declared_length is None:
                # A close-delimited response has no framing header, so an
                # oversized body would surface after a 200 status as a clean
                # EOF.  Buffer it within the bound before sending any headers;
                # an overflow is a structured 502 and a successful body gets
                # an explicit Content-Length.
                try:
                    buffered = _read_bounded_body(
                        response, MAX_RESPONSE_BODY_BYTES
                    )
                except ResponseBodyTooLargeError as exc:
                    self._send_error(502, str(exc))
                    return
                except (OSError, ValueError, http.client.HTTPException) as exc:
                    self._send_error(
                        502,
                        "upstream response body was truncated: %s" % (exc,),
                    )
                    return
                self.send_response(status)
                for key, value in _forwardable_response_headers(
                    response_header_items
                ):
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(buffered)))
                self.end_headers()
                with contextlib.suppress(OSError):
                    self.wfile.write(buffered)
                    self.wfile.flush()
                return
            self.send_response(status)
            for key, value in _forwardable_response_headers(response_header_items):
                self.send_header(key, value)
            # ``_forwardable_response_headers`` drops the framing header; re-emit
            # the validated upstream value so a truncated success body raises
            # IncompleteRead on the client instead of looking like a short 200.
            self.send_header("Content-Length", str(declared_bytes))
            self.end_headers()
            try:
                _relay_response_body(
                    response,
                    lambda chunk: (self.wfile.write(chunk), self.wfile.flush()),
                    limit=MAX_RESPONSE_BODY_BYTES,
                )
            except ResponseBodyTooLargeError:
                # The headers are already on the wire; closing the upstream
                # response (below) aborts the oversized stream instead of
                # forwarding more bytes.
                return
        finally:
            with contextlib.suppress(OSError):
                response.close()

    def do_GET(self) -> None:
        if self._chunked():
            self._send_error(400, "Transfer-Encoding is not supported by the custom endpoint proxy")
            return
        try:
            _declared_content_length(self.headers)
        except ValueError as exc:
            self._send_error(400, str(exc))
            return
        self._forward("GET")

    def _chunked(self) -> bool:
        return _request_is_chunked(self.headers)

    def do_POST(self) -> None:
        if self._chunked():
            # Reading only Content-Length silently forwarded a chunked POST
            # without its body.  Reject the unsupported framing (the retry
            # proxy does the same) instead of corrupting a valid request.
            raw = json.dumps(
                {
                    "error": {
                        "message": "Transfer-Encoding (including chunked request bodies) "
                        "is not supported by the custom endpoint proxy"
                    }
                }
            ).encode()
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            with contextlib.suppress(OSError):
                self.wfile.write(raw)
            return
        try:
            body = _read_request_body(self.rfile, self.headers) or b""
        except ValueError as exc:
            # Do not treat an unparsable Content-Length as an empty body and
            # forward a corrupted request.  Report the actual reason (invalid
            # header, oversized body or truncated body), like the retry proxy.
            raw = json.dumps(
                {"error": {"message": str(exc) or "invalid request body"}}
            ).encode()
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            with contextlib.suppress(OSError):
                self.wfile.write(raw)
            return
        prep = getattr(self.server, "prep", None)  # type: ignore[attr-defined]
        if prep and body:
            try:
                payload = json.loads(body)
            except RecursionError:
                # Deeply nested remote input is a bad request, not a handler
                # crash.  The old code caught only ValueError, so the thread
                # died and the client saw RemoteDisconnected.
                self._send_error(400, "request body is nested too deeply")
                return
            except ValueError:
                payload = None
            if isinstance(payload, dict):
                try:
                    deep_merge(payload, prep)
                # The error class is the host's (rebindable) one, so it is
                # resolved through the runtime at handling time.
                except _runtime().ConfigError as exc:
                    # The prep object is caller-validated at startup, but a
                    # valid deep request body plus a valid deep prep can still
                    # exceed the merge bound.  Answer with the same structured
                    # 400 the other validation paths use.
                    self._send_error(400, str(exc))
                    return
                try:
                    body = json.dumps(payload, allow_nan=False).encode("utf-8")
                except (TypeError, ValueError) as exc:
                    self._send_error(
                        400, "prep object is not JSON-serialisable: %s" % exc
                    )
                    return
        self._forward("POST", body)


def start_prep_proxy(target_base: str, prep: Mapping[str, Any]) -> Tuple[str, str]:
    """``(base_url, error)`` for a local proxy that merges ``prep`` into POSTs.

    The returned base URL replaces the endpoint in the generated DSH patch; the
    proxy is otherwise transparent.  Only created when a prep object is present.

    Example:
        ``base, err = start_prep_proxy("https://host/v1", {"temperature":0})``
        returns a loopback base URL.

    Counterexample:
        An empty prep object still starts a proxy if called directly; callers
        should skip it when there is nothing to merge.  An empty or non-http(s)
        target returns ``("", error)`` and starts nothing.
    """
    target_text = str(target_base or "")
    try:
        _safe_target, target_secret = split_endpoint_credentials(target_text)
    except (TypeError, ValueError):
        _safe_target, target_secret = "", ""
    if target_secret:
        # ``endpoint_base`` strips userinfo for artifact safety; silently
        # starting an unauthenticated proxy hides the lost credential until the
        # first 401.  Reject it like RetryProxy does.
        return "", (
            "target_base must not carry a credential; pass it in the "
            "forwarded Authorization header instead"
        )
    try:
        normalized_target = endpoint_base(target_text)
    except _runtime().ConfigError as exc:
        return "", str(exc)
    # ``endpoint_base`` deliberately drops the query for artifact safety.  A
    # gateway can require a non-secret query parameter (``api-version=2024``),
    # so keep the non-secret part for the forwarded request only.
    target_query = ""
    try:
        parsed_target = urllib.parse.urlsplit(target_text)
        target_query = _redaction._sanitize_query(
            parsed_target.query,
            _secret_query_key,
            _redaction._authorization_key,
        )
    except ValueError:
        target_query = ""
    try:
        prep_object = dict(prep)
        # Fail at startup, not inside the first request's handler thread.
        # allow_nan=False rejects a directly supplied NaN/Infinity too, and
        # RecursionError covers a prep object too deep to encode.
        json.dumps(prep_object, allow_nan=False)
    except (TypeError, ValueError, RecursionError) as exc:
        return "", "prep object is not JSON-serialisable: %s" % exc
    try:
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _PrepProxyHandler)
    except OSError as exc:
        return "", "%s: %s" % (type(exc).__name__, exc)
    server.target_base = normalized_target                  # type: ignore[attr-defined]
    server.target_query = target_query                     # type: ignore[attr-defined]
    server.prep = prep_object                              # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    server._gdp_thread = thread                           # type: ignore[attr-defined]
    base = "http://127.0.0.1:%s/v1" % server.server_address[1]
    _SHARED_PROXY_REGISTRY.add(server, kind="prep", base=base)
    return base, ""


def stop_prep_proxy(server: Any = None) -> None:
    """Stop one prep proxy, or every prep proxy this process started when omitted.

    ``server`` may be the base URL returned by :func:`start_prep_proxy`; parallel
    verifier passes each stop only their own proxy.

    Example:
        ``stop_prep_proxy(base)`` stops the proxy for that base URL;
        ``stop_prep_proxy()`` stops every prep proxy this process started.

    Counterexample:
        Stopping an unknown base is a no-op; it does not raise.
    """
    if isinstance(server, str):
        # An unknown base URL is not "all proxies": the docstring's no-op
        # counterexample.  Only an explicit None means stop all prep proxies.
        targets = _SHARED_PROXY_REGISTRY.targets(base=server, kind="prep")
    elif server is not None:
        targets = _SHARED_PROXY_REGISTRY.targets(item=server)
    else:
        targets = _SHARED_PROXY_REGISTRY.targets(kind="prep")
    for item in targets:
        if item is None:
            continue
        thread = getattr(item, "_gdp_thread", None)
        with contextlib.suppress(OSError):
            item.shutdown()
        with contextlib.suppress(OSError):
            item.server_close()
        # ``start_prep_proxy`` stores the serving thread; without the join a
        # caller cannot wait for the handler thread before reusing state.  The
        # retry proxy's ``stop`` already joins.
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)


def compaction_proxy_target(
    selection: Optional[_runtime().AgentSelection], *, base_url_override: Optional[str] = None
) -> str:
    """The upstream base URL whose compaction calls need the retrying proxy.

    ``base_url_override`` is the caller's resolved provider base (an adapter's
    ``--base-url`` override); the compaction route must share the regular
    provider's upstream rather than fall back to the environment-derived default
    while the regular provider uses the override.

    Example:
        A Dots selection returns its upstream base URL.

    Counterexample:
        A non-Dots selection returns ``""``; there is no proxy target to start.
    """
    if selection is None or selection.model is None:
        return ""
    try:
        settings = _runtime()._provider_family_settings(selection)
    except (_runtime().ConfigError, KeyError, TypeError, ValueError):
        return ""
    if settings.get("family") != "dots":
        return ""
    raw = str(base_url_override or settings.get("base_url") or "")
    if not raw:
        return ""
    # Live-target credential policy: start_prep_proxy and RetryProxy reject a
    # credential-bearing target rather than silently stripping it and sending
    # unauthenticated requests.  This helper returns only the target string,
    # so a credential-bearing override yields "" (no proxy target) instead of
    # the host-only URL.
    try:
        _safe_target, target_secret = split_endpoint_credentials(raw)
    except (TypeError, ValueError):
        _safe_target, target_secret = "", ""
    try:
        credential_problem = endpoint_credentials(raw)
    except Exception:  # noqa: BLE001 - an unreadable target is not usable
        credential_problem = "unreadable endpoint credential"
    if (
        target_secret
        or credential_problem
        or _redaction._is_credential_userinfo(raw)
    ):
        return ""
    try:
        # Strip a ``/chat/completions`` suffix (and credential-free the URL)
        # with the same normalizer every other route uses, so the loopback
        # proxy does not duplicate the path on every forwarded request.
        return _runtime()._normalized_patch_base_url(raw)
    except Exception:
        # Never return the raw override on a normalization failure: an
        # unparsable/non-http value can carry plaintext userinfo or a query
        # secret.  Return its credential-free split form (or empty).
        try:
            safe, _secret = split_endpoint_credentials(raw)
            return safe
        except Exception:
            return ""


def start_compaction_proxy(
    target_base: str, *, log_callback: Optional[Any] = None
) -> Tuple[Optional[Any], str]:
    """Start the retrying proxy for the dots compaction route.

    Example:
        ``start_compaction_proxy("https://dots/v1")`` returns ``(proxy, base)`` or
        ``(None, "")`` on failure.

    Counterexample:
        It always uses the dedicated compaction name and retry policy; do not use
        it as a general-purpose proxy for other providers.
    """
    return start_retry_proxy(
        target_base,
        _runtime().RETRY_SCHEDULE,
        name="gdp-compaction",
        log=log_callback,
        kind="compaction",
    )


def stop_compaction_proxy(proxy: Any = None) -> None:
    """Stop one compaction proxy, or every one this process started.

    Example:
        ``stop_compaction_proxy(proxy)`` stops one; ``stop_compaction_proxy()``
        stops all.

    Counterexample:
        A ``None`` argument means "all compaction proxies", not "none"; an
        unrelated proxy started with ``start_retry_proxy()`` is not touched.
    """
    if proxy is None:
        stop_retry_proxy(kind="compaction")
    else:
        stop_retry_proxy(proxy)
