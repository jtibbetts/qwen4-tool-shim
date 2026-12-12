#!/usr/bin/env python3
"""Qwen4 tool-call shim: an OpenAI-compatible proxy that converts Qwen4's
native pseudo-XML tool-call format into OpenAI-style JSON tool_calls.

Qwen4 models emit tool calls in a native pseudo-XML protocol (defined by the
chat template and encoding_qwen4.py -- deliberately NOT valid XML and NOT
JSON): an open tag, then a function tag whose attribute-style value carries
the function name, then one parameter tag per argument with the value on the
line below it, then a close tag.

LM Studio's MLX runtime does not parse this format, so the raw text leaks
into the response content field and tool_calls stays empty. This shim sits
between your client (or LiteLLM) and LM Studio, forwards requests upstream
unchanged, and rewrites responses:

  - non-streaming: content is split into text + tool_calls, and
    finish_reason becomes "tool_calls" when calls are found
  - streaming: SSE chunks are transformed incrementally; plain text is
    forwarded as content deltas, complete tool calls are emitted as
    tool_call deltas (arguments serialized as a JSON string)

Parameter values are trimmed of the protocol's wrapper newlines and, when
the request included matching tool schemas, converted to the schema's type
(integer/number/boolean/array/object) -- mirroring Qwen's official parser.
Values that fail conversion are kept as strings.

NOTE: every tag literal below is built from chr() codes on purpose; the
literal tags confuse transport tooling that scans content for tool-call
patterns (exactly the problem this shim works around).

Usage:
    python3 shim.py [--port 1235] [--upstream http://localhost:1234]
    (env: SHIM_PORT, SHIM_UPSTREAM, SHIM_TIMEOUT; --verbose for logging)

Then point clients at http://localhost:1235/v1 (or, from Docker/LiteLLM,
http://host.docker.internal:1235/v1).

Stdlib only -- no dependencies.
"""

import argparse
import json
import logging
import os
import re
import sys
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

log = logging.getLogger("qwen4-shim")

# --- protocol tags, built from character codes (see NOTE in docstring) ---
_LT = chr(60)   # <
_GT = chr(62)   # >
_SL = chr(47)   # /

TOOL_CALL_OPEN = _LT + "tool_call" + _GT
TOOL_CALL_CLOSE = _LT + _SL + "tool_call" + _GT
_FN_OPEN = _LT + "function"
_PARAM_OPEN = _LT + "parameter"
_PARAM_CLOSE = _LT + _SL + "parameter" + _GT

# Bail out of a tool call that never closes (malformed output / truncation):
# after this many buffered bytes without the closing tag, dump as content.
MAX_TOOL_CALL_BUFFER = 65536

_HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade", "content-encoding",
    "content-length", "accept-encoding", "host",
}

# ---------------------------------------------------------------------------
# Qwen4 native tool-call parsing
# ---------------------------------------------------------------------------

_FUNC_RE = re.compile(re.escape(_FN_OPEN) + r"=([^" + re.escape(_GT) + r"]+?)" + r"\s*" + re.escape(_GT))
_PARAM_RE = re.compile(
    re.escape(_PARAM_OPEN) + r"=([^" + re.escape(_GT) + r"]+?)" + r"\s*" + re.escape(_GT)
    + r"\n?(.*?)" + r"\n?" + re.escape(_PARAM_CLOSE),
    re.S,
)


def _partial_suffix_len(buf, tag):
    """Length of the longest suffix of buf that is a proper prefix of tag."""
    for k in range(min(len(tag) - 1, len(buf)), 0, -1):
        if tag.startswith(buf[-k:]):
            return k
    return 0


def _coerce(raw, pname, fname, schemas):
    """Trim protocol wrapper newlines; convert per tool schema (Qwen parser parity).

    A "string" schema (or no schema at all) keeps the text as-is -- including
    JSON-looking values such as "75001" -- matching the official Qwen4
    response parser. integer/number/boolean/array/object convert when the
    value parses cleanly; anything that fails stays a string.
    """
    # The regex already removes exactly one wrapper newline per side; the
    # value's own whitespace (including trailing newlines) is preserved, so
    # multi-line values like code snippets survive intact.
    value = raw
    schema = ((schemas or {}).get(fname) or {}).get(pname) or {}
    types = schema.get("type")
    if isinstance(types, list):
        types = next((t for t in types if t != "null"), types[0] if types else None)
    if types == "integer":
        try:
            return int(value.strip())
        except (TypeError, ValueError):
            return value
    if types == "number":
        try:
            return float(value.strip())
        except (TypeError, ValueError):
            return value
    if types == "boolean":
        low = value.strip().lower()
        if low in ("true", "1"):
            return True
        if low in ("false", "0"):
            return False
        return value
    if types in ("array", "object"):
        try:
            parsed = json.loads(value)
        except (TypeError, ValueError):
            return value
        if isinstance(parsed, list) and types == "array":
            return parsed
        if isinstance(parsed, dict) and types == "object":
            return parsed
        return value
    return value


def _parse_tool_call_block(block, schemas):
    """Parse the text between an open tool-call tag and its closing tag.

    Returns {"name": str, "arguments": dict}, or None if the block has no
    usable function name.
    """
    m = _FUNC_RE.search(block)
    if not m:
        return None
    name = m.group(1).strip()
    if not name:
        return None
    args = {}
    for pm in _PARAM_RE.finditer(block):
        pname = pm.group(1).strip()
        args[pname] = _coerce(pm.group(2), pname, name, schemas)
    return {"name": name, "arguments": args}


class IncrementalToolCallParser:
    """Feed model text incrementally; receive deltas.

    feed(text) -> list of ("text", str) | ("tool_call", {"name": str, "arguments": dict})
    flush()    -> leftover deltas at end of stream (truncated calls become text)

    Text that could still grow into a tool-call start tag is held back until
    disambiguated, so tags are never split across emitted chunks.
    """

    def __init__(self, schemas=None):
        self._buf = ""
        self._in_call = False
        self._schemas = schemas

    def feed(self, text):
        self._buf += text
        out = []
        while True:
            if not self._in_call:
                i = self._buf.find(TOOL_CALL_OPEN)
                if i < 0:
                    keep = _partial_suffix_len(self._buf, TOOL_CALL_OPEN)
                    emit = len(self._buf) - keep
                    if emit > 0:
                        out.append(("text", self._buf[:emit]))
                        self._buf = self._buf[emit:]
                    break
                if i > 0:
                    out.append(("text", self._buf[:i]))
                self._buf = self._buf[i + len(TOOL_CALL_OPEN):]
                self._in_call = True
            else:
                j = self._buf.find(TOOL_CALL_CLOSE)
                if j < 0:
                    if len(self._buf) > MAX_TOOL_CALL_BUFFER:
                        out.append(("text", TOOL_CALL_OPEN + self._buf))
                        self._buf = ""
                        self._in_call = False
                    break
                block = self._buf[:j]
                self._buf = self._buf[j + len(TOOL_CALL_CLOSE):]
                self._in_call = False
                call = _parse_tool_call_block(block, self._schemas)
                if call is None:
                    out.append(("text", TOOL_CALL_OPEN + block + TOOL_CALL_CLOSE))
                else:
                    out.append(("tool_call", call))
        return out

    def flush(self):
        out = []
        if self._in_call:
            out.append(("text", TOOL_CALL_OPEN + self._buf))
        elif self._buf:
            out.append(("text", self._buf))
        self._buf = ""
        self._in_call = False
        return out


def parse_full_content(content, schemas=None):
    """Non-streaming: return (text, [tool_call dicts with id + JSON-string arguments])."""
    if not content:
        return content or "", []
    parser = IncrementalToolCallParser(schemas)
    deltas = parser.feed(content) + parser.flush()
    text_parts, calls = [], []
    for kind, val in deltas:
        if kind == "text":
            text_parts.append(val)
        else:
            calls.append({
                "id": "call_" + uuid.uuid4().hex[:24],
                "type": "function",
                "function": {
                    "name": val["name"],
                    "arguments": json.dumps(val["arguments"], ensure_ascii=False),
                },
            })
    return "".join(text_parts), calls


def _schemas_from_request(body):
    """Map {function_name: {param_name: schema}} from an OpenAI tools request."""
    schemas = {}
    for tool in body.get("tools") or []:
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        name = fn.get("name")
        if not name:
            continue
        props = (fn.get("parameters") or {}).get("properties")
        schemas[name] = props if isinstance(props, dict) else {}
    return schemas


# ---------------------------------------------------------------------------
# HTTP proxy
# ---------------------------------------------------------------------------


class ShimHandler(BaseHTTPRequestHandler):
    """Forwards everything upstream; rewrites chat-completions responses."""

    protocol_version = "HTTP/1.1"
    server_version = "Qwen4ToolShim/1.0"
    upstream = "http://localhost:1234"
    timeout = 600
    verbose = False

    def log_message(self, fmt, *args):
        log.info("%s - %s", self.address_string(), fmt % args)

    # -- request helpers ---------------------------------------------------

    def _read_body(self):
        te = (self.headers.get("transfer-encoding") or "").lower()
        if "chunked" in te:
            body = b""
            while True:
                line = self.rfile.readline().strip()
                if not line:
                    break
                try:
                    size = int(line.split(b";")[0], 16)
                except ValueError:
                    break
                if size == 0:
                    self.rfile.readline()
                    break
                body += self.rfile.read(size)
                self.rfile.readline()
            return body
        length = int(self.headers.get("content-length") or 0)
        return self.rfile.read(length) if length > 0 else b""

    def _forward_headers(self):
        return {k: v for k, v in self.headers.items()
                if k.lower() not in _HOP_BY_HOP}

    def _upstream_request(self, body):
        url = self.upstream.rstrip("/") + self.path
        if self.verbose:
            log.info("-> %s %s (%d bytes)", self.command, url, len(body or b""))
        req = urllib.request.Request(
            url,
            data=body if body else None,
            headers=self._forward_headers(),
            method=self.command,
        )
        return urllib.request.urlopen(req, timeout=self.timeout)

    # -- verbs ---------------------------------------------------------------

    def do_GET(self):
        self._proxy()

    def do_POST(self):
        self._proxy()

    def do_PUT(self):
        self._proxy()

    def do_DELETE(self):
        self._proxy()

    def do_PATCH(self):
        self._proxy()

    def _proxy(self):
        body = self._read_body()
        try:
            resp = self._upstream_request(body)
        except urllib.error.HTTPError as e:
            self._send_raw(e.code, dict(e.headers), e.read())
            return
        except (urllib.error.URLError, OSError) as e:
            payload = json.dumps({"error": {
                "message": "qwen4-shim: upstream unreachable: %s" % e,
                "type": "proxy_error",
            }}).encode("utf-8")
            self._send_raw(502, {"Content-Type": "application/json"}, payload)
            return

        ctype = (resp.headers.get("Content-Type") or "").lower()
        if "text/event-stream" in ctype:
            self._proxy_stream(resp, body)
            return

        payload = resp.read()
        if ("application/json" in ctype
                and self.path.rstrip("/").endswith("chat/completions")):
            try:
                payload = self._transform_json(payload, body)
            except Exception:
                log.exception("transform failed; passing response through")
        self._send_raw(resp.status, dict(resp.headers), payload)

    def _send_raw(self, status, headers, payload):
        self.send_response(status)
        sent = set()
        for key, value in headers.items():
            lk = key.lower()
            if lk in _HOP_BY_HOP or lk in ("server", "date"):
                continue
            self.send_header(key, value)
            sent.add(lk)
        if "content-length" not in sent:
            self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(payload)
        self.wfile.flush()

    # -- transformations ----------------------------------------------------

    def _transform_json(self, payload, request_body):
        data = json.loads(payload)
        schemas = None
        if request_body:
            try:
                schemas = _schemas_from_request(json.loads(request_body))
            except ValueError:
                schemas = None
        changed = False
        for choice in data.get("choices") or []:
            msg = choice.get("message") or choice.get("delta") or {}
            content = msg.get("content")
            if isinstance(content, str) and TOOL_CALL_OPEN in content:
                text, calls = parse_full_content(content, schemas)
                if calls:
                    msg["content"] = text
                    msg["tool_calls"] = (msg.get("tool_calls") or []) + calls
                    if choice.get("finish_reason") in (None, "stop"):
                        choice["finish_reason"] = "tool_calls"
                    changed = True
        if not changed:
            return payload
        return json.dumps(data, ensure_ascii=False).encode("utf-8")

    def _proxy_stream(self, resp, request_body):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        schemas = None
        if request_body:
            try:
                schemas = _schemas_from_request(json.loads(request_body))
            except ValueError:
                schemas = None
        parser = IncrementalToolCallParser(schemas)
        state = {"calls": 0}
        wfile = self.wfile

        def emit(obj):
            wfile.write(b"data: "
                        + json.dumps(obj, ensure_ascii=False).encode("utf-8")
                        + b"\n\n")
            wfile.flush()

        def emit_text(text):
            emit({"choices": [{"index": 0, "delta": {"content": text}}]})

        def emit_call(call):
            idx = state["calls"]
            state["calls"] += 1
            emit({"choices": [{"index": 0, "delta": {"tool_calls": [{
                "index": idx,
                "id": "call_" + uuid.uuid4().hex[:24],
                "type": "function",
                "function": {
                    "name": call["name"],
                    "arguments": json.dumps(call["arguments"], ensure_ascii=False),
                },
            }]}}]})

        try:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    for kind, val in parser.flush():
                        if kind == "text" and val:
                            emit_text(val)
                    wfile.write(b"data: [DONE]\n\n")
                    wfile.flush()
                    break
                try:
                    chunk = json.loads(data)
                except ValueError:
                    continue
                if not chunk.get("choices"):
                    emit(chunk)  # usage-only chunk or other: pass through
                    continue
                for choice in chunk["choices"]:
                    delta = choice.get("delta")
                    if not isinstance(delta, dict):
                        emit(chunk)
                        continue
                    content = delta.get("content")
                    if isinstance(content, str) and content:
                        texts, calls = [], []
                        for kind, val in parser.feed(content):
                            (texts if kind == "text" else calls).append(val)
                        text = "".join(texts)
                        if text:
                            emit_text(text)
                        for call in calls:
                            emit_call(call)
                        rest = {k: v for k, v in delta.items() if k != "content"}
                        if rest or choice.get("finish_reason") is not None:
                            out = {k: v for k, v in chunk.items() if k != "choices"}
                            out["choices"] = [dict(choice, delta=rest or None)]
                            fr = choice.get("finish_reason")
                            if fr == "stop" and state["calls"] > 0:
                                out["choices"][0]["finish_reason"] = "tool_calls"
                            emit(out)
                        continue
                    # no content: forward as-is, adjusting finish_reason
                    fr = choice.get("finish_reason")
                    if fr == "stop" and state["calls"] > 0:
                        out = {k: v for k, v in chunk.items() if k != "choices"}
                        new_choice = dict(choice)
                        new_choice["finish_reason"] = "tool_calls"
                        out["choices"] = [new_choice]
                        emit(out)
                    else:
                        emit(chunk)
        except (BrokenPipeError, ConnectionResetError):
            log.info("client disconnected mid-stream")
        except OSError as e:
            log.warning("upstream stream error: %s", e)


def main():
    ap = argparse.ArgumentParser(
        description="Qwen4 tool-call shim (OpenAI-compatible proxy)")
    ap.add_argument("--port", type=int,
                    default=int(os.environ.get("SHIM_PORT", "1235")))
    ap.add_argument("--upstream",
                    default=os.environ.get("SHIM_UPSTREAM", "http://localhost:1234"))
    ap.add_argument("--timeout", type=float,
                    default=float(os.environ.get("SHIM_TIMEOUT", "600")))
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s")
    ShimHandler.upstream = args.upstream
    ShimHandler.timeout = args.timeout
    ShimHandler.verbose = args.verbose

    server = ThreadingHTTPServer(("127.0.0.1", args.port), ShimHandler)
    log.info("qwen4-shim listening on http://127.0.0.1:%d -> %s",
             args.port, args.upstream)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
