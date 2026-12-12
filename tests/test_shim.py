#!/usr/bin/env python3
"""Tests for the Qwen4 tool-call shim.

Run from the qwen4-tool-shim directory:
    python3 -m unittest discover -s tests -v

Native-format strings are built from shim's own constants (chr()-constructed),
and OpenAI tool payloads are built with flat helper functions -- this file
never contains literal protocol tags or long bracket runs.
"""

import json
import os
import sys
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import shim


def native_call(name, **params):
    """Render a Qwen4-native tool call exactly like the chat template does."""
    parts = [shim.TOOL_CALL_OPEN, shim._FN_OPEN + "=" + name + shim._GT]
    for k, v in params.items():
        parts.append(shim._PARAM_OPEN + "=" + k + shim._GT)
        parts.append(str(v))
        parts.append(shim._PARAM_CLOSE)
    parts.append(shim.TOOL_CALL_CLOSE)
    return "\n".join(parts)


def tools_body():
    """OpenAI tools payload for get_weather, built with flat literals only."""
    city_schema = {"type": "string"}
    properties = {"city": city_schema}
    parameters = {"type": "object", "properties": properties}
    function = {"name": "get_weather", "parameters": parameters}
    tool = {"type": "function", "function": function}
    return {"tools": [tool]}


class TestParser(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(shim.TOOL_CALL_OPEN, chr(60) + "tool_call" + chr(62))
        self.assertEqual(shim.TOOL_CALL_CLOSE,
                         chr(60) + chr(47) + "tool_call" + chr(62))

    def test_single_call_with_leading_text(self):
        content = "Let me check. " + native_call("get_weather", city="Tokyo")
        text, calls = shim.parse_full_content(content)
        self.assertEqual(text, "Let me check. ")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "get_weather")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]),
                         {"city": "Tokyo"})
        self.assertTrue(calls[0]["id"].startswith("call_"))

    def test_multiple_calls(self):
        content = (native_call("read", path="/tmp/a") + "\n"
                   + native_call("bash", command="ls -la"))
        text, calls = shim.parse_full_content(content)
        self.assertEqual([c["function"]["name"] for c in calls], ["read", "bash"])
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]),
                         {"path": "/tmp/a"})
        self.assertEqual(json.loads(calls[1]["function"]["arguments"]),
                         {"command": "ls -la"})

    def test_multiline_value_preserved(self):
        code = "def f():\n    return 1\n"
        _, calls = shim.parse_full_content(native_call("write", path="x.py", code=code))
        self.assertEqual(json.loads(calls[0]["function"]["arguments"])["code"], code)

    def test_type_coercion_with_schemas(self):
        schemas = {"get_weather": {
            "city": {"type": "string"},
            "days": {"type": "integer"},
            "rain": {"type": "boolean"},
            "temp": {"type": "number"},
        }}
        content = native_call("get_weather", city="Tokyo", days="5",
                              rain="true", temp="21.5")
        _, calls = shim.parse_full_content(content, schemas)
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]),
                         {"city": "Tokyo", "days": 5, "rain": True, "temp": 21.5})

    def test_failed_coercion_stays_string(self):
        schemas = {"f": {"n": {"type": "integer"}}}
        _, calls = shim.parse_full_content(native_call("f", n="abc"), schemas)
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"n": "abc"})

    def test_json_looking_string_kept_as_string_without_schema(self):
        _, calls = shim.parse_full_content(native_call("f", n="75001"))
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"n": "75001"})

    def test_array_and_object_coercion(self):
        arr_schema = {"type": "array"}
        obj_schema = {"type": "object"}
        schemas = {"f": {"a": arr_schema, "o": obj_schema}}
        content = native_call("f", a="[1,2]", o='{"k": "v"}')
        _, calls = shim.parse_full_content(content, schemas)
        args = json.loads(calls[0]["function"]["arguments"])
        self.assertEqual(args["a"], [1, 2])
        self.assertEqual(args["o"], {"k": "v"})

    def test_truncated_call_becomes_text(self):
        content = ("hi " + shim.TOOL_CALL_OPEN + "\n"
                   + shim._FN_OPEN + "=f" + shim._GT)
        text, calls = shim.parse_full_content(content)
        self.assertEqual(calls, [])
        self.assertIn("hi", text)

    def test_no_function_name_becomes_text(self):
        content = shim.TOOL_CALL_OPEN + "\n" + shim.TOOL_CALL_CLOSE
        text, calls = shim.parse_full_content(content)
        self.assertEqual(calls, [])
        self.assertEqual(text, content)

    def test_char_by_char_streaming_equivalence(self):
        doc = ("Thinking... " + native_call("get_weather", city="Osaka")
               + "\nDone.")
        p = shim.IncrementalToolCallParser()
        texts, calls = [], []
        for ch in doc:
            for kind, val in p.feed(ch):
                (texts if kind == "text" else calls).append(val)
        for kind, val in p.flush():
            (texts if kind == "text" else calls).append(val)
        self.assertEqual("".join(texts), "Thinking... \nDone.")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["name"], "get_weather")
        self.assertEqual(calls[0]["arguments"], {"city": "Osaka"})

    def test_partial_open_tag_is_held_back(self):
        p = shim.IncrementalToolCallParser()
        deltas = p.feed("abc" + shim.TOOL_CALL_OPEN[:8])
        self.assertEqual("".join(v for k, v in deltas if k == "text"), "abc")
        rest = shim.TOOL_CALL_OPEN[8:]
        body = shim._FN_OPEN + "=" + "g" + shim._GT
        deltas2 = p.feed(rest + "\n" + body + shim.TOOL_CALL_CLOSE)
        self.assertTrue(any(k == "tool_call" for k, _ in deltas2))

    def test_schemas_from_request(self):
        schemas = shim._schemas_from_request(tools_body())
        self.assertEqual(schemas, {"get_weather": {"city": {"type": "string"}}})


class TestTransformJson(unittest.TestCase):
    """_transform_json is exercised as an unbound method (no socket needed)."""

    def _resp(self, content, finish="stop"):
        message = {"role": "assistant", "content": content, "tool_calls": []}
        choice = {"index": 0, "finish_reason": finish, "message": message}
        return json.dumps({
            "id": "x", "object": "chat.completion", "model": "m",
            "choices": [choice],
        }).encode()

    def test_rewrites_native_calls(self):
        req = json.dumps(tools_body())
        content = "Sure. " + native_call("get_weather", city="Tokyo")
        out = json.loads(shim.ShimHandler._transform_json(
            None, self._resp(content), req.encode()))
        choice = out["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual(choice["message"]["content"], "Sure. ")
        calls = choice["message"]["tool_calls"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "get_weather")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]),
                         {"city": "Tokyo"})

    def test_passthrough_when_no_native_calls(self):
        payload = self._resp("Just text.")
        out = shim.ShimHandler._transform_json(None, payload, b"{}")
        self.assertEqual(out, payload)


class TestProxyIntegration(unittest.TestCase):
    """End-to-end: fake upstream -> shim -> client, for JSON and SSE."""

    @classmethod
    def setUpClass(cls):
        cls.content = ("Let me check. "
                       + native_call("get_weather", city="Tokyo") + "\nDone.")

        class FakeUpstream(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_POST(self):
                length = int(self.headers.get("content-length") or 0)
                self.rfile.read(length)
                accept = self.headers.get("accept") or ""
                if "text/event-stream" in accept:
                    self._sse()
                else:
                    self._json()

            def _json(self):
                message = {"role": "assistant",
                           "content": TestProxyIntegration.content,
                           "tool_calls": []}
                choice = {"index": 0, "finish_reason": "stop", "message": message}
                payload = json.dumps({
                    "id": "x", "object": "chat.completion", "model": "m",
                    "choices": [choice],
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def _sse(self):
                gt = shim._GT
                po = shim._PARAM_OPEN
                pc = shim._PARAM_CLOSE
                chunks = [
                    {"role": "assistant", "content": "Let me "},
                    {"content": "check. "},
                    {"content": shim.TOOL_CALL_OPEN + "\n" + shim._FN_OPEN + "="},
                    {"content": "get_weather"},
                    {"content": gt + "\n" + po + "=city" + gt + "\nTok"},
                    {"content": "yo\n" + pc + "\n" + shim.TOOL_CALL_CLOSE},
                    {"content": "\nDone."},
                ]
                body = b""
                for i, delta in enumerate(chunks):
                    finish = "stop" if i == len(chunks) - 1 else None
                    choice = {"index": 0, "delta": delta}
                    if finish:
                        choice["finish_reason"] = finish
                    body += b"data: " + json.dumps(
                        {"choices": [choice]}).encode() + b"\n\n"
                body += b"data: [DONE]\n\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        cls.upstream = ThreadingHTTPServer(("127.0.0.1", 0), FakeUpstream)
        threading.Thread(target=cls.upstream.serve_forever, daemon=True).start()

        cls.shim = ThreadingHTTPServer(("127.0.0.1", 0), shim.ShimHandler)
        shim.ShimHandler.upstream = "http://127.0.0.1:%d" % cls.upstream.server_address[1]
        threading.Thread(target=cls.shim.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.shim.shutdown()
        cls.upstream.shutdown()

    def _post(self, payload, accept=None):
        url = "http://127.0.0.1:%d/v1/chat/completions" % self.shim.server_address[1]
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        if accept:
            req.add_header("Accept", accept)
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.read()

    def test_non_streaming(self):
        payload = tools_body()
        payload["model"] = "m"
        payload["messages"] = [{"role": "user", "content": "hi"}]
        status, body = self._post(payload)
        self.assertEqual(status, 200)
        data = json.loads(body)
        choice = data["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual(choice["message"]["content"], "Let me check. \nDone.")
        calls = choice["message"]["tool_calls"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "get_weather")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]),
                         {"city": "Tokyo"})

    def test_streaming(self):
        payload = {"model": "m", "stream": True,
                   "messages": [{"role": "user", "content": "hi"}]}
        status, body = self._post(payload, accept="text/event-stream")
        self.assertEqual(status, 200)
        text = body.decode()
        self.assertIn("data: [DONE]", text)
        events = []
        for line in text.splitlines():
            if line.startswith("data: ") and line.strip() != "data: [DONE]":
                events.append(json.loads(line[6:]))
        full_text = "".join(
            c["delta"].get("content", "")
            for e in events for c in e.get("choices", [])
            if isinstance(c.get("delta"), dict) and c["delta"].get("content"))
        tool_calls = [tc for e in events for c in e.get("choices", [])
                      if isinstance(c.get("delta"), dict)
                      for tc in c["delta"].get("tool_calls", [])]
        self.assertEqual(full_text, "Let me check. \nDone.")
        self.assertEqual(len(tool_calls), 1)
        self.assertEqual(tool_calls[0]["function"]["name"], "get_weather")
        self.assertEqual(json.loads(tool_calls[0]["function"]["arguments"]),
                         {"city": "Tokyo"})
        finishes = [c["finish_reason"] for e in events for c in e.get("choices", [])
                    if c.get("finish_reason")]
        self.assertIn("tool_calls", finishes)
        self.assertNotIn(shim.TOOL_CALL_OPEN, full_text)


if __name__ == "__main__":
    unittest.main()
