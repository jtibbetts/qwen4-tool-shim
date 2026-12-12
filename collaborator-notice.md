# Qwen4-35B-A3B — tool-call advisory for local (Mac) deployments

**TL;DR:** the model's native tool-call format is pseudo-XML (by design —
not JSON, not valid XML). Any runtime lacking a Qwen4-specific parser fails
silently on tool calls while normal chat looks fine. Check yours before
building on it.

## The format (60-second version)

Qwen4 emits tool calls as angle-bracket markup: an open tag, a function tag
carrying the name as an attribute-style value, one parameter tag per
argument with the value on the next line, then a close tag. Defined by the
repo's chat template and encoding_qwen4.py. An XML validator rejects it —
expected, not corruption. Converting to OpenAI-style JSON tool_calls
requires a Qwen4-aware parser.

## What breaks on Macs

- **LM Studio (MLX; 0.4.29 as of Dec 2026):** the MLX runtime does not
  parse tool calls. Symptom: raw tags leak into response `content`,
  `tool_calls` stays empty. Easy to miss — plain chat works.
- **llama.cpp / GGUF:** (1) split quant repos (e.g. Unsloth UD) — verify
  every shard downloaded before trusting the model; an incomplete set will
  not load. (2) you need a llama.cpp build with a Qwen4 tool parser, or you
  get the same leak symptom as LM Studio.
- **HF-hosted via client apps:** parsing is server-side and works, but a
  client bug was observed (pi + huggingface provider): tag-like sequences
  in output get eaten mid-stream → truncated replies, phantom "Tool X not
  found" calls. Keep prompts away from literal tag-like content.

## 60-second check

Send one chat completion with a single tool definition and a prompt that
should trigger it. Healthy = JSON `tool_calls` + `finish_reason:
"tool_calls"`. Broken = angle-bracket tags in `content`.

## Fixes (pick one)

1. **Conversion shim** (running here in production): single-file,
   stdlib-only Python proxy, no dependencies, OpenAI-compatible; rewrites
   native calls to JSON tool_calls, streaming + non-streaming, schema-based
   type coercion (integer/number/boolean/array/object; strings stay strings
   without a schema). Repo: https://github.com/jtibbetts/qwen4-tool-shim — clone it and run
   `python3 shim.py` (stdlib only); tests: `python3 -m unittest discover
   -s tests` (17 tests).
2. **transformers directly:** the official response parser —
   `parse_response(text, prefix=..., tools=schemas)` for typed arguments.
   SGLang: the bundled `qwen4_detector.py`.
3. **Cloud:** HF / Qwen Cloud endpoints have parsing built in.

## If you write your own parser

Trim exactly one wrapper newline per side of each parameter value (preserve
interior whitespace — multi-line code). Coerce types per the tool schema.
Treat truncated/unclosed calls as plain text rather than dropping them.

**Verified 2026-12-12:** shim route works end-to-end (streaming SSE +
non-streaming, four parallel tool calls executed by the client, type
coercion). LM Studio native tool calls: broken. pi continuation bug:
documented, ready to file upstream.
