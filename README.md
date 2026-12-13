# Qwen4 Tool-Call Shim

An OpenAI-compatible proxy that fixes tool calling for Qwen4 models served
through LM Studio's MLX runtime. Stdlib-only Python 3, no dependencies.

## Do you need this shim?

Maybe not. **Ollama parses Qwen4 tool calls natively** — verified
2026-12-12 on Ollama v0.40.22 (`ollama pull qwen4:35b-a3b`): both the
native and OpenAI-compatible APIs return structured `tool_calls`, streaming
included, with schema-based type coercion. This shim is for LM Studio MLX
and other runtimes that lack a Qwen4 parser.

## The problem

Qwen4 emits tool calls in a native pseudo-XML protocol: an open tag, a
function tag whose attribute-style value carries the function name, one
parameter tag per argument with the value on the line below it, then close
tags. This format is deliberately **not JSON and not valid XML** (it is
defined by Qwen's chat template and encoding_qwen4.py), so XML validators
reject it -- that is expected, not corruption.

Hugging Face / Qwen Cloud work because their serving stacks ship a Qwen4
tool parser that converts this native format into OpenAI-style JSON
tool_calls. LM Studio's MLX runtime does not parse it, so the raw tags leak
into the response content and tool_calls stays empty.

## The fix

The shim sits between your client (or LiteLLM) and LM Studio, forwards
requests upstream unchanged, and rewrites responses:

- non-streaming: content is split into text + tool_calls; finish_reason
  becomes "tool_calls" when calls are found
- streaming: SSE chunks are transformed incrementally; plain text is
  forwarded as content deltas, complete tool calls are emitted as tool_call
  deltas with JSON-serialized arguments

## Run

    python3 ~/qwen4-tool-shim/shim.py             # 127.0.0.1:1235 -> localhost:1234
    python3 ~/qwen4-tool-shim/shim.py --verbose   # with request logging

Options (or env vars): --port / SHIM_PORT, --upstream / SHIM_UPSTREAM,
--timeout / SHIM_TIMEOUT.

Currently running: pid in shim.pid, logs in shim.log. The shim does NOT
survive a reboot -- relaunch it after restarts, or install a launchd agent.

## Wiring

- NOTE (2026-12-12): John's LiteLLM gateway now serves Qwen4 through
  Ollama (`openai/qwen4:35b-a3b` at `http://host.docker.internal:11434/v1`)
  — native tool parsing, no shim in the request path. The shim below
  remains the fix for LM Studio MLX and other runtimes without a Qwen4
  parser. Gateway rollbacks: `config.yaml.bak-pre-ollama`,
  `config.yaml.bak-pre-shim`.
- LiteLLM caveat: route Ollama models through LiteLLM's `openai/` provider
  against its `/v1` endpoint. LiteLLM's native `ollama/` provider drops
  parallel tool calls (BerriAI/litellm#31911) — reproduced 4/4 on
  2026-12-12; the provider switch fixed it (suite: 5/5 PASS).
- To route a model through the shim instead: set its api_base to
  `http://host.docker.internal:1235/v1` and restart the litellm container.
- Other clients (LM Studio MLX route): point at `http://localhost:1235/v1`
  instead of `http://localhost:1234/v1`.
- After editing config.yaml: `docker restart litellm-gateway-litellm-1`.

## Tests

    cd ~/qwen4-tool-shim && python3 -m unittest discover -s tests -v

17 tests: parser units (single/multi calls, multiline values, schema-based
type coercion, truncation, char-by-char streaming equivalence, partial-tag
holdback), response rewriting, and an end-to-end proxy test against a fake
upstream for both JSON and SSE.

## Behavior details

- Parameter values: the protocol wraps each value in newlines; the shim
  removes exactly one wrapper newline per side and preserves the value's own
  whitespace (including multi-line code).
- Type coercion: when the request includes matching tool schemas, values are
  converted per schema type (integer/number/boolean/array/object), mirroring
  Qwen's official parser; failures -- or no schema -- keep strings
  (e.g. "75001" stays a string).
- Truncated or malformed calls (e.g. max_tokens cut mid-call) are emitted as
  plain text rather than dropped; a call that never closes is dumped after
  64 KiB of buffered text.
- finish_reason is upgraded to "tool_calls" when calls are converted.
- Known limitation: a parameter value containing the literal parameter-close
  tag sequence ends the value early (non-greedy parse); rare in practice.
