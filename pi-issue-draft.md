# Bug: assistant replies truncated mid-stream when model output contains tool-tag-like sequences (Qwen4 via Hugging Face provider)

## Environment

- pi 1.10.0 (managed install), macOS
- Provider: built-in `huggingface` (HF_TOKEN set)
- Model: `Qwen/Qwen4-35B-A3B`
- Reasoning level: high
- Session: 2026-12-12, ~26 assistant text events observed

## Summary

When the model's output contains angle-bracket tool-tag-like sequences
(Qwen4's native tool-call protocol uses tags that look like
open-tag / function-tag / parameter-tag / close-tag markup), the affected
segment is dropped from the assistant message and generation appears to end
at that point. The truncation is recorded in pi's own session JSONL, so it
happens before session persistence — i.e. between the provider response and
pi's recording of it.

## Evidence (from session JSONL, written by pi itself)

1. Assistant text event #145 (1435 chars) ends mid-sentence:

       ...my own tool calls and file writes have been getting mangled
       in transit** — literal `

   The message was cut exactly where a backtick-quoted tag-like token was
   being written. The session event's stop reason is `toolUse`.

2. The same session shows repeated tool-call failures consistent with
   tag-like content being misparsed as tool calls:

       Tool {function-name} not found
       Tool name not found
       Tool get_weather not found

   (`{function-name}` is the literal placeholder from Qwen4's chat template
   tool instructions.)

3. File-write tool calls in the same session were truncated exactly at
   occurrences of angle-bracket tag literals in the written content;
   reconstructing those literals from character codes (chr) worked around
   it, confirming the trigger is the literal tag text, not the surrounding
   content.

4. User-visible symptom reported independently: "each of the recent
   responses was truncated with a single quote... as if you were trying to
   show me something but that something chopped output." The last displayed
   line was reasoning content cut at a backtick boundary.

## Hypothesis

Qwen4's serving-side (or pi's provider-side) tool-call response parser
treats tag-like sequences in the assistant text as tool invocations: the
matched segment is consumed/converted, the text stream is cut at that
point, and the event is flagged as tool use. For models whose tool protocol
is tag-based (Qwen4), any prose that quotes or discusses those tags gets
eaten.

## Expected behavior

Tag-like text inside normal assistant prose should remain literal text.
Only well-formed, intended tool invocations should be parsed as tool calls.

## Actual behavior

Prose segments containing tag-like sequences are truncated; the remainder
of the message is lost; stop reason may be reported as tool use.

## Suggested investigation points

- How the `huggingface` provider parses streamed completions for models
  with tag-based tool protocols (Qwen4 ships a dedicated response parser /
  SGLang detector upstream; pi may be applying something similar, or the
  HF endpoint may be).
- Whether a stop sequence or parser boundary aligns with the tag open
  delimiter.
- A regression test: assistant content containing a backtick-quoted
  tag-like token (e.g. the literal placeholder token from Qwen4's template)
  should round-trip intact.

## Workaround in use

Avoid emitting literal tag sequences in prose (describe them in words, or
build them from character codes in generated code).

---

## Secondary observation (local route, needs pi-side confirmation)

Separate from the HF-provider truncation above: when pi (v1.10.0) is pointed
at a local OpenAI-compatible endpoint (LiteLLM -> shim -> LM Studio, model
Qwen4-35B-A3B MLX) and the model ends its turn with a well-formed tool call,
pi appears to render the response as truncated ("Response was truncated
before completion") instead of executing the tool call and continuing the
loop.

Repro evidence (curl, same request shape pi sends):

- Request: streaming chat completion with tools defined; prompt asks the
  model to show an example of its tool-call format.
- Chain response: HTTP 200, 152 SSE events, terminated with `data: [DONE]`,
  content delta ("Here's a quick demonstration...") followed by a proper
  tool_call delta (function `bash`, arguments a JSON string), and a final
  chunk with finish_reason "tool_calls". No raw protocol tags leaked into
  content.
- Observed pi behavior: the session displayed the reasoning block and then
  reported the response as truncated before completion; the tool call was
  not visibly executed (to be confirmed by the reporter).

Question for maintainers: does pi's openai-completions adapter treat a
streamed response ending in finish_reason "tool_calls" (tool_calls delivered
as deltas rather than a single non-streaming message) as an incomplete
generation? If so, that would explain the truncation display for any
provider whose runtime converts native tool syntax into OpenAI tool_calls
mid-stream.

---

## Update: local route isolated to pi's continuation handling (decisive evidence)

Live re-test (pi -> LiteLLM -> shim -> LM Studio, Qwen4-35B-A3B MLX,
streaming), with server-side logs on every hop:

**Iteration 1** (2 messages): model replied with prose plus four
native-format tool calls. The chain converted them to OpenAI tool_calls and
pi EXECUTED ALL FOUR (read, bash, edit, write; results returned to the
model). Tool calling via the local route works end to end.

**Iteration 2** (7 messages, after the tool results): model replied with a
wrap-up plus the same four calls repeated. Evidence:

- LM Studio: "Finished streaming response" (generation completed)
- Shim: HTTP 200, zero errors, stream completed
- Curl repro of the same request shape through the identical chain:
  360 SSE events, content deltas + 4 tool_call deltas, finish_reason
  "tool_calls", terminal [DONE] present -- a complete, spec-compliant stream
- pi: displayed "Thinking..." then "Response was truncated before
  completion" -- no wrap-up content shown, no tools executed, no third
  request sent (server logs confirm exactly 2 chat-completion requests)

**Conclusion:** the chain delivers well-formed responses in both iterations.
pi executes streamed tool calls on the first iteration but reports
truncation on a continuation iteration that ends the same way. This narrows
the secondary observation to pi's handling of continuation responses whose
stream ends in tool_call deltas + finish_reason "tool_calls".

Side note for reproducers: this model demonstrates "format examples" by
emitting real tool calls, and fenced examples get converted because the
parser does not model markdown fences -- so this prompt shape can loop by
design. A words-only prompt ("describe your format without calling tools")
avoids the loop.
