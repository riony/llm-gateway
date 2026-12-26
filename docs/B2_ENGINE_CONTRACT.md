# B2.0 engine contract: request ids, priority, cancellation, completion

Status: reviewed 2026-10-22 (independent verification of c31099e passed; raw and committed
results match); owner decisions in section 5. Source facts verified in the deployed images; the matrix in
section 3 is MEASURED by probe job 91493 (`scripts/probes/b2_contract`, node07, 18:03-18:28 SGT,
four arms, every driver rc=0, key in outputs 0, registry entries 0, no leftovers). This record is
the B2.0 gate in an internal plan: a supported/unsupported
matrix and an implementable no-bypass path. It authorizes nothing.

## 1. Scope

| tier | image | engine | live job (10-22) |
|---|---|---|---|
| large (`glm-5.3`) | `sglang_v0518.sif` | SGLang 0.5.18 | 89207 on node21 |
| medium (`deepseek-v4.1-flash-1017-vllm`) | `vllm-v0.31.0.sif` | vLLM 0.31.0, scheduler fcfs | 91073 on node20 |
| small (`qwen3.8-27b-fp8`) | `sglang-qwen38.sif` | SGLang 0.0.0+qwen38.20260812 | 88963 on node01 |

Generation routes the gateway exposes (fixed routes in `main.py`, no catch-all):
`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`, plus
`/v1/embeddings` and `/v1/messages/count_tokens`. Native engine routes (`/generate`,
`/abort_request`) are not reachable through the gateway.

## 2. Source facts (read in the images, 2026-10-22)

### vLLM 0.31 (medium)

- `priority` is a body field on chat, completions and responses. Header `X-Vllm-Priority`, when it
  parses as an int, overrides the body (`entrypoints/generate/base/serving.py` `_get_priority`).
- The V1 engine has no priority validation: under fcfs any value is accepted and ignored. The
  "will raise an error" text survives only in the field descriptions.
- Order: LOWER value first (`v1/request.py` `Request.__lt__`, min-heap in `PriorityRequestQueue`).
  Running requests are preempted only when KV blocks run out, evicting
  `max(priority, arrival)`; no preemption on arrival.
- Request id: header `X-Request-Id` overrides the body `request_id`
  (`serve/engine/serving.py` `_base_request_id`).
- No public abort route: chat and completions are cancelled by client disconnect
  (`with_cancellation`); `/abort_requests` exists only in dev/RLHF and scale-out routers;
  `/v1/responses/{id}/cancel` targets background responses.
- `anthropic/serving.py` handles neither priority nor request ids itself (converts to chat).

### SGLang 0.5.18 (large) and qwen38 (small)

- Body `rid` and `priority` on chat, completions, embeddings (`Optional`, None = the server's
  `--default-priority-value`); responses has `request_id` and `priority` with **default 0**, not
  None; the Anthropic request model has neither.
- Header overrides (`x-override-rid`, `x-override-priority`, ...) need
  `SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES=1` (keyed workers set it). 0.5.18 applies them in
  `serving_chat` (chat, and messages through its conversion) and `http_server`; **qwen38 applies
  them only in `http_server`'s native route**, not on chat or messages.
- Order: higher value first (`schedule_low_priority_values_first=False`); a running request is
  preempted by an arrival more than `--priority-scheduling-preemption-threshold` higher.
- `/abort_request` matches by PREFIX and returns 200 with no confirmation, also for unknown ids.
- `/v1/responses` DROPS priority on every generation: `create_responses` passes
  `priority=request.priority` to `_generate_with_builtin_tools` (serving_responses.py:464-471),
  which only computes `orig_priority` and never puts it into a `GenerateReqInput`; the
  `GenerateReqInput` built at line 430 has no priority. (An earlier reading in this session
  attributed line 471 to that `GenerateReqInput`; the probe and the call structure show it is not.)

### Gateway (v0.6.3)

- `proxy._upstream_headers` is a blocklist: hop headers, `x-override-*`, and client credentials
  for keyed workers. Client `X-Vllm-Priority` and `X-Request-Id` reach vLLM; body `rid`,
  `request_id` and `priority` reach every engine.
- `priority.py` injects only for `backend_name == "sglang"` and only on `PRIORITY_PATHS`
  (chat, completions, embeddings, responses); never on `/v1/messages`. Its responses injection
  has no effect on either SGLang image (3.1).

## 3. Measured matrix (job 91493)

Every arm: `gemma-3-4b-it` in the tier's exact image, launched by the production code (keyed,
SGLang with the gateway's enforce flags: threshold 50, default 20), ONE running slot. Per-arm
summaries: `docs/validation/b2-engine-contract.json`; full results on the head:
`<gateway-checkout>/logs/probes/b2-contract/run-91493/*/results.json`.

### 3.1 Priority: which carrier orders the queue, and which way

Two queued rounds per cell (A=0 then B=30; A=30 then B=0) behind a running blocker.

| route / carrier | large 0.5.18 | small qwen38 | medium vLLM fcfs (as deployed) | vLLM `--scheduling-policy priority` |
|---|---|---|---|---|
| chat, body `priority` | higher first | higher first | ignored | LOWER first |
| chat, header (`x-override-priority` / `X-Vllm-Priority`) | higher first | ignored | ignored | lower first |
| completions, body | higher first | higher first | ignored | lower first |
| completions, header | ignored | ignored | ignored | lower first |
| responses, body | **ignored** | **ignored** | ignored | lower first |
| responses, header | ignored | ignored | ignored | lower first |
| messages, body (no such field) | ignored | ignored | ignored | ignored |
| messages, header | higher first | **ignored** | ignored | lower first |
| chat with an image, body | higher first | higher first | ignored | lower first |

- Requests without a priority land at the same rank on every route (responses, messages,
  completions each queued FIFO against chat); equal values are FIFO. On SGLang that rank is
  `--default-priority-value` (20).
- Preemption (arrival during a running request, body priority on chat): SGLang preempts an arrival
  80 above the running request (100 vs 20) and not one 40 above (60): threshold 50 holds on both
  images. vLLM preempts on arrival in neither direction (-100, 100).
- Malformed values: non-integer body priority (string, 2.5) -> 400 on every arm; 10^12 and -5 are
  ACCEPTED everywhere. Non-integer header: 400 where the header is applied (large chat); otherwise
  ignored (small) or fallen back to the body (vLLM).

### 3.2 Request ids: which carrier the engine uses

"echoed" = the id appears in the response id; "honoured" = abort by that id stops the request.

| route | large 0.5.18 | small qwen38 | vLLM (both arms) |
|---|---|---|---|
| chat | header `x-override-rid` and body `rid` (header wins) | body `rid` only (header ignored) | header `X-Request-Id` and body `request_id` (header wins) |
| completions | body `rid` (header ignored) | body `rid` | header and body |
| responses | body `request_id` | body `request_id` | body `request_id` (header ignored) |
| messages | header: honoured (abort works), not echoed | **none** (header ignored, no body field) | header `X-Request-Id` (body ignored) |

- Duplicate in-flight id: SGLang rejects the second request (400 "Duplicate request ID
  detected"); vLLM serves both under the same response id.

### 3.3 Cancellation and completion evidence

Seconds from the client's close/abort to the queued request's first token (one running slot, so
that start is the engine releasing the request); blocker had ~6.8 s (stream) / ~5.6 s
(non-stream) left.

| event | large 0.5.18 | small qwen38 | vLLM fcfs | vLLM priority |
|---|---|---|---|---|
| client closes a STREAM | **6.8 s: ran to the end** | 0.05 s | 0.03 s | 0.03 s |
| client closes a NON-stream request | 1.6 s | 1.6 s | 0.03 s | 0.02 s |
| `/abort_request` by id, chat | 0.05 s, stream ends `abort` | 0.05 s, `abort` | no abort route (404) | 404 |
| `/abort_request` by id, messages | 0.05 s, stream ends **`end_turn`** | not possible (no carrier) | 404 | 404 |
| abort `X` while `X`+"z" is queued | both aborted (prefix) | both aborted (prefix) | - | - |

- Large's stream-disconnect result is ONE observation and differs from small; repeat it before
  relying on either answer. Design below assumes disconnect never proves an engine stop.
- SGLang 0.5.18 maps an aborted Anthropic stream to `end_turn` (log: "Unmapped streaming
  finish_reason 'abort'; defaulting to end_turn"): a terminal event, but not a truthful finish.
- Normal completion, every route x stream/non-stream x arm: a finish reason, the format's done
  marker (`[DONE]`, `response.completed`, `message_stop`, or the whole JSON) and usage were present.
  Running/waiting gauges returned to 0/0 after every cancellation round.

### 3.4 Inventory

`/v1/messages/count_tokens` 200 everywhere (generates nothing). `/v1/embeddings` on these
generation models: 400 (SGLang) / 404 (vLLM). Image chat and image messages: 200 on every arm.
`n=2` at temperature 0: SGLang 200 (two generations under one request), vLLM 400 ("n must be 1
when using greedy sampling"). `ignore_eos` accepted on messages everywhere. GET `/health` without
key: vLLM 200; SGLang 503 on the first call after readiness (one sample, likely warm-up; not B2).

## 4. No-bypass path for B2.1/B2.2

1. **The gateway owns every control input.** On every generation request to a managed worker:
   remove client headers `x-override-*` (done), `x-vllm-*` and `x-request-id` (both reach vLLM
   today), and remove or overwrite body `priority`, `rid` and `request_id`; then set the gateway's
   own values through the carriers in 3.1/3.2 only. Engines accept any integer (10^12, negatives),
   so a client value must never pass through.
2. **Priority carriers per tier** (gateway score s; SGLang higher-first, vLLM lower-first, so vLLM
   gets a mapped value such as -s):
   - large: body on chat/completions, `x-override-priority` header on messages. Responses: no
     carrier -> runs at the default (20).
   - small: body on chat/completions. Messages and responses: no carrier -> default (20).
   - medium: nothing has effect while it runs fcfs. With `--scheduling-policy priority` (a
     make-before-break replacement through the gate, config digest change -> manual sign-off):
     body on chat/completions/responses, `X-Vllm-Priority` header on messages. No arrival
     preemption: permanent-priority preemption exists on SGLang only.
3. **Consequence for the scheme** (scheme base 10 < default 20): a route with no carrier gives a
   scheme request the DEFAULT, i.e. above its intended rank. So for scheme accounts, before
   dispatch, refuse: responses on large and small; messages on small; everything on medium
   until it runs priority scheduling, unless the owner accepts FIFO there. Legacy tenants keep
   today's behaviour. An engine patch or image update can reopen a route later; each needs a
   re-run of this probe.
4. **Request ids**: gateway-generated, random and FIXED-LENGTH (abort matches by prefix; equal
   length makes a prefix collision impossible), a new id per upstream attempt (SGLang rejects a
   duplicate in flight). Carriers per 3.2; small messages have none, so its only cancellation is
   disconnect.
5. **Slot release** (unchanged plan, now with evidence):
   - Release on the upstream's terminal event: finish + done marker (+ usage) for normal
     completion; `abort` (or SGLang 0.5.18 messages `end_turn` after a gateway abort) for a
     cancellation. Record the finish as cancelled when the gateway issued the abort, not as
     natural completion.
   - A user disconnect is not engine evidence (large ran 6.8 s on). Keep the upstream connection,
     abort by id where a carrier exists, and release on the upstream terminal event. If the
     upstream connection itself is lost without a terminal event, the slot stays held (uncertain).
   - Gauges corroborate an idle worker but are aggregates, never per-request proof.
6. **Fan-out**: `n` > 1 multiplies engine work under one slot (SGLang serves n=2 even greedy);
   refuse `n`/`best_of` > 1 for the scheme. Legacy behaviour unchanged.
7. **Not covered by this probe**: the production models' EAGLE/MTP speculative decoding and HiCache
   (large) under priority and preemption; tool/reasoning parsers; multi-GPU TP; a repeat of the
   large stream-disconnect round. The first production-model priority pilot (activation step 4 of
   the plan) must cover them.

## 5. Owner decisions (2026-10-22)

1. **Scheme route policy: APPROVED.** For free-scheme accounts only, refused with 400 before
   dispatch: `n` > 1, `best_of` > 1 or beam search (`use_beam_search`); `/v1/messages` on small;
   `/v1/responses` on small and large. Legacy tenants unchanged. A route reopens only after an
   engine patch or image update AND a re-run of this probe.
2. **Medium: closed to the scheme** until it runs `--scheduling-policy priority`, which needs a
   separately approved make-before-break replacement through the verification gate (config digest
   change -> manual sign-off). Not FIFO-open in the meantime.
3. **B2.1 build approved, shipped disabled** (account-wide concurrency slots, section 3 B2.1 of
   the plan). Activation, releases and the priority pilot remain separate approvals.
