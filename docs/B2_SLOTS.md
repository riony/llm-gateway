# B2.1 account-wide concurrency slots

Status: v0.6.4 release candidate, shipped SWITCHED OFF (owner approved the build 2026-10-22;
review passed at 36ddcc3 after two rounds: ef032d4 five findings, 9e1f47d one). Activation
waits for B2.2. Source of the rules: an internal plan (B2.1) and `docs/B2_ENGINE_CONTRACT.md` (measured engine behaviour, owner decisions).

## 1. Contract

- Free-scheme accounts only (`AuthCtx.scheme`). Legacy tenants, course-101 and every non-scheme
  path are unchanged.
- At most ONE outstanding generation request per `(account_id, canonical model)`, where the
  canonical model is the served name after alias resolution (`spec.served_name`). It holds
  across tokens, aliases, API formats, workers and both gateways.
- A second request gets **429** with `Retry-After` (a hint, not a promise). If the store cannot
  answer, **503**: no local or replica fallback, scheme traffic fails closed.
- Slot-taking routes: `POST /v1/chat/completions`, `/v1/completions`, `/v1/responses`,
  `/v1/messages`, `/v1/embeddings`. Never: `/v1/messages/count_tokens`, `/v1/models`, status,
  portal and other read-only routes.
- `[scheme] concurrency = "off" | "enforce"`; absent or `"off"`: no store access, no behaviour
  change. A malformed tunable under `"enforce"` falls back to its default and is reported
  (log, `/health` `config_problems`); any other mode value is `invalid`, and scheme generation
  requests then fail closed (503). A typo never removes the limit. Activation is a separate
  approval.

## 2. Store (schema v12, additive)

`scheme_slots`, primary key `(account_id, model)`: `request_id` (gateway-generated, 32 hex,
fixed length), `generation` (from sequence `scheme_slot_generation`, never reused), `holder`
(gateway instance `host.pid.nonce`), `state` (`reserved` | `dispatched` | `uncertain`),
`route`, `worker` (job id, set at dispatch), `acquired_at`, `dispatched_at`, `renewed_at`,
`uncertain_reason`.

`scheme_slot_events`: append-only record of the transitions that are NOT the normal
acquire/dispatch/release (uncertain, automatic release, operator release, fenced writes), with
actor and reason. No prompt, response or token content is ever stored.

## 3. State machine

| from | to | when | who |
|---|---|---|---|
| none | reserved | `INSERT ... ON CONFLICT DO NOTHING` before any boot or wait; conflict = 429 | request |
| reserved | dispatched | write-ahead, immediately BEFORE the upstream send (CAS holder + generation). If the mark fails the request is not sent: 503, slot released | holder |
| reserved | none | never dispatched: refusal, boot failure or timeout, route-only refusal, connection refused | holder |
| dispatched | none | the holder read the engine's TERMINAL EVIDENCE: on an SSE stream `data: [DONE]`, a Responses `response.completed`/`response.incomplete` or an Anthropic `message_stop`; otherwise a body that is one complete JSON document (an error answer included). A clean HTTP end without it is not evidence | holder |
| dispatched | none | the client left: the holder keeps reading the upstream to its end (drain), after a best-effort abort where the engine has an id carrier, and releases on the same terminal evidence | holder |
| dispatched | uncertain | the holder lost the upstream before the engine's terminal evidence (read error, timeout, shutdown with the request still running), or the response ended without it (an `error` event included). A read error AFTER that evidence still releases: the engine finished; the client and the accounting still see the failure | holder |
| reserved | none | holder dead (no renewal for `holder_dead_seconds`, database time): provably never dispatched, because dispatch is write-ahead | any gateway |
| dispatched | uncertain | holder dead | any gateway |
| uncertain | none | evidence that execution ended: the worker's PBS job is confirmed finished (the replacement reaper's check) | any gateway |
| any | none | operator release: audited, fenced by the generation AND the state shown and confirmed (a slot that changes state during the prompt is not released; the operator re-runs and confirms afresh); without evidence it is recorded as overriding the one-request guarantee | operator CLI |

A timeout, a TCP close, a client disconnect, a gateway shutdown, an abort that returned 200 or
an expired heartbeat never releases a dispatched slot by itself (contract section 3.3: the
large-tier engine kept generating 6.8 s after a stream close).

## 3a. Priority charge of a crashed request (schema v13, owner decision 2026-10-23)

Release candidate v0.7.0 (the internal v0.7.0 release notes); inactive while slots are off.

B4 found that a request in flight when its gateway died was never charged: the dead gateway
recorded neither usage nor an estimate. Now:

- At acquire the slot row carries numbers only, never content: the gateway's request id (the
  ledger's `usage.request_id`), the caller's group, the prompt estimate (body bytes / 4 without
  inline media), the requested `max_tokens`, and the charge computed from them by
  `priority.crash_charge`: prompt estimate + the in-flight charge (20,000 weighted tokens),
  capped at 4 x `max_tokens` when the request set one. The surviving gateway cannot know the
  output; this is the policy's own stand-in for a request of unknown cost.
- Freeing a `dispatched` or `uncertain` slot on evidence or by an operator writes that charge as
  ONE `priority_estimates` row in the same transaction: `('slot', generation)`, quality
  `slot_release`, the request id, dated at dispatch. Only the transaction whose delete found the
  row can write it, and the unique key stops a retry. A reservation is never charged (dead-holder
  cleanup, operator release), nor is the holder's own release (its gateway records the request).
- Scorers count at most one record per request id: reported usage replaces any estimate of the
  same request (a stalled holder finishing after an operator release), and of two estimates
  (the holder's own partial one, the release's) the larger counts, the earlier on a tie, in any arrival order. Both
  gateways read the charge through the shared history; `/health` priority accounting shows
  `slot_release_estimates` and `slot_release_tokens`. Scheduling priority only: never in usage
  reports or billing. The release rules above are unchanged.

## 4. Fencing and liveness

- Every update and delete is a compare-and-set on `(account_id, model, generation, holder)`
  (release, dispatch, renew) or on `(account_id, model, generation, state)` (reconciler,
  operator). A stale holder can neither release nor mark the next holder's slot.
- Each gateway renews, every `renew_seconds` (30), only the rows of requests it still owns (by
  request id); a row is dead after `holder_dead_seconds` (120) without renewal. Database time
  only. Liveness decides only reserved-vs-uncertain, never the release of a dispatched slot.
- An acquire whose reply is lost (store error or timeout after the insert may have committed)
  is recorded by its request id and removed by the service loop; it was never dispatched. If
  that cleanup cannot run, the row is not renewed and ages out as a dead reservation.
- Settlement has one owner. When the proxy moves a cancelled send to a background task
  (`hand_off`), only that task settles the slot; the request handler leaves it alone.
- A release the store could not take (outage) is retried by the renew loop until it lands; the
  slot stays held meanwhile (the account sees 429, the conservative side).

## 5. Request ids and abort

The slot's `request_id` goes upstream only through a carrier the engine honours
(`B2_ENGINE_CONTRACT.md` 3.2): SGLang body `rid` on chat and completions, `x-override-rid` on
messages (keyed workers). On a client disconnect the gateway posts `/abort_request {rid}` to
that worker (best effort, no confirmation expected) and keeps draining until the engine's
terminal event. vLLM (medium, closed to the scheme) gets no id and no abort in B2.1; a drain
still works there. Ids are fixed length so a prefix-matching abort cannot hit another request.

## 6. Failure handling

| event | effect |
|---|---|
| store unreachable at acquire | 503 (scheme only) |
| store unreachable at the dispatch mark | 503, request not sent, release retried |
| store unreachable at release | retried by the renew loop; slot held meanwhile |
| gateway SIGTERM (handover) | in-flight requests finish within the 330 s drain, normal release; drains of clients that already left get up to 30 s more; anything still running after that is marked uncertain (`gateway_shutdown`) |
| gateway crash | reserved rows auto-released after 120 s; dispatched rows become uncertain |
| worker job ends | uncertain rows on that job are released (PBS-confirmed) |

## 7. Activation order

B2.1 is not activated before B2.2. The request-id carrier assumes `n` = 1, and the scheme route
policy approved on 2026-10-22 (`B2_ENGINE_CONTRACT.md` section 5: refuse `n`/`best_of` above 1 and
beam search, `/v1/messages` on small, `/v1/responses` on small and large; medium closed to the
scheme) is B2.2 work. Until then the slots ship with `concurrency = "off"`.

## 8. Observability and operation

- `/health` `scheme_slots`: mode, rows by state, oldest uncertain age, and per-instance counters
  (acquired, refused 429, store errors 503, released, auto-released, uncertain, renew errors).
- `GET /v1/me/slots` (scheme token): the account's own slots only.
- `llmgw-scheme slots list | release ACCOUNT MODEL`: release asks for confirmation and writes an
  audit event; the generation it saw fences it.

## 9. Rollback

The table is additive; older code ignores it. Rolling back to code without slots while the
scheme is open would drop the limit, so a rollback first closes scheme admission on BOTH
gateways and reconciles dispatched slots (plan, B2.1 gate).

## 10. Tests

Unit tests with a fake store; SQL against a disposable Postgres (`127.0.0.1:55439`, never the
replica): two holders racing one key, CAS fencing after an operator release, the sequence.
App tests with a fake upstream: 429 across aliases and tokens; release on stream end and on a
whole response; drain after a client disconnect; uncertain on an upstream error; release when
never dispatched (connection refused, boot failure); 503 when the store is down; `off` mode
makes no store call; legacy callers untouched.

## 11. Dispatch cancellation fix (v0.6.8)

Status: released as v0.6.8 (`87784ef`) on 2026-10-27 and deployed to GATEWAY_HOST and the standby,
slots off. Built on v0.6.7 (`64d72d0`, stop confirmation) and the CI workflow merge
(`a2c2fd0`); validated by a passing local CI report on that exact commit (the temporary rule
while Actions minutes are exhausted). The text below is the release candidate record.

### Release notes (v0.6.8): what operators will see

- **Nothing, while slots stay off.** Production runs `scheme_slots.mode = "off"`: no slot
  service is created and none of the changed code runs. Scheme admission, slots and
  priority enforcement stay off; this release does not change those settings.
- **When slots are enabled later:** on Python 3.11, a client that leaves exactly as its
  dispatch mark is written no longer has its request sent anyway, and a cancellation
  during a store write keeps the release, uncertain mark or reservation cleanup queued
  for retry instead of losing it.
- No schema, launcher, model file, group file or production configuration change; no
  worker relaunch. course-101's jobs and launcher are untouched.
- **Rollout** is the same as v0.6.6 and v0.6.7: the tag deploys GATEWAY_HOST through its cron;
  the standby (`<gateway-checkout>` on STANDBY_HOST) is fast-forwarded to the tag and handed
  over by hand immediately afterwards. Verify on both: `/health.version` is `0.6.8`,
  `git_sha` is the tag's commit, `job_control.database_ok` is true, and
  `scheme_slots.mode` is still `off`.
- **Rollback** is a new release restoring v0.6.7's `slots.py` under the next free version,
  not a re-tag.

### Change record

`fix/slot-cancellation-race` was kept separate from the v0.6.7 stop candidate. A deterministic
Python 3.11 reproduction cancels the request as `mark_dispatched` completes. The old
`asyncio.wait_for` can swallow that cancellation, leaving the caller waiting on the
upstream send. The same reproduction passes on Python 3.12.

All six `wait_for` sites in `slots.py` were audited:

| Site | Change and cancellation recovery |
|---|---|
| Dispatch mark | Same-task `asyncio.timeout`; a cancellation checkpoint precedes publishing the result. No upstream send follows a cancelled mark. The handler releases its never-sent reservation. |
| Acquire | Same timeout mechanism; cancellation records the request ID for reserved-row cleanup, including an insert that committed before its reply was cancelled. |
| Release and mark uncertain | Same timeout mechanism; cancellation retains the generation-fenced write for retry. It does not turn an uncertain request into a completed request. |
| Retry of an unknown acquire | Same timeout mechanism; cancellation preserves the current and unvisited requests in the retry batch. Pending settlement batches receive the same protection. |
| Service interval wait | Same-task timeout and a cancellation checkpoint; external cancellation propagates, while interval expiry remains normal. |

Store deadlines and error responses are unchanged. Retries remain conditional on the
original holder, generation or request ID; they cannot release a later request. These
queues are in memory: a gateway process crash still uses the existing persisted-slot
reconciliation and evidence rules. This change does not enable slots or alter launchers,
course-101 configuration, production settings or the separate stop release candidate.

`test_slot_cancellation.py` covers cancellation during and at completion of dispatch and
store writes, both retry batches, and the service wait. Existing slot tests cover store
timeouts, normal settlement, fencing and engine-completion evidence.

Validation: the full suite passed on Python 3.11 and 3.12 with separate disposable
Postgres databases (1,515 tests each, no skips). All 12 new regression cases pass on
both versions; on the pre-fix Python 3.11 implementation, 11 fail and the existing
cancel-before-completion case passes. No production settings were changed.
