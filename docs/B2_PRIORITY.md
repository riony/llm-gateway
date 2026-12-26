# B2.2 priority adapters and scheme route policy

Status: v0.6.5 release candidate on `feature/b2-priority` (from v0.6.4, B2.1 included), for review. Ships
disabled: the scheme is off, priority stays in observe with no models enabled. Owner decisions
2026-10-23 in section 7. Inputs: an internal plan (B2.2),
`docs/B2_ENGINE_CONTRACT.md` (measured carriers, owner decisions in section 5), `docs/B2_SLOTS.md`.
B2.1 slots are not activated before this lands.

## 1. Scheme route policy (owner-approved 2026-10-22)

Scheme accounts only, before slot acquisition and before any dispatch, refused with 400 and a
stable code. Legacy tenants and course-101 are untouched.

- Any route: `n` > 1, `best_of` > 1, `use_beam_search: true` (fan-out under one slot).
- `/v1/messages` on small, `/v1/responses` on small and large (no carrier for the scheme's
  lower priority: the request would run at the default, ABOVE the scheme's rank).
- Every route on medium until it runs `--scheduling-policy priority` (separate approved
  replacement).
- `/v1/messages/count_tokens` generates nothing and stays allowed wherever messages is open.

**Representation (decided 2026-10-23: model TOML).** Each model TOML declares the
generation routes open to the scheme, `[gateway] scheme_routes = [...]`; absent means closed.
Route support is a property of the model's engine image (contract 3.1/3.2), so it lives with
the image; a model whose image changes must be re-probed before its list grows. Today:
small `["v1/chat/completions", "v1/completions"]`, large `["v1/chat/completions",
"v1/completions", "v1/messages"]`, medium absent. A list with anything else makes the TOML
invalid (the loader keeps the previous version): a typo never opens a route.

## 2. Client control inputs

The gateway owns priority and request ids. What a caller may not set, by caller:

| input | scheme caller | in-scope legacy caller (priority groups) | out-of-scope (course-101, opted out) |
|---|---|---|---|
| `x-override-*` headers | dropped (B2a, every worker) | dropped | dropped (B2a) |
| `x-vllm-*` headers | dropped | dropped | untouched |
| `x-request-id` header | dropped | dropped on priority-scheduling workers | untouched |
| body `priority` | overwritten | neutralised / overwritten (today's `body_for`) | untouched |
| body `rid` / `request_id` | overwritten by the slot's id (B2.1) | untouched | untouched |

Engines accept any integer (10^12, negatives; contract 3.1), so no client value reaches a
priority-scheduling worker. The gateway's own carrier headers are added after the proxy's
filtering, so they survive the B2a drop of every client `x-override-*`.

## 3. Priority carriers (measured, contract 3.1)

The gateway's score stays higher = more important; each adapter translates.

- **SGLang** (higher first): body `priority` on chat and completions (today); NEW
  `x-override-priority` header on `/v1/messages` for keyed workers (0.5.18 honours it; qwen38
  ignores it, and small's messages route is closed to the scheme). Responses has no carrier:
  legacy callers get the default there, the scheme is refused.
- **vLLM** (lower first, no arrival preemption): value = `-score`; body `priority` on chat,
  completions and responses; `X-Vllm-Priority` on messages. Needs `--scheduling-policy
  priority`: `vllm.sh` emits it from `LLMGW_PRIORITY_SCHEDULING=1`, which `worker.pbs` already
  registers as `priority_scheduling` for any backend (today vllm.sh ignores it, so a vLLM job
  must never get it until this ships). Permanent-priority preemption stays SGLang-only.
- `priority.model_enabled` accepts vLLM models once the adapter exists; only a worker that
  registered priority scheduling ever receives a non-neutral value.
- **Pre-dispatch readiness gate (`PriorityTracker.scheme_refusal`):** a scheme generation
  request is refused with 503 (`scheme_priority_unavailable` on an already-opened cold-start
  SSE stream) unless `[priority] mode = "enforce"`, the caller's group is scored, the model is
  in `[priority] models`, the route has an effective carrier on that backend, and the selected
  worker is managed (`priority_scheduling = true` in a listed group, plus `worker_key = true`
  for SGLang `/v1/messages`). Checked before warm dispatch, before starting a cold boot, and
  again when a cold boot becomes ready, so a scheme request never runs at the neutral user base
  (`20`) or on an FCFS worker during a partial rollout, cold start, or rollback to `observe` /
  `off`. Any reserved B2.1 concurrency slot and priority in-flight handle are released on
  refusal. Legacy callers and `/v1/messages/count_tokens` are unaffected.

## 4. Scheme scoring

Scheme accounts are scored by `account_id` (never username, label or token), with the
established half-life, output weighting and in-flight charge. Base `[priority] scheme_base`,
10 with floor 0 (decided 2026-10-23). This is a lower base at comparable use, NOT precedence of
every legacy user over every scheme user. A scheme account is never `permanent` or `admin`,
whatever it is called. In-flight charge is per gateway as for legacy callers; with B2.1 a
scheme account has at most one request per model in flight anyway.

## 5. Activation order (separately approved)

1. Ship B2.1 + B2.2 disabled. 2. B3 content-config guard, B4 load/failure tests. 3. Isolated
real-engine rehearsal of the adapters (one test job, serial). 4. One production-model priority
pilot (small SGLang first), then the others one at a time; medium needs its gated replacement.

## 6. Tests

Route policy (each refusal, before any slot or store call; legacy and course-101 untouched);
header/body stripping per caller class; SGLang messages header carrier; vLLM mapping and
carriers per route; `vllm.sh` flag emission (byte-identical unflagged launch); scheme scoring
by account; mode rollback keeps flagged workers on neutral values; pre-dispatch scheme
effective-priority refusal across warm workers, cold starts (streaming SSE and non-streaming),
unkeyed SGLang `/v1/messages`, and rollback to `observe` / `off`.

## 7. Owner decisions (2026-10-23)

1. Route policy in the model TOML (`scheme_routes`; absent = closed).
2. In-scope legacy callers also lose `x-vllm-*` always and `x-request-id` on
   priority-scheduling workers; course-101 and opted-out groups untouched.
3. Scheme base 10, floor 0, as the shipped default (it takes effect only at a separately
   approved priority pilot).
