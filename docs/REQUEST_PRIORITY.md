# Request priority (v0.3.64)

When a model's worker is full, the requests waiting for a slot start in priority
order instead of arrival order. Users who have used that model heavily in the last
hour or so wait behind lighter users, admins start a step higher, and permanent
users always go first. Below capacity nothing changes: every request starts at
once. Nobody is refused or capped.

The gateway decides each request's priority; SGLang enforces it
(`--enable-priority-scheduling`, present in the 0.5.14 and 0.5.18 images).

## How a request's priority is decided

**Who**: a user is identified by (group, user name). User names are unique only
within a group, so the same name in two groups is two people: separate scores,
and neither sees the other's in the admin view.

**Score**, per (group, user, model): the weighted tokens of that user's finished
requests to that model, halving every hour, plus 20,000 for each of their requests
in flight.

    weighted tokens = (prompt tokens - prefix-cached tokens) + 4 x completion tokens

- Finished requests count from **ledger records**, each once, by its stable
  identity: (writer host, record number), the same pair the Postgres mirror keeps.
  This host's ledger is read every 2 s; the start-up replay (last six hours) is
  just the first read, and requests the previous instance finishes while draining
  are counted as they land. Postgres (both gateways' records) is read every 30 s,
  with a full pass over the six-hour window every 10 minutes, and merged by
  identity: a mirrored copy of a local record is the same record, a lagging mirror
  only delays records, and nothing is ever cleared. A record that arrives late adds
  exactly its decayed share, whatever the order records arrive in.
- A response that **reported no usage** (a stream without `include_usage`, a
  disconnect) is estimated instead: the request's size / 4 as prompt tokens
  (inline base64 images left out) plus one token per streamed event. Estimates are
  written to this host's ledger file (a separate table, never in usage reports or
  billing) and counted when read back, so a hand-over keeps them. Since v0.3.66 they
  are also copied to Postgres (`priority_estimates`, keyed like usage) and read back by
  the shared pass, so a failover to the other host keeps them too. The copy is made
  twice: at once through the mirror queue, and every 60 s by a reconcile that inserts
  whatever Postgres lacks for this host's six-hour window (a dropped queue write, a
  Postgres outage, estimates from before the upgrade), paged through the whole window,
  each page confirmed by its own commit; it reports success only when every page is
  confirmed. **Exposure:** estimates newer than the last confirmed reconcile exist only
  on the host that wrote them. The 60 s is the reconcile *interval*, not a guaranteed
  bound: a Postgres outage or replica lag extends it. `/health` reports durability
  (`estimates_durable`) and replication (`estimate_mirror`: pending, pages, failed,
  last ok) separately.
- A request the worker **refused before inference** is not charged (review
  2026-10-30, `gateway/llm_gateway/rejections.py`): no estimate, nothing persisted.
  Its usage record is kept as for any other answer (status 400, `client_error`, no
  usage), and `/health` counts it apart (`rejected_pre_inference`, and the estimate
  it would have carried in `rejected_waived_tokens`). Only an answer whose path was
  confirmed in the engine's source qualifies, and only exactly that answer: today
  SGLang's two context-length refusals on `/v1/chat/completions` (input longer than
  the context, or input plus `max_tokens` over it), which it raises before the
  scheduler sees the request, answered HTTP 400 as one
  `{"object": "error", ..., "type": "BadRequestError", "code": 400}` body. This was
  confirmed in every SGLang image the models name that the the GPU cluster head can read; a new
  image is checked the same way before it serves. Every
  other answer without usage is still estimated: other 4xx (an engine can raise a
  400 after it produced output), 5xx, cancellations (499), broken streams, the same
  message as an SSE event after HTTP 200, another route or another backend. The
  policy applies from the release that carries it; earlier estimates stay as
  recorded. A new engine version or route is added only after the same check of its
  source.
- A request counts as **in flight from the moment its priority is decided**, so a
  burst of simultaneous requests sees itself: the 6th of 6 parallel requests from
  a fresh user is already at 15. A request that never reaches a worker (a failed
  boot, a refused connection) is released at no cost.

**Level** from the score:

| Score (weighted tokens) | User | Admin (token role owner, admin or dev) |
|---|---|---|
| under 100k | 20 | 30 |
| 100k | 15 | 25 |
| 1M | 10 | 20 |
| 10M | 5 | 15 |
| 100M and above | 0 | 10, then lower, never below 0 |

**Permanent** is always 100, whatever the usage. It goes only to identities a group
owner cannot create:

- a name in `permanent_users` on a **superadmin token** (owner role in the default
  group gateway-admin, or a dev token; only a superadmin or the gateway host's CLI can
  issue those). The same name on any other token is an ordinary user or admin;
- a specific token in `permanent_tokens`, by its 12-character prefix (`lgw_…`), whatever
  its role, e.g. a member token an agent uses.

Higher starts first; within a level, arrival order. SGLang pauses an already running
request only for an arrival at least 50 higher, so with these values only permanent
requests do that; for everyone else priority only reorders the waiting queue.

Example: a user who sent 1M weighted tokens to glm-5.2 an hour ago now has 500k
(level 15); after four hours 62k (level 20 again). Their qwen3-4b requests are
unaffected.

## Which requests carry a priority

The **worker** a request is sent to decides:

| Worker | What the request carries |
|---|---|
| registered `priority_scheduling` (launched with the flag) | always the gateway's value: in enforce, the caller's level if the worker belongs to a listed group and its model is in `models`; otherwise the neutral 20 |
| any other worker | the client's body unchanged, except that a client-sent `priority` from an in-scope caller is replaced by 20 |

So a client can never choose its own priority, also after a rollback to observe or
off while flagged workers still run. A worker records the flag in its registry entry
(`worker.pbs` / `worker_multi.pbs`).

Scope (who is scored): the groups in `[priority].groups` and any group that shares
their workers (e.g. lab-a on gateway-admin's workers). A group in
`[gateway] admission_opt_out_groups` (course-101) is never scored, never has a request
changed and never gets the launch flag, even if listed; its workers are never
flagged. Only SGLang models and the routes whose SGLang request carries the field
(chat/completions, completions, embeddings, responses). vLLM rejects a non-zero
priority unless started with a priority policy, and the image/video/ASR backends
have none, so they are never touched. `/v1/messages` (Anthropic format) has no field
in SGLang: on a flagged worker those requests run at the default, 20.

## Modes

| Mode | Scoring | Levels sent | Worker launches |
|---|---|---|---|
| `off` (default without `[priority]`) | none | none (client values still neutralised for listed groups) | unchanged |
| `observe` | scored and counted | none | unchanged |
| `enforce` | scored and counted | to flagged workers of the listed groups, for SGLang models in `models` (`["*"]` = all) | a verified replacement of those models, for the listed groups, starts with priority scheduling; every other launch of them starts neutral (below) |

**Only a verified replacement is flagged.** In enforce, a launch gets priority scheduling only
when it carries the pre-cutover verification binding: an operator replacement or a pre-walltime
renewal through `[replacement_verification]`, which must list the group and the model. A
flagged candidate cuts over only after the gate's approval: manual for an operator replacement
and for any changed configuration, automatic only for a same-configuration renewal of a verified
worker. The configuration digest includes `[priority]` and the flag, so the first flagged worker
always needs a manual approval. Every other launch of an in-scope model starts neutral, logs
`priority scheduling WITHHELD` and counts in `launch_flag_withheld`: a request cold start, a
crash reboot, an admin boot, or a renewal outside the gate. A neutral worker serves first come,
first served, as after a rollback. A crashed flagged worker therefore comes back neutral until
the next verified replacement.

## Failover

The standby's own ledger lacks the requests the primary served. The shared read
(every 30 s, and at once on promotion) adds them from Postgres, merged by record
identity, so nothing is counted twice and nothing known is lost if Postgres lags.
By default it reads the `[postgres]` host. If the primary host is gone, that
Postgres is gone too: set `history_host = "127.0.0.1:5432"` on the standby to read
the local replica instead (only the host changes; the credentials stay in the
`[postgres]` dsn). Each shared pass is paged and bounded (30 s overall, 15 s per query)
and runs on its own, so local accounting never waits for it; a failure is shown on
`/health` (`priority.history.shared`, credentials removed) and retried at the next
interval.

A standby promotes itself only if it can reach the cluster (v0.3.66): its SSH-master
probe is fresh and OK, and a bounded round trip (`true` on the head, 10 s) succeeds at
the moment of promotion -- the probe alone only proves the local master process
answers. A standby that cannot reach the cluster cannot serve any worker, and if it
cannot reach the primary either, the likelier fault is its own network. Such a
promotion is held, logged once, retried every tick, and shown on `/health`
(`failover.held`, `failover.remote`).

## Configuration

In the gateway's `config.toml` (read at start: hand over after editing; parse it
before writing):

    [priority]
    mode = "observe"
    groups = ["gateway-admin", "default-group", "lab-b"]
    permanent_users = ["CLUSTER_USER"]      # superadmin tokens only
    # permanent_tokens = ["lgw_XXXXXXXX"] # specific tokens, any role
    # models = ["qwen3-4b"]               # enforce only
    # history_host = "127.0.0.1:5432"     # standby: read the local replica on promotion

The rates above are the defaults and can be tuned without a code change:
`half_life_seconds` (3600), `output_token_weight` (4), `inflight_cost_tokens`
(20000), `scale_tokens` (10000), `step` (5), `user_base` (20), `admin_base` (30),
`floor` (0), `permanent_priority` (100), `preemption_threshold` (50).

## Checking it

- `GET /health` → `priority`: mode, scope, settings, requests scored per level,
  levels sent (`injected`), client values replaced (`neutralized`), launch flags
  (`launch_flagged_submits`; `launch_flag_withheld`, enforce launches started neutral because
  they were not a verified replacement),
  `accounting` (requests with reported usage, estimated, unaccounted, released
  before reaching a worker; ledger, estimate and shared records counted; since v0.7.0
  crash charges `slot_release_estimates` / `slot_release_tokens` and
  `estimates_superseded`, records not counted because their request was already counted;
  `rejected_pre_inference` / `rejected_waived_tokens`, confirmed pre-inference refusals
  not charged),
  `history` (local cursors, last shared read, records known, `estimates_durable`)
  and the ledger loop's state. No user names.
- `GET /health` → `priority.readiness` (history readiness, `docs/PRIORITY_HISTORY_READINESS.md`):
  in enforce, levels are sent only while it is `ready`; otherwise every managed request gets
  the neutral base and scheme requests are refused. The reason, ages and per-gateway mirror
  audits are shown there.
- `GET /v1/admin/priority` (owner/admin token): your own standing, computed with the
  token you call with (`caller`: basis, superadmin, `permanent_listed_not_eligible`
  when your name is listed but the token is not a superadmin token, base level, and
  your level per model), and every tracked (group, user, model) with score, requests
  in flight and level, highest first. Superadmins see every group and the permanent
  lists; a group admin sees only their group.

## Rollout

1. **Observe** (v0.3.64): check the levels and the accounting coverage against real
   traffic. Before enforce, confirm on both gateways that the shared read succeeds
   (`history.shared.ok`), on the standby against `history_host`.
2. **Pilot** (after `priority.readiness.ready` holds on both gateways in observe):
   `mode = "enforce"`, `models = [one model]` and the model in
   `[replacement_verification]` in the same hand-over. Then replace its worker through the
   gate: the candidate launches with the flag, is verified, and cuts over after the manual
   approval. Load it from two users past `max_running_requests`: the lighter user's
   requests should start first. Until that replacement, `launch_flag_withheld` counts any
   launch that started neutral.
3. **Widen** `models`, model by model, each through its own verified replacement.

**Rollback**: `mode = "observe"` (or `off`) and hand over. Levels stop at once;
flagged workers keep the flag until they end, and the gateway sends them the
neutral 20 on every request, so they schedule first come, first served and no client
value gets through. Keep `[priority].groups` until the flagged workers have ended.
