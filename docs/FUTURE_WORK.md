# Future work

Items that were considered, scoped, or partially attempted during the
initial project (Phases 0-6 + the long-context investigation) and explicitly
**deferred** rather than implemented. They aren't blocking the current
production deployment but are worth re-evaluating periodically.

Last updated: 2026-10-16 (items 15-16: self-service onboarding and load history; item 14 re-cut into the internal user-platform plan).

---

## 1. DeepSeek-V4 onboarding

**State:** waiting on first-party HF release.

**Why deferred:** the original Phase 4 charter included a second model
profile to prove "backend swap = one TOML edit." We did that via SGLang
adoption; DeepSeek-V4 specifically was always conditional on availability.

**What lands when ready:**
- `models/deepseek-v4.toml` (mostly copy of `glm-5.2.toml` with new hf_repo,
  weights_dir, parameter count)
- `tool_call_parser = "deepseek_v4"` + `reasoning_parser = "deepseek_v4"`
  (the registered SGLang names — per [GOTCHAS #21](GOTCHAS.md))
- New `scripts/stage_model.sh` invocation to pull weights via DATAMOVER_QUEUE
- If model is BF16 only: multi-node bring-up (see item 2 below)

**Trigger:** when `huggingface.co/deepseek-ai/DeepSeek-V4` (or equivalent
first-party path) appears.

**Effort:** ~1 hour of mechanical work + 1 PBS-hour to test, assuming
single-node FP8 release.

---

## 2. Multi-node BF16 / >753B model support

**State:** code partially in place; vllm-openai container lacks Ray.

**Why deferred:** the GLM-5.2-FP8 release fits on a single 8× H200 node.
The "let's serve 2-node BF16" path was the original plan but FP8
sidelined it. Code paths in `pbs/_backends/vllm.sh` for Ray bootstrap
and `pbs_tmrsh` worker startup are written and tested via the original
Phase 0 adversarial review, but they short-circuit at `NNODES==1` because
the upstream `vllm/vllm-openai:v0.23.0` container doesn't ship Ray.

**What's needed:**
- Rebuild the vLLM SIF with `pip install ray` baked in (via
  `containers/build_vllm_sif.sh` with a build-time overlay, or a
  `Dockerfile.gateway` that inherits from upstream + adds Ray)
- Re-test the multi-node Ray bootstrap end-to-end on 2 × 8 H200
- Document the failure modes (Ray address discovery, NCCL all-reduce
  over inter-node IB)

**Trigger:** any model release that doesn't fit on one node, OR a need
to serve BF16 GLM-5.2 specifically for accuracy reasons.

**Effort:** ~½ day to rebuild the SIF + ~2-4 hours of cluster time to
debug Ray inter-node bring-up (we know it works on this cluster from
`<cluster-env-script>` but never
end-to-end with vLLM).

---

## 3. vLLM regression re-test on 0.24+

**State:** vLLM 0.23.0 needs `--enforce-eager` for `glm_moe_dsa` due to
the torch.compile deadlock (GOTCHAS #16). The retained
`models/glm-5.2-vllm.toml` exists specifically for this regression test.

**Why deferred:** SGLang is 15× faster currently. Until vLLM ships the
MoE perf fixes tracked in upstream issue #46654, there's no benefit.

**Trigger:** vLLM 0.24 or 0.25 release (monitor
https://github.com/vllm-project/vllm/releases).

**Test:** swap `models/glm-5.2-vllm.toml`'s `enforce_eager` to `false`,
submit a worker, run `scripts/bench_backend.py` against it, compare to
the SGLang baseline in `docs/benchmarks/`. If decode ≥38 tok/s at 256K
context, vLLM is back in contention.

**Effort:** ~1 hour (one cold boot + one bench run).

---

## 4. FlashInfer linear backend re-enable

**State:** disabled via `--linear-backend cutlass` in `vllm.sh` because
the upstream container's FlashInfer wheel doesn't ship the cubin for
FP8 GEMM on Hopper (GOTCHAS #17).

**Why deferred:** cutlass works. The FlashInfer path would be marginally
faster but isn't critical.

**Trigger:** FlashInfer's next release including the missing FP8 GEMM
cubin (track https://github.com/flashinfer-ai/flashinfer).

**Test:** rebuild the vLLM SIF with the new FlashInfer, drop
`LINEAR_BACKEND=cutlass` override, boot, smoke-test, bench.

**Effort:** ~30 min.

---

## 5. Sequence-parallel inference for >512K per-request context

**State:** untested. SGLang has `--enable-dsa-prefill-context-parallel`
specifically for DSA models. We've never tried it.

**Why deferred:** 512K is sufficient for all known use cases on this
deployment. Sequence parallel adds inter-GPU all-reduce overhead during
prefill, which may or may not be a net win.

**What it does:** splits a single long sequence across multiple GPUs so
each holds 1/N of the tokens. Effective per-request context could go to
~1M-2M before hitting HBM ceilings again. Decode performance impact
unknown — likely 10-30% slower due to extra all-reduce traffic.

**Trigger:** real user demand for >512K context. (None today.)

**Test:** add `enable_dsa_prefill_context_parallel = true` to
`models/glm-5.2.toml`, bump `max_model_len` to 1M, boot, probe with
800K+ prompts via `scratchpad/long_ctx_probe.py`, measure decode rate
via `scripts/bench_backend.py`.

**Effort:** ~1 hour. Failure mode: hangs at boot or accuracy degrades
in long-context recall tests.

---

## 6. FP4 KV cache for `glm_moe_dsa`

**State:** not implemented in SGLang or vLLM as of mid-2026.

**Why interesting:** would halve per-token KV slot again (FP8 → FP4),
pushing per-request context to ~1M on the current 8× H200 setup
without any other changes.

**Trigger:** SGLang's `glm_moe_dsa` backend adds FP4 KV (look for
`dsa_*_backend = flashmla_fp4_kv` or similar in the args dump), OR vLLM
ships equivalent.

**Test:** flip `kv_cache_dtype = "fp4"` (or whatever the actual flag
name turns out to be) in `models/glm-5.2.toml`, reboot, verify
max_total_num_tokens roughly doubles again.

**Effort:** ~30 min once the kernel ships.

---

## 7. Hardware upgrade considerations

**State:** documented, no plan.

**What would unlock:**

| Hardware | Win | Caveat |
|---|---|---|
| Blackwell B200/B300 | Native FP8 KV in TRT-LLM, denser HBM (192 GB per GPU), larger KV pools | Significant capex |
| GH200 | NVLink-C2C between Grace CPU and Hopper GPU at ~900 GB/s — actually makes CPU offload of MoE experts viable (43 tok/s reported in research) | Different cluster topology; not in our procurement path |
| Multi-node 16× H200 | 2× aggregate HBM → 1M-2M per-request context, multi-user scaling | Requires Ray-in-container (item 2 above) |

**Trigger:** institutional hardware refresh, OR specific workload that
needs guarantees only the new hardware can provide.

---

## 8. Per-token rate limiting

**State:** explicitly skipped in Phase 6 (3-5 users, not needed).

**Trigger:** if active user count grows past ~10 OR if a single user's
workload starts saturating the worker and impacting others.

**What it'd look like:** `[security].rate_limit_per_min = 60` in
`config.toml`, ~30-line middleware in `main.py` using an in-memory
sliding-window counter per token prefix. Phase 6's original proposal
had this scoped out.

**Effort:** ~1 day. Skip until needed.

---

## 9. Audit log analytics

**State:** journald handles raw logs; no structured audit emitted.

**Trigger:** any compliance / billing-by-usage requirement.

**What it'd look like:** structured `audit.jsonl` written by a
middleware: `{ts, user, prefix, ip, model, status, prompt_tokens,
completion_tokens, ms}`. Then `gateway-admin usage --user X --since 7d`
reads the file.

**Effort:** ~½ day to write, ~½ day to test rotation. Skip until needed.

---

## 10. Per-tenant quotas

**State:** explicitly scoped out as "Phase 7+" in Phase 6 proposal.

**Trigger:** multi-team deployment where one team's runaway agent could
exhaust another team's GPU-hours.

**Effort:** non-trivial. Would need persistent storage (current token
store is rotation-friendly hash-only) + scheduling integration.

---

## 11. Reasoning effort exposed as per-request OpenCode tier

**State:** server default is `max`; per-request `chat_template_kwargs`
override works but client UIs don't surface it.

**What it'd look like:** OpenCode's `--reasoning-effort high|max` flag
(or `Cmd-K` UI in the TUI) → `chat_template_kwargs.reasoning_effort`
override per turn. Useful when you know a question doesn't need full
reasoning.

**Effort:** depends on OpenCode upstream. Not our code to change. If
OpenCode adds a generic `--option key=value` passthrough, we'd document
the recipe.

---

## 12. Two-vendor independent confirmation: per-request KV streaming

**State:** confirmed twice that SGLang's hicache and vLLM's LMCache both
extend cross-request prefix sharing only, NOT per-request KV (GOTCHAS
#30, #33). No vendor has shipped per-token KV streaming as of mid-2026.

**Re-evaluate:** check SGLang and vLLM release notes every 6 months for
"per-token KV swap", "streaming KV", or "GPU-CPU KV paging". If one of
these terms ever appears, the per-request 512K ceiling can be broken
without hardware changes.

---

## 13. Worker API: node targeting, lifecycle status codes, full qstat pull

**Requested:** 2026-09-17 (owner), after v0.3.43 shipped the replace command.

**State (what exists today):**
- *Node targeting:* `worker_submit.sh --hosts <node>` exists and the gateway uses it
  internally (v0.3.39 `_pick_pinned_host` pins the next boot AWAY from a node that
  just failed). There is no API or per-request way for an operator to say "boot this
  worker on nodeNN". `POST /v1/workers/boot` takes only the model.
- *Status:* `GET /v1/workers` lists registry state (`pending|booting|ready|stopped`)
  and `/health.replacements` / `.crash_reboot` / `.admission` carry their own phases.
  Nothing maps a worker to one lifecycle code that also covers the PBS side
  (queued, held, running-but-not-registered, failed with exit status, walltime
  exhausted) or the boot-failure reasons the gateway already knows
  (`_start_failure`: F/X/held, start-deadline qdel, bad-node pin).
- *qstat:* `GET /v1/admin/workers/{jobid}/pbs-stats` returns a hand-parsed subset
  plus the last 2000 chars of `qstat -f` / `qstat -xf` text. The JSON form
  (`qstat -f -F json <id>`, which `pbs_job_status` already runs internally) is not
  exposed, so callers cannot get `resources_used.gpu_usage`, `exec_vnode`,
  `Variable_List`, `comment` or `Exit_status` as structured fields.

**Why deferred:** each piece exists as an internal helper; none was exposed because
the admin SPA and benchboard had no consumer for it yet. The replace command and
benchboard v2 now do.

**Trigger:** benchboard v2 Phase A (needs structured per-worker status + qstat JSON)
and the first replace run on a live worker (operator wants to pick the node).

**What lands (one release, v0.3.4x):**
1. `POST /v1/workers/boot` and `POST /v1/admin/workers/{jobid}/replace` accept an
   optional `"node": "nodeNN"` (single-node jobs only; validated against
   `pbsnodes` name + queue `Qlist` + free shape via the v0.3.40 capacity check,
   refused with 409 when the node cannot take the job, so the request never
   queues). Passed through as `--hosts`. Explicit node wins over the bad-node pin.
2. `GET /v1/workers/{jobid}/status` → one document per worker:
   `{"jobid", "served", "group", "code", "detail", "since", "pbs": {...}}` with a
   closed set of codes: `queued` (with PBS comment), `held`, `starting` (R, not yet
   registered), `loading` (registered pending/booting), `ready`, `draining`
   (replace/walltime successor live), `stopping`, `stopped`, `failed` (with
   `Exit_status` / `_start_failure` reason), `walltime_exhausted`, `unknown`
   (registry and PBS disagree or query failed — never reported as stopped).
   Non-superadmins see only their group's workers (same rule as DELETE).
3. `GET /v1/admin/workers/{jobid}/pbs?full=1` → the parsed `qstat -f -F json`
   record (falls back to `qstat -xf -F json` for finished jobs), untruncated,
   `Variable_List` redacted of anything matching `*TOKEN*|*SECRET*|*KEY*`
   (worker jobs carry the registration secret in their environment). Superadmin
   and group owner only, read-only, 10 s SSH timeout like `pbs-stats`.
4. `/health` unchanged; benchboard reads 2 and 3 instead of shelling to `qstat`.

**Effort:** ~1 day including tests: the status mapper is the only new logic
(table-driven from `job_state`/`substate`/registry state), plus the redaction
test for `Variable_List`. Node validation reuses `pbs_capacity` + `_free_nodes`.

---

## 14. User-facing endpoint status, usage and load dashboard

**Requested:** 2026-10-13 (owner): give endpoint users a dashboard where they can
see endpoint/model status, token usage patterns, server load and request queue depth.

**State (2026-10-16):** release 1 BUILT as the v0.4.2 portal foundation
(the internal user-platform plan): `/v1/status`, `/v1/me/usage?range=`,
the read-only `/portal` with server-side sessions, request ids and the usage-quality /
timing instrumentation. Releases 2 and 3 (live load, patterns) are items 16 / Phase D.
Original scoping kept below. Much of the
collection already exists; the main gaps are safe user access, scoped API responses
and historical worker-load data. Consolidated from the two 2026-10-13 drafts.
This does not require enabling request priority,
changing admission policy or waiting for v0.4.0 submit identities.

**What exists today (checked against source on 2026-10-13):**

| Surface | Already available | Gap for ordinary endpoint users |
|---|---|---|
| Operator benchboard on STANDBY_HOST, `http://127.0.0.1:8811/` | Per-worker running/queued inference requests, generation tokens/s, KV-cache fraction, GPU telemetry; usage trends, model/group summaries and gateway status | Local operations view; its server does not authenticate or tenant-filter `/api/state`, `/api/raw` or SSE. It must not be published unchanged as a user portal. |
| Gateway `/admin` | Authenticated owner/admin usage summaries by user, model and day, plus worker status and management | An administrative console, not a member dashboard; mixes read and write controls. Its Metrics tab advertises seven days but currently omits the cutoff from its usage queries; fix that before reusing it. |
| `GET /v1/me/usage` | Authenticated `(group, user)`-scoped calendar-month prompt/completion/cached token totals and last 20 requests | No selectable historical time buckets or live model load; currently reads the answering gateway's local ledger, not a complete cross-host view. |
| `GET /v1/workers` | Authenticated registry state for workers owned by the caller's group | Does not represent all workers a route-only/sharing group can use, nor expose engine queue depth; its raw worker/forward records are not the proposed public contract. |

**Reuse constraints checked in code:** `/v1/workers` and `/v1/admin/metrics` force a
registry refresh and therefore a remote SSH command on the head per call (not
necessarily a new SSH connection). Even `refresh(force=False)` may scrape when its
cache expires. New page reads need a snapshot-only accessor, with refresh owned by
background tasks. The existing token-gated `/metrics` response is gateway-wide;
do not forward it to members as a scoped status API.

Model config inventory at `b384137`: 46 TOMLs, of which 30 SGLang files explicitly
set `backend_args.enable_metrics = true`; two use vLLM and 14 use media/custom
backends. These are configuration counts, not 38 proven working metrics endpoints.
Verify the actual backend, launcher flags and live worker incarnation before claiming
coverage. Unsupported engines need adapters, not just a generic config toggle.

**Why deferred / trigger:** the existing board was built for operators. User demand
now makes an authenticated, read-only view worth implementing; publishing the
existing operations board alone would expose other groups' data and internal details.

**What users should see:**

- **My usage:** requests and prompt, completion and cached tokens by model over
  1 h / 24 h / 7 d / 30 d; hourly/daily patterns, error counts and latency percentiles.
  Label cached tokens as a component, not an extra total. Show reporting coverage;
  requests without reported usage are unknown, not zero-cost. Priority estimates and
  weighted priority points must not appear as measured token usage or billing.
- **Models I can access:** ready, booting, draining, unavailable or unknown, with
  last observation time and partial/stale indicators. Resolve aliases and shared
  workers using the gateway's actual routing permissions. An idle model with no
  worker is a cold-start state, not automatically an outage.
- **Live load:** active and queued inference requests, output tokens/s, KV-cache
  utilisation and effective concurrency capacity where measured. Show each worker
  and a correctly aggregated model view, including measurement coverage. Deduplicate
  shared/cohosted workers and replicas; separate user-owned usage from aggregate
  contention on a worker the user is permitted to use.
- **Queue meaning:** distinguish the engine's inference queue, requests waiting
  for a cold boot, and a PBS job waiting for resources. These are different waits.
  Do not present gateway in-flight counts as an engine queue or PBS queue depth.
- **Load interpretation:** show idle/busy/queueing/unknown with the underlying
  evidence and configurable thresholds. GPU utilisation or allocated GPU memory
  alone is not a saturation percentage. A capacity ratio needs the worker's actual
  effective limit, not an assumed value from a model file. Queue depth alone cannot
  promise an ETA, especially with variable context lengths and priority scheduling.

**What lands (three proposed releases, each useful on its own):**

1. **Status and own usage.** Add a read-only `/status` page under the gateway's
   authenticated origin. Proposed `GET /v1/status` returns models the caller can
   actually use: ready, cold (boots on a generation request), booting, queued in
   PBS, draining, unavailable or unknown, plus an aggregated ready-worker count and
   separately labelled gateway in-flight count. Resolve aliases and sharing through
   routing permissions rather than filtering only worker ownership. A cached
   admission hint is allowed/refused/unknown with an observation time, not a promise
   of capacity when the user next submits. Never run the live preflight per page load.
   Typical cold-boot wait is a historical p50 with sample count and coverage, only
   when reliable submitted/start/ready observations exist. The current `job_history`
   does not retain all those timestamps separately, so do not derive an exact boot
   duration from it; otherwise show unavailable or an explicitly sampled interval.
   Extend `/v1/me/usage` with bounded ranges and hour/day buckets for own usage,
   errors and latency. Current query parameters do not already provide that feature.
2. **Live load.** Add a gateway background poller, initially every 15 seconds with
   bounded concurrency and timeouts, for READY workers whose metric endpoint is
   supported and whose local forward already exists. Reuse benchboard's SGLang/vLLM
   parsing. Do not create a forward, boot a worker or run head commands to satisfy
   a page request; a worker without an existing observable path stays unknown.
   Reusing a sanitised collector cache is an alternative if it avoids duplicate
   scraping. `/v1/status` adds running and queued requests, KV-cache fraction,
   output tokens/s, effective capacity where measured, coverage and `as_of`.
   Sustained queueing (for example, two consecutive polls) can identify contention;
   a saturated label requires measured queue/capacity or latency evidence. KV >90%
   alone is a pressure indicator, not proof of saturation. Failed/stale/unsupported
   measurements are unknown, never idle. No worker relaunch or model config change
   is implicitly authorised by this feature.
3. **Usage patterns.** Add hour-of-day by weekday heatmaps, per-model share and
   scoped CSV export. Members see their own usage; approved aggregate group totals
   may be shown by policy, while per-user breakdowns remain owner/admin-only.
   Read complete usage through a scoped server-side layer over the mirrored ledger
   when available, deduplicated by source host and record ID. Show replication lag
   and label host-local fallback as partial. Cross-host completeness needs a reachable
   read source but not the wider authoritative-store cutover or an unapproved replica
   access change. Persistent worker-load history and time-to-first-token/queue-wait
   instrumentation are separately scoped extensions: collect forward, retain bounded
   samples per worker incarnation/model, and reset rate baselines after restarts.
   A caller's own priority standing may be added later, clearly labelled observe or
   enforce; priority points remain distinct from measured token totals.

**Access and rollout constraints:**

- Read-only, opt-in per group (proposed `[status] groups` setting, not present today).
  lab-a is the proposed pilot, subject to owner approval, with an existing member
  and group-admin token. Its frozen-token rule remains in force. course-101 stays excluded
  unless explicitly included; no change to admission, priority or submit identity.
- Reuse existing token identity and role rules with a short-lived, read-only browser
  session. Decide the session mechanism before implementation; do not copy the
  admin console's persistent token storage, put tokens in URLs, or assume JavaScript
  sessionStorage protects a bearer token from script access. Members see only their
  `(group, user)` records plus policy-approved group aggregates; superadmins retain
  the operations view. Enforce scope on JSON, SSE and exports at the server.
- Poll the page approximately every 15-30 seconds, with source ages. Page requests
  use caches only, not SSH/PBS, fresh database aggregation, or worker lifecycle
  actions. Background usage aggregation has bounded ranges/query cost. Do not grant
  the browser or a separate public frontend SSH or unrestricted database credentials.
- No node names, raw PBS job IDs, other tenants' identities, prompts or generated
  content in member responses. Show shared-worker contention as aggregate load,
  without attributing it to another group. Budget labels distinguish a group
  allowance from a personal allowance.
- Review, CI and owner approval before each tagged gateway release and handover.
  Public access/DNS/TLS changes are separate deployment decisions. Benchboard remains
  the operator board. The current `/admin` is not a substitute for a member portal.

**Acceptance checks:** two groups with the same username cannot see each other's
usage; an alias-only token cannot discover its hidden canonical name; a sharing
group sees load for usable workers without another tenant's identities or request
contents; raw/admin APIs cannot bypass scope. Cover partial scrapes, counter resets,
failover, missing token counts, replica lag, stale/disconnected pages and unsupported
backends. Prove viewing/polling performs no submit, cancel or boot operation. No
prompts, generated text, token secrets, internal hostnames or raw PBS records in the
member response. Retention and query limits are part of the contract.

**Effort (initial coding estimates, not delivery commitments):**

| Release | Baseline estimate | Re-estimation gates |
|---|---|---|
| Status and own usage | about 1.5 days | Session design, strict cached reads, tenant/alias scope, historical query bounds and truthful boot-time coverage |
| Live load | about 1.5 days | Existing-forward coverage, actual backend metrics, stale/counter-reset tests and shared-worker aggregation |
| Usage patterns | about 1 day | Cross-host source/lag handling, member/group visibility and safe CSV export |

Allow roughly 3-5 engineering days for the status/load MVP plus review and rollout;
usage visualisations are a subsequent increment. Durable load history and missing
latency instrumentation may add 2-4 days. Re-estimate after the login/session and
read-source decisions; no release numbers or dates are reserved.

**Code starting points:** [self-service API](../gateway/llm_gateway/main.py),
[admin console API](../gateway/llm_gateway/webadmin.py),
worker metric parser,
board contracts.
Related backlog: items 8, 9, 10 and 13. Keep rate limits, quotas and scheduling changes
separate from this read-only visibility feature.

---

## 15. Self-service onboarding for cluster account holders

**Requested:** 2026-10-16 (owner): anyone with a valid, active the GPU cluster or the second cluster
account may register for endpoint access to the large/medium/small tiers, manage
their own tokens and see their own usage; the university AD login later without a rewrite.

**State:** scoped in the internal user-platform plan
Eligibility is decidable today (both heads are Centrify-joined: `getent` + `adquery`);
identity proof = ownership-attested drop file on a login node (kernel-attested uid),
email OTP to the AD mail as fallback; new route-only group `scheme-users`; member
"self" scope for tokens; account store moves from `tokens.json` to Postgres.

**Prerequisites:** item 8 (rate limits) and item 10 (per-user quotas) become part of
the same release; a browser session design (item 14 release 1) lands first.

**Target:** closed pilot then broad onboarding (plan section 1; versions provisional). **Effort:** 10-14 days for the pilot plus review. Owner decisions in plan section 11. Revised 2026-10-16 after review: immutable account ids, eligible/ineligible/unknown, assurance levels, one authoritative store, account-wide limits with reservation.

---

## 16. Worker load history and advanced user statistics

**Requested:** 2026-10-16 (owner): users monitor their own input/output tokens and
advanced statistics; a dashboard of inference-server load, current and historical,
saturation and queue depth.

**State:** item 14 covers the read-only status/usage/load view; this item adds what
item 14 deferred: a gateway-side 15 s collector (reusing benchboard's head-side curl sweep, under a
Postgres lease) writing bounded samples (schema v8) with 48 h / 30 d / 1 y roll-ups
that keep histogram bucket sums and queue peaks, and per-request TTFB / first-token /
boot-wait / gateway-wait timings, streaming flag, finish reason and error class. Panels
and definitions (saturation needs measured limit or sustained queue; KV > 90 % is
pressure, not saturation) in the internal user-platform plan

**Target:** monitoring expansion phase (can run alongside onboarding; versions provisional); request id, usage-quality field and separated timings land in the foundation. **Effort:** 5-8 days.

---

## 17. Pre-cutover replacement verification

**Requested:** 2026-10-20. Run synthetic checks against a new worker before moving
endpoint traffic; require manual sign-off for model/backend changes.

**State:** built for review on `feature/precutover-verification`, disabled by default,
not tagged or deployed. [Design and runbook](REPLACEMENT_VERIFICATION.md).
Worker-side quarantine persists through gateway failures. Keyed single-model text
replacements run bounded protocol/configuration checks, then wait for approval bound
to the exact report, configuration and worker incarnation. This initial version
requires manual approval for same-model replacements too. course-101 is excluded.

**Deferred:** automatic approval of proven-identical replacements, direct tier alias
migration between differently named models, deterministic/long-context evaluations,
and statistical performance acceptance gates. Current performance observations are
advisory. Real SGLang/vLLM adapter rehearsals remain an activation gate.

---

## How to add to this list

When something gets explicitly deferred (not just postponed today but
ruled out of scope for the moment), add a numbered section here with:

1. **State** — what exists in the code today
2. **Why deferred** — what we learned during the original push
3. **Trigger** — what event would make it worth re-opening
4. **What lands** — concrete deliverable
5. **Effort** — rough time estimate

The point of this doc is to give a future maintainer a clear answer to
*"why didn't they do X?"* — and a starting recipe if X becomes relevant.
