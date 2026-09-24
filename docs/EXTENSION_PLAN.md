# Gateway v2 — multi-model, multi-tenant extension plan

Status: **PLAN — not yet implemented.** Written 2026-07-04 after the v1 POC
(single model, single tenant, on-demand workers) was accepted.

## Vision

Turn the single-model POC into a small multi-tenant inference service:

- Clients (OpenCode, Claude Code, LM-Studio, plain SDKs) pick any served
  model from `/v1/models` — routing is transparent.
- The HPC centre (gateway operator) creates **project groups**; each group
  owner manages their own users, models, and quotas without touching the
  gateway host.
- Each group's PBS jobs bill against that group's **own PBS project code**.
- Per-user, per-model token accounting; group owners see usage rollups.
- Workers can run **multiple smaller models on one job/GPU**, and a
  **perpetual mode** keeps a worker warm indefinitely via chained 14-day
  jobs (queue max walltime is 336 h — "multi-month" is only reachable by
  auto-refresh, which the pre-walltime replacement loop from v1 already
  implements).

## What v1 already gives us (leverage, don't rebuild)

| v1 asset | Reused for |
|---|---|
| Model TOMLs + `cfg.models` registry | multi-model routing (already keyed by served name) |
| Pre-walltime replacement loop | perpetual mode = `replacement_lead` + never idle out |
| Submit markers (cross-gateway dedup) | same, keyed by (group, model) |
| Stale-registry reaper | unchanged |
| Hashed token store | grows into users/groups/usage SQLite DB |
| `DELETE /v1/workers/{jobid}` + llm-kill | per-group worker control |
| bench_backend.py + benchmarks/ | capacity calculator calibration data |
| Split-node (2×4) mode | unchanged; per-group shape choice |

---

## Architecture changes

### 1. Data model (new SQLite DB at the gateway)

Replace `tokens.json` with `~/.config/llm-gateway/gateway.db` (SQLite, WAL):

```
groups:   id, name, pbs_project, status, created_at,
          max_monthly_tokens, config_toml_path
users:    id, group_id, username, email, role(owner|member), created_at
tokens:   id, user_id, prefix, sha256, label, created_at, revoked_at
usage:    id, ts, token_id, user_id, group_id, model, prompt_tokens,
          completion_tokens, cached_tokens, latency_ms, status
workers:  (stays on shared shared storage registry — no change; entries gain
           `group` and `models[]` fields)
```

- Tokens stay hashed (same scheme as v1); a token now resolves to
  (user, group) so every request carries tenant context.
- Both gateways write usage to their own local DB; `gateway-admin usage
  --merge` unions them for reports (requests are rare enough that
  cross-gateway dedup of usage rows is not needed — rows are per-request
  and unique by construction).
- Migration: `gateway-admin migrate-v1` imports tokens.json into a
  default group ("gateway-admin", pbs_project=PBS_PROJECT).

### 2. Group config files

`groups/<name>.toml` at the gateway (owned by centre, section below
editable via delegated API):

```toml
[group]
name         = "lab-owner-lab"
pbs_project  = "PBS_PROJECT"        # centre-managed, owners cannot change
queue        = "SCHEDULER_QUEUE"            # centre-managed: SCHEDULER_QUEUE | SCHEDULER_QUEUE_DEDICATED
max_monthly_tokens = 500_000_000   # 0 = unlimited

[cluster]                          # centre-managed: WHO submits the jobs
# Jobs run under the GROUP's cluster account, not the gateway operator's.
# ssh_user's authorized_keys on the cluster carries the matching public
# key, restricted with from="<gateway-ips>" + a forced-command wrapper
# (see "Per-group credentials" below).
ssh_user     = "lab-owner.owner"
ssh_key      = "~/.config/llm-gateway/keys/lab-owner-lab_ed25519"

[serving]                          # owner-managed via API
models       = ["glm-5.2", "qwen3.5-32b", "qwen3.5-7b"]
perpetual    = ["glm-5.2"]         # keep these warm 24/7 (chained jobs)
idle_timeout_minutes = 60          # for non-perpetual models

[placement]                        # owner-managed, validated by calculator
# each entry = one PBS job shape; models listed together co-host
jobs = [
  { models = ["glm-5.2"],                 nodes = 1, gpus = 8 },
  { models = ["qwen3.5-32b","qwen3.5-7b"], nodes = 1, gpus = 1 },
]
```

Model TOMLs stay as today (backend, context window, parsers, kv dtype);
groups reference them by name. A model TOML gains:

```toml
[resources]                        # feeds the capacity calculator
weights_gb        = 33             # measured at stage time
kv_gb_per_1k_tok  = 0.06           # measured from boot log (max_total_num_tokens)
min_gpus          = 1
mem_fraction      = 0.55           # share of GPU when co-hosted
```

### 2b. Per-group credentials (jobs under the OWNER's account)

Today every job submits as the gateway operator (CLUSTER_USER). For real
multi-tenancy each group's jobs must run under a cluster account the
group controls, so PBS accounting, fair-share, and file ownership are
theirs — without any password handling.

**Design: dedicated restricted SSH keypair per group.**

1. Centre generates a keypair per group at onboarding:
   `ssh-keygen -t ed25519 -f ~/.config/llm-gateway/keys/<group>_ed25519`
   (key lives only on the gateway hosts, mode 600).
2. The group owner installs the PUBLIC key in their own
   `~/.ssh/authorized_keys` on the cluster — standard self-service, no
   centre involvement in their credentials — **with restrictions**:
   ```
   from="GATEWAY_IP,GATEWAY_IP",command="~/llm-gateway-shell.sh",
   no-pty,no-agent-forwarding,no-X11-forwarding <key>
   ```
   `llm-gateway-shell.sh` is a forced-command allowlist we ship: it
   inspects `$SSH_ORIGINAL_COMMAND` and permits ONLY worker_submit /
   qdel / qstat / registry reads / pbsnodes. Even a leaked private key
   can then only manage LLM workers — not read files or open shells.
3. Gateway opens one SSH ControlMaster **per group** (socket
   `/tmp/llm-gateway-<group>.sock`); `SSHMaster` already encapsulates
   user/host/socket, so this is instantiation-per-group, not new code.
4. Key-at-rest hardening (deferred, not critical path): passphrase on the
   key + `systemd-creds encrypt` (TPM-backed on the gateway host) or a
   one-time interactive `ssh-add` into a gateway-owned ssh-agent at boot.
   Documented as ops runbook; plaintext-on-disk-mode-600 is the v2 floor,
   explicitly better than any password-based option (nothing to type, to
   leak, or to rotate on a schedule).

Kerberos/Centrify keytabs and Vault were considered and rejected for
now (ops weight >> benefit at 2-5 groups); revisit if this becomes a
centre service.

**Demo scope:** the demo group's `[cluster]` points at CLUSTER_USER with a
NEW dedicated restricted keypair (proves key selection + forced command
end-to-end); a real second account slots in by editing two TOML lines.

### 2c. Queue selection (SCHEDULER_QUEUE now, SCHEDULER_QUEUE_DEDICATED soon)

`[group].queue` — validated against a centre-managed whitelist in the
gateway config (`allowed_queues = ["SCHEDULER_QUEUE", "SCHEDULER_QUEUE_DEDICATED"]`). Flows to
`worker_submit.sh --queue`, overriding the model TOML's `[pbs].queue`.
Per-queue policy knobs live beside the whitelist:

```toml
[queues.SCHEDULER_QUEUE]
max_walltime   = "336:00:00"    # 14 d — perpetual = chained jobs
[queues.SCHEDULER_QUEUE_DEDICATED]
max_walltime   = "2160:00:00"   # placeholder until the queue lands;
                                 # perpetual mode may not need chaining here
```

The perpetual-mode logic reads max_walltime from this table, so when
SCHEDULER_QUEUE_DEDICATED arrives it's a config edit, not a code change.

### 3. Worker pool keyed by (group, model)

- Registry JSON gains `group` and `models` (list — one job can serve
  several). Routing: token → group → find ready worker for (group, model)
  → forward. Submit markers become `<group>__<model>.submitting`.
- `worker_submit.sh` gains `--project CODE` (from group TOML) and
  `--models a,b` (multi-model job). The gateway passes the group's PBS
  project through; **this is the line that makes each group's usage bill
  to their own code**.

### 4. Multi-model co-hosting on one job/GPU

One PBS job, N backend processes, each with its own port + registry entry:

- `worker.pbs` loops over the job's model list; for each, sources the
  backend launcher with that model's TOML and a **GPU memory budget**
  (`--mem-fraction-static` from `[resources].mem_fraction`).
- Two CUDA processes share one H200 by time-slicing — fine for inference
  (no MPS needed at this scale; add MPS later if p99 matters).
- Idle loop watches ALL processes; the job exits when every model has
  been idle past its timeout (or never, if perpetual).
- Registry: `<jobid>_<model>.json` per model so the gateway routes each
  model independently to its port.

### 5. Perpetual mode

- `perpetual = ["model"...]` in the group TOML →
  - worker submitted with walltime = 336 h (queue max),
  - idle backstop disabled for that job,
  - replacement loop treats it as always-eligible: successor submitted
    `replacement_lead_seconds` before walltime, forwards swap on ready
    (all machinery from v1 — only the eligibility rule is new).
- Effective result: a model stays warm across months with a ~0 s gap at
  each 14-day boundary (successor is ready before the old job dies).
- Guardrail: perpetual workers still killable via `llm-kill` / DELETE.

### 6. Usage tracking middleware

- Response path already flows through the proxy; add a post-response hook
  that extracts `usage` from the JSON body (non-stream) or the final SSE
  chunk (stream — SGLang needs `stream_options.include_usage`, which the
  gateway will inject if the client didn't ask; strip the extra chunk if
  the client didn't want it, Gotcha #24).
- Row written per request: (ts, token, user, group, model, prompt/completion
  /cached tokens, latency, HTTP status). SQLite insert is ~50 µs — no
  meaningful overhead at our request rates.
- Budget enforcement: cheap monthly-sum check per group on request entry;
  soft warn at 80 % (header `x-llm-budget-warning`), hard 429 at 100 %
  (configurable).

### 7. Delegated administration

**Recommendation: API-first delegation with role-scoped tokens, plus an
optional thin web page later.** Three options considered:

| Option | Effort | Fit |
|---|---|---|
| **A. Admin API + roles (recommended)** | ~3 days | Owners script/curl their management; matches HPC user culture; no new attack surface beyond the API |
| B. Web admin panel on the gateway | +3-4 days on top of A | Nice for non-technical owners; build only if asked |
| C. LDAP/OIDC integration with centre IdM | weeks | Overkill for 2-5 groups; revisit if this becomes a real service |

Admin API (all under `/admin/v1`, TLS + token, role-checked):

```
Centre admin (you):
  POST   /admin/v1/groups                     create group + pbs_project
  PATCH  /admin/v1/groups/{g}                 change project code, budget
  POST   /admin/v1/groups/{g}/owners          appoint owner
Group owner (scoped to own group):
  POST   /admin/v1/groups/{g}/users           add user
  POST   /admin/v1/groups/{g}/users/{u}/tokens   issue token (returns once)
  DELETE /admin/v1/groups/{g}/tokens/{prefix} revoke
  GET    /admin/v1/groups/{g}/usage?since=30d  rollup by user/model/day
  PATCH  /admin/v1/groups/{g}/serving         change models/idle/perpetual
  GET    /admin/v1/groups/{g}/capacity        run the calculator (below)
  GET    /admin/v1/groups/{g}/workers         list; DELETE to kill
```

Owner edits to `[serving]`/`[placement]` are validated by the capacity
calculator before being accepted (reject shapes that can't fit).

`gateway-admin` CLI wraps the same API so you keep the current workflow.

### 8. Capacity calculator

`gateway-admin capacity --group g` (and GET endpoint). Inputs: model
`[resources]` blocks, GPU inventory (141 GB/H200), group's job shapes,
expected concurrent users, target tok/s/user. Output per job shape:

```
job: qwen3.5-32b + qwen3.5-7b on 1× H200
  weights:        33 + 8 = 41 GB       (fits: 141 × 0.90 = 127 GB budget)
  kv budget:      127 − 41 − 6 act. = 80 GB → 32b: 55 GB ≈ 900k tok pool
  est. decode:    32b ≈ 40-60 tok/s single-stream (mem-BW bound est.)
  users @ 15 tok/s sustained: ~8 concurrent (32b), ~30 (7b)
  verdict: OK — bottleneck is 32b decode, not memory
```

Method: weights from disk size; KV/token from prior boot logs (SGLang
prints `max_total_num_tokens` — we persist it to the model TOML at first
boot); decode estimate = HBM bandwidth / active-bytes-per-token with a
0.5-0.7 efficiency factor, **calibrated against our own benchmarks/**
(we have GLM datapoints; each new model gets a bench row at onboarding).
Numbers are labeled as estimates; `bench_backend.py` remains the truth.

### 9. Suggested additional features (pick later)

- **Cache-aware sticky routing**: same user → same worker while its
  prefix cache is warm (big TTFT win for agentic clients). Cheap: hash
  token → preferred worker among ready set.
- **Scheduled warm-up**: cron pre-boots a group's models before working
  hours; pairs naturally with perpetual mode for cheaper "office-hours
  perpetual".
- **Model aliases**: `qwen-small` → current version; owners repoint
  without breaking clients.
- **Prometheus /metrics on the gateway** (requests, tokens, TTFT
  histograms per group/model) → centre Grafana; workers already expose
  sglang:* metrics.
- **Budget alerts**: email/webhook at 80 %/100 % of monthly tokens.
- **Audit log**: admin API actions logged per group (who issued which
  token, who changed serving config).
- **Queue-position endpoint** for cold boots (nicer client UX than
  opaque SSE keepalives).
- **Second cluster (the second cluster) as a placement target** once needed.

---

## Demo scope (proves the plan end-to-end)

**Goal**: two models — one larger, one smaller — co-hosted on **one H200
GPU in one PBS job**, both visible in OpenCode/Claude Code model pickers,
usage tracked per user, managed under a demo group.

**Model pair (verified on HF 2026-07-04; cross-family per demo goal):**

| Role | Repo | Weights | Why |
|---|---|---|---|
| Larger, family A | `google/gemma-4-31B-it` | bf16 ~62 GB | different family from Qwen; multimodal (image+text) |
| Smaller, family B | `Qwen/Qwen3.5-9B` | bf16 ~19 GB | nearest to requested "7B" (no 7B exists in Qwen3.5) |
| Also staged | `Qwen/Qwen3.5-27B-FP8` | ~28 GB | requested; alternative larger model / capacity-calc datapoint |

Demo job: 62 + 19 = 81 GB weights on one 141 GB H200 → ~40 GB KV pools
at 0.90 total budget (mem fractions ≈ 0.60 / 0.22). Both on SGLang (same
SIF as GLM). **Risks:** (a) Gemma repos are license-gated on HF — the
pulling account must have accepted Google's license; (b) gemma-4 arch
support in SGLang v0.5.14 to be confirmed at first boot — fallback is
`google/gemma-3-27b-it` (same family, proven arch) or swapping the larger
role to `Qwen/Qwen3.5-27B-FP8` and the smaller to gemma-4-4B if one
exists at implementation time.

**Demo storyline:**
1. Stage both models (datamover job, ~40 GB total).
2. `groups/demo-lab.toml` — pbs_project `PBS_PROJECT` (a second real
   project code can be swapped in when the centre allocates one; the
   `-P` plumbing is what's being demonstrated).
3. One job: `worker_submit.sh --group demo-lab --models qwen3.5-32b,qwen3.5-7b`
   → 1 node, 1 GPU, two SGLang processes, two registry entries.
4. OpenCode: both models appear in the picker next to glm-5.2; switch
   between them mid-session; requests route transparently.
5. Two demo users with distinct tokens; run traffic as both; show
   `gateway-admin usage --group demo-lab` per-user rollup.
6. Owner-token demo: issue/revoke a user token via the admin API without
   centre involvement.
7. Capacity calculator output for the demo job shape vs. measured bench.

## Implementation phases

| Phase | Deliverable | Est. effort | Depends on |
|---|---|---|---|
| **A** | SQLite store + v1 token migration + usage middleware + `usage` CLI | 1-1.5 days | — |
| **B** | Groups: TOMLs, token→group scoping, `-P` plumbing, (group,model) worker pool | 1.5-2 days | A |
| **C** | Multi-model co-hosting in worker.pbs + per-model registry + demo models staged | 1-1.5 days | — (parallel with A/B) |
| **D** | Admin API + role checks + gateway-admin wrappers | 1.5 days | A, B |
| **E** | Perpetual mode (eligibility rule on the v1 replacement loop) | 0.5 day | B |
| **F** | Capacity calculator (CLI + endpoint, calibrated) | 1 day | C benched |
| **G** | Demo assembly + docs (ONBOARDING for owners, GROUPS.md) | 1 day | all |

Total ≈ 8-9 working days. Phases A and C can start immediately and in
parallel; nothing blocks on external approvals except a real second PBS
project code (demo works without it).

## Decisions taken (2026-07-04)

- **Stay on PBS_PROJECT** for all demo groups; per-group `pbs_project` is
  a TOML field so a real code is a two-line edit at onboarding.
- **Per-group restricted SSH keypairs** (design in §2b) — key selection
  per group, no passwords anywhere; at-rest encryption is a documented
  hardening step, not critical path.
- **Queue is group-configurable** (§2c): SCHEDULER_QUEUE today, SCHEDULER_QUEUE_DEDICATED slot
  ready in the queue-policy table when the centre lands it.
- **Demo models**: gemma-4-31B-it + Qwen3.5-9B co-hosted; Qwen3.5-27B-FP8
  staged as well.

## Open questions / risks

1. **Gemma license gate** — `google/gemma-4-*` requires accepting
   Google's license on the HF account used for the pull; verify the
   cluster's HF token account has done so (else the datamover 403s).
2. **gemma-4 arch support in SGLang v0.5.14** — confirmed at first boot;
   fallbacks: gemma-3-27b-it, or promote Qwen3.5-27B-FP8 to the larger role.
3. **Queue policy on 336 h jobs on SCHEDULER_QUEUE** — allowed by limits; centre
   blessing for long holds assumed since we ARE the centre; SCHEDULER_QUEUE_DEDICATED will
   absorb perpetual workloads when it lands.
4. **Two processes/GPU under load** — time-slicing fine at demo scale;
   the calculator should flag shapes where both co-hosted models are
   expected busy simultaneously (p99 jitter).
5. **Usage rows for mid-stream disconnects** — SGLang reports usage only
   at stream end; accept small undercount.
