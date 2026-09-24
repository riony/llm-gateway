# llm-gateway: Super Admin Guide

**Audience:** HPC centre staff who operate the gateway itself, the person who
installs, deploys, and maintains the service across the primary/standby pair
and the cluster.

**Role:** Super Admin = `owner` of the `gateway-admin` group, or `dev` token.

---

## 1. Architecture overview

The llm-gateway is an on-demand inference proxy that sits between users
and H200 GPU compute nodes. It accepts OpenAI/Anthropic API requests, boots
model workers on the cluster via PBS, and proxies traffic through SSH tunnels.

### System diagram

```
                campus users
                          │  HTTPS :8443 (bearer + IP allowlist)
                          ▼
             ┌──────────────────────────────┐
             │  GATEWAY_HOST (PRIMARY)      │
             │  uvicorn + TLS               │
             │  IP-allowlist middleware     │
             │  FastAPI                     │ ◄──── gateway-admin CLI
             │  TokenStore (hashed JSON)    │       (token CRUD)
             │  WorkerRegistry              │
             │  UsageDB (SQLite WAL)        │
             │  SSH ControlMaster ──────────┼───┐
             └──────────────────────────────┘   │
                                               │ one persistent
   Standby gateway                          │ multiplexed SSH
   ┌──────────────────┐                        │ + dynamic -L forwards
   │ uvicorn :8443    │ ─── (own ssh master ───┤
   │ passive=true     │      to the GPU cluster;          │
   │ HA sync timer    │      routes-only)      │
   │ polls primary    │                        ▼
   └──────────────────┘        ┌─────────────────────────────┐
                               │ HEAD_NODE (head node)    │
                               │ sshd                        │
                               │ PBS server (qsub/qstat)     │
                               │ shared storage shared filesystem      │
                               │   state/workers/*.json      │
                               └─────┬───────────────────────┘
                                     │ PBS schedules
                                     ▼
                               ┌─────────────────────────────┐
                               │ compute node (the GPU cluster-gXX)     │
                               │ apptainer exec --nv         │
                               │ sglang.launch_server        │
                               │   --tp 1 (course-101 cohost)    │
                               │ writes shared storage registry JSON:  │
                               │   state/workers/$JID.json   │
                               │   {host, port, state, ...}  │
                               └─────────────────────────────┘
```

### Key design invariants

1. **Workers register themselves on shared storage.** A JSON file per PBS job under
   `state/workers/`. The gateway discovers workers by reading the filesystem
   over SSH; workers never call back to the gateway.
2. **Gateway ↔ cluster is one TCP connection.** SSH ControlMaster +
   `-O forward -L` per worker. No new ports opened in either direction.
   Self-heals via `ensure_alive()` if the connection drops.
3. **HA via shared state.** Both gateways read the same shared storage registry via
   their own SSH masters. A worker spawned by one is reachable from either.
4. **The primary owns all writes.** The standby refuses to submit workers
   (`passive=true`) but can route to existing workers. A sync timer pulls
   `tokens.json` + `groups/*.toml` from primary → standby every 60 seconds.

### Production topology

| Role | Host | Address | Service |
|------|------|---------|---------|
| Primary (active) | GATEWAY_HOST | `https://<gateway-host>:8443` | `systemctl --user llm-gateway` |
| Standby (passive) | STANDBY_HOST (workstation) | loopback only | `systemctl --user llm-gateway` |
| Cluster head | HEAD_NODE | SSH `<operator>@HEAD_NODE_IP` | sshd + PBS server |
| Worker registry | shared storage scratch | `/home/<operator>/CHECKOUT_ROOT/llm-gateway/state/workers/` | Shared JSON files |

---

## 2. Data flow

### Request lifecycle: cold start (streaming)

```
client                      gateway                      cluster
  │                           │                            │
  │ POST /v1/chat/completions │                            │
  │ Bearer token              │                            │
  ├──────────────────────────►│ auth.verify_request_ctx    │
  │                           │ IP allowlist middleware    │
  │                           │ extract model → ModelSpec  │
  │                           │ find_ready → None          │
  │                           │ proxy_with_coldstart_sse:  │
  │                           │   open SSE stream          │
  │◄──: gateway connected ────│                            │
  │                           │   ensure_ready_iter:       │
  │                           │     submit() ──────────────┼──► ssh: worker_submit.sh
  │                           │                            │    qsub → jobid
  │◄──: worker queued ────────│                            │
  │                           │     refresh registry       │
  │                           │     (every 5s)             │
  │◄──: loading model, 5s ────│                            │
  │◄──: loading model, 10s ───│                            │
  │   ... (~3–10 min)         │                            │
  │                           │     state == "ready"       │
  │                           │     open_forward:          │
  │                           │       localhost:<lport> ───┼──► ssh -O forward -L
  │◄──: worker ready, proxy ──│                            │
  │                           │   POST localhost:<lport>   │
  │                           │     /v1/chat/completions ──┼──► SGLang streaming
  │◄── data: {...} ───────────│◄── data: {...} ────────────┤
  │◄── data: [DONE] ──────────│◄── data: [DONE] ───────────┤
  │   close                   │                            │
  │                           │ UsageScanner.finish()      │
  │                           │   → SQLite INSERT          │
```

### Request lifecycle: warm path

When a worker is already `ready`, the fast path:

1. `auth.verify_request_ctx()`: validates bearer token, returns `(user, group, role)`
2. `find_ready(served_name, group)`: checks the registry cache for a ready worker
3. `_open_forward()`: reuses the cached SSH dynamic forward (or opens a new one)
4. `proxy_passthrough()`: httpx `stream=True` end-to-end, teeing bytes to `UsageScanner`
5. `UsageScanner.finish()`: extracts token counts from the response, writes to SQLite

### Auth pipeline

```
HTTPS request
   │
   ▼
[1] uvicorn TLS termination (RSA-4096 self-signed OR public CA cert)
   │
   ▼
[2] IP allowlist middleware (main.py)
   │   if cfg.allowlist_cidrs non-empty and client IP not in any CIDR
   │   → 403 {"error":"client IP not in allowlist"}
   ▼
[3] auth.verify_request_ctx(req, cfg)
   │   extracts: Authorization: Bearer *** OR x-api-key
   │   cfg.token_store.verify(token) → SHA-256 hash compare against tokens.json
   │     where revoked_at is None (active tokens only)
   │   falls back to cfg.bearer_tokens (dev plaintext list)
   │   → AuthCtx(user, group, role, token_prefix, label)
   │   401 on miss
   ▼
[4] route handler: model lookup + workers.find_ready + proxy
```

### Token accounting data flow

```
Request arrives
  → UsageScanner created with (user, group, token_prefix, model)
  → proxy feeds response bytes to scanner.feed(chunk)
  → scanner keeps head (64KB) + tail (128KB) of the stream
  → scanner.finish(status_code):
      extracts usage from whichever wire format:
        - plain JSON body       → body["usage"]
        - OpenAI SSE stream     → last data: chunk with "usage"
        - Anthropic stream      → message_start (input) + message_delta (output)
      INSERT INTO usage (ts, user, grp, token_prefix, model,
                         prompt_tokens, completion_tokens, cached_tokens,
                         latency_ms, status, jobid)
```

### Worker lifecycle

```
qsub worker.pbs
  → PBS schedules job on compute node
  → worker.pbs starts SGLang/vLLM inside Apptainer container
  → writes registry JSON: state="pending", host="pending"
  → SGLang binds to port, worker writes: state="ready", host=<ip>, port=<port>
  → gateway's refresh() (every 5s) picks up "ready" state
  → gateway opens SSH dynamic forward: localhost:<lport> → <host>:<port>
  → requests flow through the forward

Idle timeout (if idle_timeout_minutes > 0):
  → worker.pbs idle loop checks every 30s:
      busy = num_requests_running + num_requests_waiting > 0
          OR generation_tokens_total has incremented
  → if not busy for idle_timeout_minutes:
      write state="stopped" to registry
      cleanup
      remove registry file after 2s

Pre-walltime replacement (gateway background loop, every 60s):
  → for each ready worker with remaining walltime < replacement_lead_seconds:
      submit a successor (preserves group, cohost, perpetual settings)
  → new worker boots, registers "ready"
  → find_ready() prefers newest worker → new requests route to successor
  → old worker continues serving in-flight requests, then exits at walltime
  → gateway GCs the old forward when the worker leaves "ready"

Operator replacement, on demand (v0.3.43) — the same make-before-break, any time:
  POST /v1/admin/workers/<jobid>/replace[?drain_timeout_seconds=N]   (owner of the
  worker's group or superadmin; primary only; the worker must be "ready")
  → successor submitted with reason=replacement (exempt from max_workers_per_model)
  → 202 returned at once: {"old","new","phase":"booting",...}
  → phase booting : wait for the successor (cold_start_max_seconds; fails fast if
                    PBS ends the job) — the OLD worker is untouched until here
  → phase draining: forward swapped to the successor; the old worker gets no new
                    requests on this gateway; in-flight streams finish on it
                    (bounded by drain_timeout_seconds, default graceful_shutdown_seconds)
  → phase retiring: qdel + registry cleanup (DELETE path), then "done"
  → "failed": successor never became ready → old worker still serving, nothing lost
  GET /v1/admin/workers/<jobid>/replace shows the phase; /health.replacements lists all.
  Safe to trigger from a session that is served by that worker: its current stream
  finishes on the old forward and its next request lands on the successor.
  Use DELETE /v1/workers/<jobid> only when there must be NO overlap (it kills first).

  v0.3.44 hardening (external review 2026-09-17 + course-101 59192 -> 67384):
  → refused up front (409, nothing submitted) when the successor would QUEUE: a
    project at its GPU cap or no free node. Old + new must fit at once. course-101's
    replacement sat queued behind its own cap until the start deadline killed it.
  → cohost jobs: every model of the old job must be served by the successor (else
    409), and ALL of them must be ready before the reroute; the old job is one qdel.
  → <old jid>.replace marker in the shared registry dir: created exclusively (one
    replacement per job across all gateway processes, 409 otherwise); every gateway
    stops routing to the predecessor while it is draining/retiring. It expires on
    its own if the replacing gateway dies. A predecessor that is the ONLY ready
    worker keeps serving even while marked.
  → drain counts in-flight requests at the peers listed in [gateway] peer_health_urls.
  → retire = confirmed qdel: qstat must show the job E/F/X or unknown, qdel -W force
    if plain qdel leaves it running; unconfirmed → phase failed, predecessor routable
    again, registry untouched. DELETE /v1/workers/<jobid> returns 502 in that case.
  → status carries failed_at (the phase it failed in) and predecessor
    (untouched | still running; routable again | retired).
  → not covered: a hand-over while a replacement is BOOTING abandons it; the marker
    expires (cold_start_max_seconds + 300 s) and the successor stays as a duplicate
    in /health.duplicates. Do not deploy mid-replacement.

  v0.3.46 hardening (verification of v0.3.44, 2026-09-17):
  → ownership is a Postgres lease `replace:<old jid>` owned by a unique operation id
    (one compare-and-swap; an expired lease cannot go to two operations). No
    Postgres reachable → 409, not a guess. The file marker only steers routing and
    is removed only by the operation that wrote it.
  → draining and retiring are PUBLISHED (marker written + lease extended, 3 tries)
    before routing changes or the qdel; a failed publish fails the replacement.
  → the successor must be ready in one registry snapshot (never latched per model),
    stay ready through the drain, and be ready on a FRESH read right before the qdel.
    Otherwise: failed, predecessor keeps serving, successor qdel'd.
  → any failure before the predecessor's qdel cancels the successor (status field
    "successor"); a failure AT the qdel keeps both (the successor is serving).
  → submit claims (marker + lease) of every job are tracked and released when the job
    ends/holds/exits or all its models are ready (swept every replacement-loop tick),
    so a dead cohost boot no longer blocks its siblings for an hour.
  → capacity uses the job's real shape: launch TOMLs (toml_overrides), cohost
    gpus=max, cores and memory summed, and node memory is checked. Admission
    (warn/enforce) uses the same numbers, so would_refuse counts can change.
  → peer /health replies count only with HTTP 200, routing.inflight and process.pid.
  → still not covered: a blue-green hand-over on a PEER host during the drain (that
    host's draining instance is not visible through its /health).

  v0.3.47 (review of v0.3.46, 2026-09-17):
  → the successor takes NO traffic before cutover: held out locally and, through the
    booting marker ("new"), at peers — unless it is the only ready worker left.
    Cutover = draining published, then predecessor out, successor in, forwards swap.
  → rollback (failure before the predecessor's qdel): predecessor routable again at
    once, successor marked rolling_back (held out everywhere), drained here and at
    peers (bounded by drain_timeout_seconds), and only then qdel'd. Status shows
    successor "cancelled after drain" and successor_inflight_at_cancel.
  → every submit claim has its own id (marker "claim_id", lease owner
    <gateway_id>#<claim_id>); releasing a claim only ever removes that claim, and an
    explicit release stops the job-claim sweep from releasing it again.
  → successor readiness is one registry read per check, once per drain tick.

  v0.3.48 (review of v0.3.47, 2026-09-18) — a rollback now decides per case:
  → successor never served (not ready anywhere) → cancelled outright;
  → successor is the ONLY ready worker for a model (the predecessor died during the
    failed cutover) → KEPT and made routable: it is the service now;
  → rolling_back cannot be published, or this operation lost the replacement lease →
    successor KEPT and left running, status "left running: ..."; it shows up in
    /health.duplicates and an operator cancels it once traffic has moved. Cancelling
    a worker that peers may still route to is never the safer choice.
  → a claim whose marker write fails releases its submit lease instead of blocking
    boots for the lease TTL; a release attempts BOTH the marker and the lease and
    stays tracked (retried by the claim sweep) until both succeed.
  → `gateway-admin`/admin revoke by user applies the group filter inside the locked
    token-store transaction, so a token issued into another group mid-call is safe.

  v0.3.49 (review of v0.3.48, 2026-09-18):
  → a successor is cancelled outright ONLY with no evidence it ever served: never seen
    ready, nothing in flight here or at any peer, and every peer answered. "Missing from
    the registry" alone is not evidence — it takes the coordinated path.
  → "is there another worker?" is answered with the GROUP's routing scope (own group +
    consented providers). Another tenant's worker of the same model is not an alternative.
  → that check repeats every drain tick and once more immediately before the qdel: a
    predecessor that dies mid-drain leaves the successor in place, marked "kept: ...".
  → a published marker updates this gateway's own view at once, so routing does not act
    on the previous phase for a refresh interval.
  → claim cleanup survives a client disconnect: the marker and lease releases are shielded
    (they finish in the background), a claim with no job yet is tracked as `nojob:<model>`
    and swept, a cancelled sweep puts its claims back, and a marker delete that exits
    non-zero counts as a failure (the claim stays tracked and is retried).

  v0.3.53 (review of v0.3.49, 2026-09-18):
  → readiness of ANY model (a cohost successor readies them one by one) is recorded as
    first_ready_at and counts as evidence the worker served; and ownership of the
    replacement is confirmed immediately before EVERY cancellation, including the
    never-served one and the one after the drain.
  → a registry scrape that started before a publish can no longer land after it and
    restore the previous phase; a local marker removal is operation-scoped like the
    remote one.
  → a claim whose marker write may have landed (reply lost) has BOTH halves compensated
    — the owner-scoped marker and the lease — and stays tracked until both confirm.
  → synthetic cleanup keys (`nojob:<model>:<claim>`) are kept verbatim, so claims for
    models sharing a name prefix cannot collide.
  → a worker with no group is not an alternative for an explicit group (routing agrees).

  v0.3.54 (review of v0.3.53, 2026-09-18) — last of the replace series:
  → the Postgres-down fallback (marker-only claim) compensates like every other claim
    path: a marker whose write landed with the reply lost is removed, and the claim is
    tracked until that confirms.
  → a local removal record names the operation it removed, so an overlapping scrape that
    reports a DIFFERENT operation's marker keeps it (the remote rm is owner-scoped and
    leaves it alone; the local view now agrees). A removal with no operation given is
    still a blanket one.

  v0.3.55 (new generation models, 2026-09-21):
  → four ComfyUI builders added to the bridge, each matching the official ComfyUI
    workflow template and smoke-verified on an H200:
    qwen-image-2.1 (20B gen+edit, 2k — TextEncodeQwenImage21 dual-output node;
    1024² in 20s), z-image-turbo (6B, 8-step res_multistep; 1024² in 15s),
    hidream-o1 (8B unified T2I, MIT; 1024² in 10s), ltx-2.3 (22B audio+video,
    dev-fp8 + distilled LoRA → mp4 with AAC track; 768x512x97f in 20s).
  → dispatch is name-routed and additive: all existing model names resolve to
    their previous builders; new names pick the new ones.
  → ComfyUI on the shared shared storage cache upgraded 0.27.0 → 0.37.0 (qwen_image21 node
    support, PR #16400; tokenizers pinned into the transformers range).
  → no workers booted at release; the four models list on the endpoint, and the
    first request for one cold-boots it like any on-demand model.
```

---

## 3. Component breakdown

### Gateway Python modules (`gateway/llm_gateway/`)

| Module | Purpose |
|--------|---------|
| `main.py` | FastAPI app wiring. Lifespan hooks for SSH master, replacement loop, failover loop. Routes for `/v1/{chat/completions,completions,responses,messages,embeddings}`, `/v1/images/generations`, `/v1/video/generations`, admin endpoints, and `/v1/me/usage`. IP-allowlist middleware. TLS termination via uvicorn `ssl_certfile`. |
| `config.py` | TOML loader. Scans `models/*.toml` and `groups/*.toml` at boot. Group CRUD, serving config updates, model override writes. `GroupSpec` carries PBS project, queue, models, perpetual list, placement, idle timeout, walltime, budget, and per-model overrides. |
| `auth.py` | Bearer-token auth. Checks hashed `TokenStore` first, then dev plaintext list. Accepts both `Authorization: Bearer` and Anthropic `x-api-key`. Returns `AuthCtx(user, group, role, token_prefix, label)`. Role hierarchy: superadmin (owner of gateway-admin or dev) → project owner → project admin → member. |
| `tokens.py` | `TokenStore`. Tokens minted as `lgw_<32 url-safe chars>`, persisted only as SHA-256 hash + 12-char prefix. JSON file mode 0600. Atomic `tmp + replace()` write. Reload-on-change uses `(mtime_ns, inode, size)` fingerprint. |
| `admin.py` | `gateway-admin` CLI: `issue`, `revoke`, `list`, `show`, `purge-revoked`, `usage`. Plaintext token printed exactly once at `issue`. |
| `webadmin.py` | Browser admin console + REST admin API. Token management, usage reporting, group management, model overrides, worker policies, job history, HF token management, worker logs/PBS stats. `/admin` serves a single-page HTML console. |
| `workers.py` | `WorkerRegistry`. Reads shared storage registry via `find … -exec cat` per refresh (5s cache TTL). `ensure_ready()` (blocking) and `ensure_ready_iter()` (yields phase tuples for SSE keepalive). Per-served-name `asyncio.Lock` prevents concurrent qsubs. Submit-marker deduplication across HA gateways. Pre-walltime replacement loop. |
| `proxy.py` | HTTP proxy to the upstream. `proxy_passthrough` for warm path. `proxy_with_coldstart_sse` emits SSE comments during cold boot, then switches to real upstream stream. Dead-forward invalidation. Granular httpx timeouts (5s connect, 600s read). |
| `usage.py` | `UsageDB` (SQLite WAL) + `UsageScanner`. One row per completed request: user, group, token_prefix, model, prompt/completion/cached tokens, latency, status, jobid. `job_history` table tracks PBS job lifecycle events. Failure stance: accounting never breaks serving. |
| `ssh.py` | Async wrapper around SSH ControlMaster. `start()` daemonizes `ssh -MNf`. `exec_remote()`, `open_forward()`, `cancel_forward()`. `ensure_alive()` re-creates the master if `ssh -O check` fails. |
| `failover.py` | HA auto-failover loop. Passive standby polls primary's `/health`. Peer down for `promote_after_seconds` → self-promote. Peer healthy for `demote_after_seconds` → auto-demote (only if promotion was automatic). |

### PBS / cluster-side files

| File | Purpose |
|------|---------|
| `pbs/worker.pbs` | Generic worker script. Reads model TOML, sources `_backends/${BACKEND}.sh`, launches SGLang/vLLM. Writes `pending/ready/failed/stopped` to shared storage registry. Idle backstop uses active request count + token generation rate (not `request_success_total`). |
| `pbs/_backends/sglang.sh` | SGLang launcher. Apptainer exec with cleanenv, cache dirs, IB binds. Single binary `python3 -m sglang.launch_server`. |
| `pbs/_backends/vllm.sh` | vLLM launcher. Same public interface as `sglang.sh` via alias functions. Short-circuits Ray for single-node. |
| `scripts/worker_submit.sh` | Reads `[pbs]` from model TOML, qsubs `worker.pbs` with env vars. Used by `WorkerRegistry._submit()`. |
| `scripts/worker_stop.sh` | `qdel` + remove registry. `--all` kills everything. |
| `scripts/deploy.sh` | rsync workstation → cluster head. |

### Configuration files

| File | Location | Purpose |
|------|----------|---------|
| `config.toml` | `~/.config/llm-gateway/config.toml` | Gateway bind, cluster SSH, TLS, auth, failover, security |
| `tokens.json` | `~/.config/llm-gateway/tokens.json` | Hashed bearer token store (0600) |
| `models/*.toml` | repo `models/` | Per-model spec: weights, backend, PBS, backend_args |
| `groups/*.toml` | repo `groups/` | Per-group spec: PBS project, queue, models, serving policy |
| `usage.db` | `~/.config/llm-gateway/usage.db` | SQLite WAL, per-request usage + job history |

---

## 4. Service lifecycle

### Start / stop / restart

```bash
# Primary (GATEWAY_HOST)
ssh <operator>@GATEWAY_HOST 'systemctl --user restart llm-gateway'
ssh <operator>@GATEWAY_HOST 'systemctl --user status llm-gateway --no-pager'

# Standby (STANDBY_HOST, local)
systemctl --user restart llm-gateway
systemctl --user status llm-gateway --no-pager
```

### Health check

```bash
curl https://<gateway-host>:8443/health
# {"status":"ok","ssh_master":true,"role":"active","version":"0.3.1"}
```

- `status: "ok"`: gateway healthy, SSH to cluster connected.
- `status: "degraded"`: SSH master down; gateway serves API but can't submit/query workers. Self-heals on next request.
- `ssh_master: false`: investigate SSH (see troubleshooting section).
- `role: "active"`: primary, submits workers.
- `role: "passive"`: standby, routes only.
- `role: "active-promoted"`: standby that auto-promoted due to primary failure.

### Logs

```bash
# Primary
ssh <operator>@GATEWAY_HOST 'journalctl --user-unit llm-gateway -f --no-pager'

# Standby
journalctl --user-unit llm-gateway -f --no-pager

# Also check the log file (if logrotate is configured)
ssh <operator>@GATEWAY_HOST 'tail -100 ~/.local/log/llm-gateway.log'
```

### Code deployment

The source of truth is `<gateway-checkout>/` on the workstation.
The primary gateway (GATEWAY_HOST) auto-pulls from git every 5 minutes via cron
and auto-restarts. For the cluster head, use `deploy.sh`.

```bash
# 1. Push code to the cluster head (the GPU cluster)
bash <gateway-checkout>/scripts/deploy.sh

# 2. The primary (GATEWAY_HOST) auto-pulls from git every 5 min via cron.
#    For an immediate update:
ssh <operator>@GATEWAY_HOST 'cd <gateway-checkout> && git pull && systemctl --user restart llm-gateway'

# 3. If pyproject.toml changed (new deps):
ssh <operator>@GATEWAY_HOST 'cd <gateway-checkout>/gateway && ~/.local/bin/uv pip install -e ".[test]"'

# 4. Push to standby (local)
cd <gateway-checkout> && git pull
systemctl --user restart llm-gateway
```

### Git auto-pull pipeline

The primary gateway host (GATEWAY_HOST) has a cron job that runs every 5
minutes:

1. `cd <gateway-checkout> && git pull origin master`
2. If the pull changes files, restart the `llm-gateway` systemd service
3. A state file (`~/.config/llm-gateway/auto-pull.state`) tracks the last
   commit hash to avoid unnecessary restarts

This means **pushing to `master` is the deployment mechanism for the primary**.
The standby (STANDBY_HOST) does NOT auto-pull, update it manually.

---

## 5. Group management

Groups are the multi-tenancy unit. Each group = one project's, with
its own PBS project code, queue, model list, and token namespace.

### Create a group

```bash
# Via API on the primary
curl -X POST https://<gateway-host>:8443/v1/admin/groups \
  -H "Authorization: Bearer lgw_SUPERADMIN_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "<project-code>",
    "pbs_project": "<pbs-project-code>",
    "queue": "SCHEDULER_QUEUE",
    "ssh_user": "<operator>",
    "ssh_key": "",
    "max_monthly_tokens": 0,
    "models": ["qwen3.6-35b-a3b-fp8", "gemma-3-12b", "qwen3-4b"],
    "idle_timeout_minutes": 0,
    "walltime": "336:00:00",
    "placement": "cohost"
  }'
```

This creates `groups/<project-code>.toml` on the primary and hot-reloads it. The sync
timer pushes it to the standby within 60 seconds.

### List all groups

```bash
curl -H "Authorization: Bearer lgw_SUPERADMIN_TOKEN" \
  https://<gateway-host>:8443/v1/admin/groups | python3 -m json.tool
```

### Delete a group

```bash
curl -X DELETE https://<gateway-host>:8443/v1/admin/groups/<project-code> \
  -H "Authorization: Bearer lgw_SUPERADMIN_TOKEN"
```

The `gateway-admin` group cannot be deleted. Deleting a group does NOT revoke its
tokens, revoke them first.

---

## 6. Token management

Tokens carry `(user, group, role)`. The role determines what the token holder
can do:

| Role | Who | Can do |
|------|-----|--------|
| `owner` | Lecturer (project owner) | Issue admin/member tokens for own group, manage serving config, view group usage, stop workers |
| `admin` | TA (project admin) | Issue member tokens for own group, view group usage, stop workers |
| `member` | Student / researcher | Use the API, view own usage |
| `dev` | Super admin (dev token) | Everything (bypasses all checks) |

Tokens also carry an optional per-token `allowed_models` allow-list: empty =
unrestricted; non-empty = the token may request only those exact names (aliases
and/or raw served names), everything else returns 403. It is set at issue
(`gateway-admin issue --allowed-models a,b`, or the `allowed_models` field on
`POST /v1/admin/tokens`) and can be changed in place without re-issuing via
`gateway-admin set-models --prefix …` or `PATCH /v1/admin/tokens/{prefix}/models`.
It is a **convenience guardrail for member/student tokens, not a security
boundary**: while set it is enforced on *every* role (no superadmin/admin
bypass), but an owner/admin can clear it or mint a fresh unrestricted token —
the limit is the escape hatch, not that the list is ignored for them.

### Issue an owner token for a new lecturer

```bash
# CLI (on the primary)
gateway-admin issue \
  --user prof.<name> \
  --group <project-code> \
  --role owner \
  --label "<project>-owner"

# Output:
#   New token issued — copy NOW (will not be shown again):
#   lgw_XyZ...
#   user  : prof.goh
#   group : <project-code>  (role: owner)
```

### Issue a super-admin token

A super-admin token is an `owner` token for the `gateway-admin` group:

```bash
gateway-admin issue \
  --user <operator> \
  --group gateway-admin \
  --role owner \
  --label "admin-console"
```

### List / revoke tokens

```bash
gateway-admin list --user prof.goh              # one user's tokens
gateway-admin revoke --user prof.goh            # revoke all of user's tokens (asks 2× confirm)
gateway-admin revoke --prefix lgw_abc123        # revoke one token (asks 2× confirm)
gateway-admin revoke --user prof.goh --yes      # skip confirmation (scripted / known-safe only)
gateway-admin audit --last 20                   # show the last 20 token-mutation audit lines
gateway-admin purge-revoked --older-than 30d    # clean up old revoked tokens
```

> **v0.3.45: the store fails closed and is process-safe.** Revoking the last
> active token no longer opens the gateway (every request gets 401). If
> `tokens.json` becomes unreadable the gateway keeps its last good list (or
> answers 503 if it never read one) and every mutation refuses to write over
> the file: restore it from a backup, do not re-issue into it. The gateway and
> `gateway-admin` serialize writes with a flock on `tokens.json.lock`, so a CLI
> issue can no longer overwrite a revocation the web admin made at the same time.

> **Revocation guardrail.** `gateway-admin revoke` now lists the matching
> active tokens and requires a two-step confirmation (`yes` then `CONFIRM`)
> before it does anything, unless `--yes` is passed explicitly. Use this
> deliberately: a revoked token is unrecoverable (only its SHA-256 hash and
> 12-char prefix are stored) and the value is never re-showable. Before
> rotating a token, **issue the replacement first, copy its plaintext, then
> revoke the old one** — so you never strand a user mid-rotation.

### Audit trail

Every token mutation appends a durable JSONL line to
`tokens.json.audit` (mode 0600), independent of the gateway process.
This exists because `gateway-admin` run from a shell has **no**
connection to the gateway logger — without this file, CLI revocations
left zero trace. Each line:

```json
{"ts":"2026-08-13T19:44:56+00:00","actor":"cli:operator",
 "action":"revoke","user":"lecturer","prefix":"","count":1,
 "tokens":["lgw_EXAMPLE0001"]}
```

- `actor` is `cli:<os-user>` for CLI runs, or the issuing/revoking token's
  `user` (e.g. `<email>`) for console/API actions.
- `action` ∈ `issue | revoke | revoke_scoped | purge_revoked`.
- Webadmin HTTP mutations are also recorded with the caller's user.
- The audit file is created on the first mutation after this code deploys;
  historical revocations from before the change have no trail.

Read it with `gateway-admin audit` or `tail <tokens.json>.audit`. Back it up
with `tokens.json` (it lives beside it). Purge it only together with an
intentional, documented key rotation so the trail stays complete.

### Token store internals

- Tokens are `lgw_<32 url-safe base64 chars>` (36 chars total)
- Only the SHA-256 hash is persisted in `tokens.json` (mode 0600)
- The 12-char prefix is stored for human-readable identification in `list` output
- The plaintext is shown exactly once at `issue` time, never stored
- The store is mtime-cached: `verify()` re-reads the file iff the
  `(mtime_ns, inode, size)` fingerprint has changed since last load
- `gateway-admin issue/revoke` takes effect within one request, no restart needed
- Constant-time comparison (`hmac.compare_digest`) prevents timing leaks

### Sync tokens to standby

The HA sync timer pushes `tokens.json` to the standby every 60 seconds. For an
immediate sync:

```bash
scp ~/.config/llm-gateway/tokens.json \
    <operator>@GATEWAY_HOST:~/.config/llm-gateway/tokens.json
```

---

## 7. Monitoring

### Admin overview

```bash
curl -H "Authorization: Bearer lgw_SUPERADMIN_TOKEN" \
  https://<gateway-host>:8443/v1/admin/overview | python3 -m json.tool
```

Returns: all groups with budgets and usage, all tokens, usage rollup.

### Metrics dashboard

```bash
curl -H "Authorization: Bearer lgw_SUPERADMIN_TOKEN" \
  https://<gateway-host>:8443/v1/admin/metrics | python3 -m json.tool
```

Returns: per-model usage (requests, tokens, latency), per-user usage, worker
stats (total/warm/cold/by-group), group budgets, model backend info.

### Worker status

```bash
curl -H "Authorization: Bearer lgw_SUPERADMIN_TOKEN" \
  https://<gateway-host>:8443/v1/workers | python3 -m json.tool
```

### Worker policies

```bash
curl -H "Authorization: Bearer lgw_SUPERADMIN_TOKEN" \
  https://<gateway-host>:8443/v1/admin/policies | python3 -m json.tool
```

Shows each group × model policy with active worker status, GPU config,
placement, and overrides.

### Job history

```bash
curl -H "Authorization: Bearer lgw_SUPERADMIN_TOKEN" \
  "https://<gateway-host>:8443/v1/admin/jobs?limit=50" | python3 -m json.tool
```

Filters: `?group=<project-code>`, `?model=qwen3.6-35b-a3b-fp8`, `?state=stopped`.

### PBS view (from cluster head)

```bash
ssh <operator>@HEAD_NODE_IP 'source /etc/profile; module load pbs; qstat -u <operator>'
```

### Usage reports (CLI)

```bash
# By user, last 7 days
gateway-admin usage --by user --since 7d

# By model, for one group
gateway-admin usage --by model --group <project-code> --since 30d

# Merge usage from both gateways
gateway-admin usage --merge ~/.config/llm-gateway/usage.db \
                    --merge /path/to/standby-usage.db --since 7d
```

### Backend metrics (raw)

SGLang/vLLM expose Prometheus metrics on their port:

```bash
ssh <operator>@HEAD_NODE_IP \
  'curl -s http://<worker_host>:<worker_port>/metrics' | head -20
```

### SSH forward health

Monitor for dead SSH forwards (a known issue after master restarts):

```bash
ssh <operator>@GATEWAY_HOST \
  'journalctl --user-unit llm-gateway --since "1 hour ago" --no-pager | grep "tunnel gone"'
```

If you see "tunnel gone" or "invalidated dead forward" messages, the SSH
forward dropout fix is working, the gateway detects and invalidates dead
forwards automatically. No action needed unless requests are failing.

---

## 8. Adding a new model

### 1. Download weights to shared storage

```bash
# For UNGATED models — download on a compute node with shared storage access:
qsub -P PBS_PROJECT -q SCHEDULER_QUEUE -l select=1:ncpus=4:mem=50gb -l walltime=02:00:00 -I
# Then on the compute node:
hf download <org>/<model> --local-dir /MODEL_STORE/llm-models/<model-dir>

# For GATED models — ensure the HF token is set, then download manually:
HF_TOKEN=$(cat <gateway-checkout>/secrets/hf_token) \
  hf download <org>/<model> --local-dir /MODEL_STORE/llm-models/<model-dir>
```

### 2. Create a model TOML

Create `models/<model-name>.toml`:

```toml
[model]
name           = "qwen3.6-35b-a3b-fp8"
display_name   = "Qwen3.6 35B A3B FP8"
hf_repo        = "Qwen/Qwen3.6-35B-A3B-FP8"
parameters_b   = 35
dtype          = "fp8"
weights_dir    = "/MODEL_STORE/llm-models/qwen3.6-35b-a3b-fp8"

[backend]
name           = "sglang"
min_version    = "v0.5.14"
container      = "/usr/local/containers/sglang.sif"

[pbs]
project        = "PBS_PROJECT"
queue          = "SCHEDULER_QUEUE"
nodes          = 1
gpus_per_node  = 1
ncpus          = 12
mem            = "120gb"
walltime       = "336:00:00"

[backend_args]
tensor_parallel_size   = 1
max_model_len          = 262144
trust_remote_code      = true
gpu_memory_utilization = 0.40

[gateway]
idle_timeout_minutes   = 0
```

### 3. Commit and push (deploys to primary via auto-pull)

```bash
git add models/<model-name>.toml
git commit -m "feat: add <model-name> model config"
git push origin master
# Primary auto-pulls within 5 minutes and hot-reloads
```

### 4. Add the model to a group's serving list

```bash
curl -X POST https://<gateway-host>:8443/v1/admin/serving \
  -H "Authorization: Bearer lgw_SUPERADMIN_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"group": "course-101", "models": ["qwen3.6-35b-a3b-fp8", "gemma-3-12b", "qwen3-4b", "NEW_MODEL"]}'
```

### Backend selection

| Backend | Container | When to use |
|---------|-----------|-------------|
| `sglang` | `sglang.sif` | Default, faster decode, higher throughput, FP8 KV cache, multi-model cohost |
| `vllm` | `vllm.sif` | Fallback, use when a model has SGLang compatibility issues |

---

## 9. HA failover

The standby polls the primary's `/health` every 10 seconds. If the primary is
down for `promote_after_seconds` (default 90s), the standby auto-promotes
(`passive=false` at runtime) and starts submitting workers. When the primary
returns, it auto-demotes after `demote_after_seconds` (default 120s).

### Manual failover

```bash
# On the standby (STANDBY_HOST), flip to active:
sed -i 's/^passive   = true/passive   = false/' ~/.config/llm-gateway/config.toml
systemctl --user restart llm-gateway
```

### Failback

Reverse the above on the standby once the primary is healthy. Then restart the
primary:

```bash
ssh <operator>@GATEWAY_HOST 'systemctl --user restart llm-gateway'
```

### Write APIs during failover

Write APIs (`POST /v1/admin/groups`, `POST /v1/admin/tokens`, etc.) return
`409` on a passive gateway. A promoted standby accepts writes until it demotes.
When the primary returns and the standby demotes, any writes made during
promotion persist in the filesystem but new writes are blocked again. Sync
resumes from primary → standby.

---

## 10. TLS certificates

### Dual-cert setup (current production)

The gateway uses a public CA certificate (a public CA) for the campus domain
`<gateway-host>:8443`: clients do not need a `tls.crt` file.

For direct IP access, a self-signed RSA-4096 cert is also available; clients
must then be given the `tls.crt` file out-of-band.

> **NEVER overwrite `config.toml`**: always PATCH the `[tls]` section in place.

### Generate a new self-signed cert

**Use RSA-4096, not ED25519**: Bun's TLS stack (OpenCode) rejects ED25519
self-signed certs.

```bash
cd ~/.config/llm-gateway
openssl req -x509 -newkey rsa:4096 -nodes -days 3650 -sha256 \
  -keyout tls.key -out tls.crt \
  -subj "/CN=llm-gateway" \
  -addext "subjectAltName=DNS:<gateway-host>,DNS:GATEWAY_HOST,DNS:localhost,IP:127.0.0.1"
chmod 0600 tls.key && chmod 0644 tls.crt
systemctl --user restart llm-gateway
```

---

## 11. IP allowlist

Edit `~/.config/llm-gateway/config.toml`:

```toml
[security]
allowlist_cidrs = [
  "<tailnet-cidr>",     # VPN
  "<campus-cidr>",    # Campus
  "10.0.0.0/8",        # Internal
  "127.0.0.0/8",       # Loopback
]
```

Restart after changes. Bearer auth still applies; this is defense-in-depth.

---

## 12. Troubleshooting

### Gateway is up but `/health` reports `ssh_master: false`

The ControlMaster died. `ensure_alive()` should self-heal on the next request,
but you can force it:

```bash
ssh <operator>@GATEWAY_HOST 'systemctl --user restart llm-gateway'
```

If the master still fails, check stale sockets and inbound SSH:

```bash
ssh <operator>@GATEWAY_HOST 'ls -la /tmp/llm-gateway-master.sock; \
                              ssh -o BatchMode=yes <operator>@HEAD_NODE_IP hostname'
```

A "WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!" means the head node's host
key rotated, refresh known_hosts:

```bash
ssh <operator>@GATEWAY_HOST \
  'ssh-keygen -R HEAD_NODE_IP && ssh-keyscan -H HEAD_NODE_IP >> ~/.ssh/known_hosts'
```

### A request hangs

Check whether the gateway is in cold-start vs stuck:

```bash
curl -H "Authorization: Bearer lgw_TOKEN" \
  https://<gateway-host>:8443/v1/workers | python3 -m json.tool
```

- `state=pending` → cold start in progress (~3 min warm, ~10 min cold). Wait.
- `state=ready` but request hangs → SSH forward may be broken. Check gateway
  logs for "invalidated dead forward" messages. The gateway should self-heal
  on the next request. If not, restart the gateway.
- Check the worker's SGLang log:

```bash
# Via API
curl -H "Authorization: Bearer lgw_TOKEN" \
  "https://<gateway-host>:8443/v1/admin/workers/<jobid>/logs?lines=200"

# Or directly on the head node
ssh <operator>@HEAD_NODE_IP 'tail -100 ~/worker_<jobid>.vllm.log'
```

### A worker died early ("state=failed")

```bash
ssh <operator>@HEAD_NODE_IP \
  'tail -200 ~/worker_<jobid>.vllm.log | grep -E "ERROR|Traceback|RuntimeError" | head -40'
```

Common patterns:
- `torch._inductor.graph._compile_to_module` deadlock → vLLM CUDA graph bug.
  Use `enforce_eager=true` or switch to SGLang.
- `CUTLASS FP8 MoE backend is disabled` → leave `--moe-backend` unset (auto).
- `Failed to infer device type` → ran the apptainer probe on a CPU node.

### Stale `.submitting` files blocking job submission

If a gateway crashes mid-submit, the `.submitting` marker file lingers and
prevents new submissions. The TTL (cold_start_max + 60s) should self-clean,
but you can force it:

```bash
ssh <operator>@HEAD_NODE_IP 'rm <gateway-checkout>/state/workers/*.submitting'
```

### Stale worker registry files

If a job exited but the registry JSON lingers:

```bash
ssh <operator>@HEAD_NODE_IP 'ls <gateway-checkout>/state/workers/'
ssh <operator>@HEAD_NODE_IP 'rm <gateway-checkout>/state/workers/<jobid>.json'
```

### Token reload not taking effect

The store uses `(mtime_ns, inode, size)` fingerprint, atomic writes always
change the inode. If it somehow doesn't take effect:

```bash
gateway-admin list --all -v | head -20    # verify the file is correct
ssh <operator>@GATEWAY_HOST 'systemctl --user restart llm-gateway'  # force reload
```

### Allowlist blocking a legitimate client

```bash
ssh <operator>@GATEWAY_HOST \
  'journalctl --user-unit llm-gateway -n 100 --no-pager | grep "denied"'
```

Add the user's subnet to `[security].allowlist_cidrs` and restart.

### Campus web filter blocks `Host: 127.0.0.1`

The gateway proxy uses `http://localhost:<port>` (not `127.0.0.1`) for upstream
requests because the campus web filter MITMs HTTP traffic with `Host: 127.0.0.1`.
This is already fixed in `proxy.py`: no action needed.

### SGLang omits usage from streaming responses

SGLang requires `stream_options.include_usage=true` in the request body to
include token counts in streamed responses. The gateway's `UsageScanner`
handles this by parsing the tail of the stream. If usage shows 0 for streaming
requests, ensure the client sends `stream_options: {"include_usage": true}`.

---

## 13. Example: a co-housed model group (course-101)

### Group TOML (`groups/course-101.toml`)

```toml
[group]
name               = "course-101"
pbs_project        = "PBS_PROJECT_COURSE"
queue              = "SCHEDULER_QUEUE"
max_monthly_tokens = 0               # unlimited

[cluster]
ssh_user = "<operator>"
ssh_key  = ""

[serving]
models              = ["qwen3.6-35b-a3b-fp8", "gemma-3-12b", "qwen3-4b", "qwen3-embedding-0.6b"]
perpetual           = ["qwen3.6-35b-a3b-fp8"]
placement           = "cohost"
idle_timeout_minutes = 0             # always-on
walltime            = "336:00:00"    # 2 weeks

[serving.model_overrides."qwen3.6-35b-a3b-fp8"]
gpu_memory_utilization = 0.40
max_model_len = 262144

[serving.model_overrides.gemma-3-12b]
gpu_memory_utilization = 0.38
max_model_len = 32768

[serving.model_overrides.qwen3-4b]
gpu_memory_utilization = 0.18
max_model_len = 32768

[serving.model_overrides."qwen3-embedding-0.6b"]
gpu_memory_utilization = 0.15
max_model_len = 8192
```

### Key design decisions for course-101

1. **Cohost placement**, all 4 models on 1× H200. SGLang allocates
   `gpu_memory_utilization × free_memory` per model, cascading (largest first).
2. **Perpetual qwen3.6**, pins the cohost job 24/7 so students never see a
   cold start for the primary model.
3. **336-hour walltime** (2 weeks) with automatic pre-walltime replacement.
   The gateway submits a successor ~15 min before expiry.
4. **No budget**, course-101 has unlimited tokens. The super admin can set a
   monthly budget via `max_monthly_tokens` if needed.
5. **PBS project `PBS_PROJECT_COURSE`**, the course's HPC billing code.

### Instructor tokens (as of Aug 2026)

| User | Role | Group |
|------|------|-------|
| gateway operator | owner | course-101 |
| course owner | owner | course-101 |
| course instructor | admin | course-101 |
| course coordinator | admin | course-101 |
| course instructor | admin | course-101 |

---

## Further reading

- [Group Administrator Guide](INSTRUCTOR_GUIDE.md)
- [Student / end-user Guide](STUDENT_GUIDE.md)
- [course-101 Deployment Report](SUPERADMIN_GUIDE.md), technical deployment details & benchmarks
- [Architecture](ARCHITECTURE.md), full system design
- [Operations](OPERATIONS.md), day-to-day ops commands
- [Gotchas](GOTCHAS.md), known pitfalls and fixes
- [Configuration](CONFIGURATION.md), full config reference
- [Client Apps](CLIENT_APPS.md), supported front-end applications
