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
                               │ compute node (nodeXX)       │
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
  → retire = confirmed qdel: qstat must show F/X or an explicit Unknown Job Id.
    E means still exiting, not ended. Since v0.6.7 the stop path waits
    over a 240 s grace window after a normal delete (the last read can take 20 s).
    It never escalates to qdel -W force: PBS can
    enter E between even a fresh state read and dispatch. A job still active at
    the deadline stays unconfirmed and needs investigation.
    PBS confirmation has a 300 s deadline, followed by up to 5 s of local SSH
    cancellation cleanup. Ownership/registry reads and registry cleanup have
    separate timeouts, so 300 s is not an end-to-end HTTP response deadline.
    SSH failures return stopped=false, HTTP 502, with the failing step.
    A lost reply may still mean PBS accepted qdel.
    Registry and forwards remain until termination is confirmed. If cleanup alone
    times out, job_ended=true and cleanup_pending=true distinguish that case.
    The v0.5.3 retirement rules below keep a failed predecessor excluded.
  → status carries failed_at (the phase it failed in) and predecessor
    (untouched | still running; routable again | retired).
  → not covered: a hand-over while a replacement is BOOTING abandons it; the marker
    expires (cold_start_max_seconds + 300 s) and the successor stays as a duplicate
    in /health.duplicates. Do not deploy mid-replacement.

  v0.5.3 — a failure AFTER the cutover (2026-10-19, default-group-small 67357 -> 88963: the
  successor served, then an SSH call in the retire step timed out):
  → the predecessor is NOT made routable again: it stays excluded on every gateway (a
    `retire_failed` marker, 24 h) and the successor is kept. Status: failed_at=retiring,
    failed_step (retire:readiness | retire:publish | stop:refresh | stop:precheck | stop:qdel |
    stop:confirm | stop:cleanup), qdel_attempted_at
    (a qdel may have reached PBS even when the call timed out), retire_pending=true; the
    failure is logged with its traceback.
  → do NOT POST .../replace again: it is refused (409), because a new replacement would
    boot ANOTHER successor. Finish the existing one:
      POST /v1/admin/workers/<old jobid>/retire[?drain_timeout_seconds=N]   (same auth)
    → 202; the successor must be ready NOW (else 409, nothing changes); retiring is
      published, the predecessor drains here and at the peers, then a confirmed qdel;
      a job PBS already ended counts as stopped. Never submits anything.
    → poll GET /v1/admin/workers/<old jobid>/replace (kind=retire). A retire that fails
      stays parked the same way and can be retried. 404 = nothing to finish.
  → after a gateway restart the `retire_failed` marker still names the successor, so
    retire works from any gateway within its 24 h; after that the predecessor (if it is
    still running) becomes routable again and an ordinary DELETE or replace applies.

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
  → ComfyUI on the shared cache upgraded 0.27.0 → 0.37.0 (qwen_image21 node
    support, PR #16400; tokenizers pinned into the transformers range).
  → no workers booted at release; the four models list on the endpoint, and the
    first request for one cold-boots it like any on-demand model.

  v0.3.56 (generation stabilization, 2026-09-24; external review of v0.3.55):
  → /v1/models entries carry "type" and, for non-text models, "capabilities":
    operations (text-to-image / text-to-video / image-to-video / transcription /
    embeddings), output media type and container, and per-parameter handling
    (fixed, adjustable with a default, or not accepted). Derived from the code that
    dispatches the request, so the contract cannot drift. Aliases carry their
    target's capabilities. Per-token model filtering is unchanged (exact ids).
  → an operation a model does not implement is refused with 400 BEFORE any worker
    boot, image upload or job submission. LTX-2.3 image-to-video (v0.3.55 sent it
    to the old LTX-2B graph) and native-video image-to-video (the image was
    silently dropped) are refused; ltx-video and wan2.2 image-to-video are kept.
  → LTX-2.3 runs a fixed, distilled 8-step schedule; this is now a named constant,
    advertised as fixed. Video submit responses report "effective_parameters",
    "output" and "notes" (e.g. a requested steps value that was not applied, the
    wan 768x512 -> 1280x704 remap). Existing models keep their defaults.
  → video poll responses carry "media_type" per item and at the top level, sniffed
    from the bytes (LTX-2.3's MP4 arrives under ComfyUI's "images" key).
  → /health reports the runtime fingerprint (gateway/runtime-fingerprint.paths):
    code_fingerprint_started (what this process loaded), runtime_fingerprint (the
    runtime files on disk now, so hot-reloaded model changes show), and
    restart_pending. The repository SHA stays as provenance. scripts/ops/
    llmgw-version-skew compares fingerprints (SHA fallback for older gateways).
  → the bundled generation client (scripts/<agent-plugin>, identical to the
    an internal agent plugin copy) discovers models from the metadata, never invents a model,
    refuses unsupported image-to-video before submitting, omits a fixed steps value,
    and keeps MP4 as MP4 (only animated WebP is transcoded).

  v0.3.57 (access and evidence fixes, 2026-09-25; external review of v0.3.56):
  → video polling (GET /v1/video/tasks/{id}) and content (…/content) now
    authenticate, resolve the requested name under the token's exact-name ACL and
    the group's aliases, require a video model, and pick the worker in the caller's
    group or its consented shares -- before either backend is chosen. Before this,
    native-video polling (hunyuan-video-1.5) returned a finished video to ANY
    caller that knew the task id, with no token, from any group's worker (present
    since native video was added; no native worker was running at release). The
    content endpoint now works for an authorised caller (it answered 400 to every
    authenticated request).
  → an advertised alias (e.g. studio-video) now polls like it submitted; the
    canonical target stays refused for an alias-only token.
  → an omitted width/height/num_frames resolves from the same table /v1/models
    advertises. wan2.2 advertised 121 frames while an omitted value submitted 97;
    97 (what requests have always received) is now advertised.
  → /health: fingerprint_error names any failed measurement (including a startup
    code fingerprint that was never captured), and checkout_sha is the checkout's
    HEAD now (git_sha stays the process's start commit). llmgw-version-skew reports
    a failed measurement as UNKNOWN (new exit 3), never OK via the SHA; the SHA
    fallback is only for gateways that predate the fields.
  → bundled client: media_type is the saved file's type (video/mp4 after a WebP
    transcode); source_media_type keeps the gateway's.
  → CI: the Postgres job also runs the 11 lease and 8 registration tests and fails
    if any database test is skipped. The DB tests refuse to run unless
    LLMGW_TEST_DB_DISPOSABLE=1 (loopback also reaches the real replica and
    primary) and refuse a password in LLMGW_TEST_DSN (that guard never fired).

  v0.3.58 (/health bounded, 2026-09-27; incident 2026-09-26 10:11-10:28):
  → the the GPU cluster head stopped accepting SSH sessions for ~15 min. /health awaited the
    SSH master check (<= 10 s) and a registry refresh over SSH (queued behind the
    replacement loop's stuck scrape, <= 30 s). GATEWAY_HOST's watchdog (3 probes x 15 s)
    restarted the healthy primary 5 times in 14 min, each restart refusing
    connections briefly, and the standby's failover probe (5 s) promoted it to
    active for 16 min. The usage ledger recorded no failed requests, but completed
    requests fell to 6 in 10:10-10:20 and rose to 117 in 10:30-10:40.
  → /health now never waits on the cluster: it reports the SSH master from a
    background probe (every 15 s, bounded at 10 s) and duplicates from the last
    registry snapshot, with their ages under "cluster": ssh_master,
    ssh_checked_age_s, ssh_error, registry_snapshot_age_s. "status" is still
    "degraded" when the last probe failed; the HTTP status stays 200, so the
    watchdog restarts only a process that does not answer, and failover promotes
    only when the primary itself is unreachable. New loop on /health: ssh_probe.
  → "replacement_loop tick error" and the startup orphan-marker sweep log the
    exception's repr (a TimeoutError's text is empty; the log line was blank).
  → the SSH master check kills and reaps its `ssh -O check` child when cancelled
    (shutdown cancels an in-flight probe after 5 s, inside the check's own 10 s;
    before, the child outlived the task -- external review 2026-09-27).

  v0.3.59 (read-only admission preflight; three-valued admission, 2026-09-28):
  → every admission check is allowed, refused or UNKNOWN. A PBS read that failed,
    returned nothing or did not parse, a registry snapshot that could not be
    refreshed, or an unreadable launch TOML makes the checks that need it unknown:
    never a refusal, never verified capacity. Before, empty PBS output returned
    ok=True, an unparseable job list counted 0 GPUs in use ("within cap"), and an
    unparseable node list read as "no free node" (a refusal in enforce mode).
  → owner decision 2026-09-28: an unknown verdict SUBMITS in every mode and is
    counted separately (/health admission.unknown, admission.unknown_policy =
    "submit"); a boot that then queues is cancelled by the start deadline. A
    verified refusal still wins over an unknown. The board shows the count.
  → every capacity consumer (the preflight, admission, the replacement guard)
    evaluates the group the submit is actually made for: a boot with no group
    resolves to the default group exactly as the submit does; only with no default
    group, the model TOML's own [pbs] project and queue.
  → a registry read that failed or raised is an unknown ceiling (never a refusal on
    the last-good cache refresh() falls back to, never a 500), and the capacity
    checks are still evaluated, so a verified refusal still wins. Malformed nested
    PBS values (a running job's GPU count, a node's resources, a null job entry)
    make the affected check unknown instead of counting as 0 or as a missing node.
    Likewise a registry read that succeeded as a command but did not read every
    record (a malformed chunk, a [] / null record, a field that does not convert,
    an unreadable file whose last-known entry was carried forward) is not verified
    evidence: the ceiling is unknown for the models it may affect (all, when the
    record cannot be attributed). Carried entries stay routable, and one corrupt
    registry file no longer aborts the whole refresh.
  → a replacement whose capacity is unknown proceeds (make-before-break: the
    predecessor serves until the successor is ready); only a verified refusal
    stops it with "would queue".
  → GET /v1/admin/capacity?model=<name>[&group=<group>] -- the preflight: what a
    cold boot would be told now, from the same verdict the submit path uses.
    Returns decision, each check with its detail, the job shape (cohost: max GPUs,
    summed cores and memory), the project's cap and GPUs in use, the queue and
    node constraints and the suitable nodes, and every source with ok/error/at.
    Reads only (qstat -Bf, qstat -f -F json, pbsnodes, the registry scrape --
    without refresh()'s mirror, history finalization, forward clean-up or log
    copy); never submits, cancels or changes a job; never touches the counters.
    A configured boot_start_deadline_seconds = 0 is reported as "no backstop". Group admins:
    their own group; superadmins: any. Example:
      curl -sk -H "Authorization: Bearer $TOKEN" \
        "https://127.0.0.1:8443/v1/admin/capacity?model=hunyuan-video-1.5"
  v0.3.60 (enforce readiness, 2026-09-28; external review of live v0.3.59; admission stays warn):
  → split shape: worker_submit.sh runs a single-model 1 x 8-GPU job as 2 x 4 (half
    the cores and memory per chunk) when no whole node is free but two half-free
    nodes are. Admission now evaluates that alternative (queue-aware) and chooses the
    launch shape; the submit passes it to the launcher (--force-split / --no-split),
    so what admission allows is exactly what is submitted. A pinned host never
    splits (the launcher rejected 1 host for 2 chunks). With capacity unknown, or
    neither shape fitting, no flag: the launcher's own probe decides as before.
  → queued-boot deadline, independent of the request: every job the gateway submits
    carries LLMGW_SUBMITTED_BY in its PBS environment, and the active gateway sweeps
    every replacement-loop tick: a marked job queued longer than
    boot_start_deadline_seconds (by PBS's own qtime) is qdel'd, and counted only when
    PBS confirms it left the queue. Covers replacements, disconnected clients, jobs
    adopted by a later request, and restarts. Unmarked jobs (manual worker_submit.sh,
    benchmarks, downloads, and anything queued before v0.3.60) are never touched. An
    unconfirmed cancel is reported and retried; an unreadable PBS is best effort and
    visible (/health admission.boot_deadline: last_sweep, cancel_failures). Applies
    to course-101's future boots too: a queued boot whose request went away is now
    cancelled after 300 s instead of lingering.
  → registry issues: the verdict decides on every issue (admission.affected), not
    the first 20 displayed.
  → per-group opt-out: [gateway] admission_opt_out_groups = ["course-101"] (gateway
    config; the group's own TOML is not touched). An opted-out group is never
    refused by enforce -- its would-be refusals are logged and counted as in warn --
    and the background sweep never cancels its jobs; the request-path deadline it
    has had since v0.3.40 still applies. Shown on /health admission.opt_out_groups
    and in the preflight ("opted_out"). Read at start: set it before a handover.
  v0.3.61 (preflight group answer, 2026-10-02):
  → GET /v1/admin/capacity?model=M&group=G, asked by a superadmin about a group G
    that neither serves nor routes M, now answers for G: refused, check "not_served"
    (a G token's request is refused 404 at the group gate; nothing is submitted).
    Before, it evaluated the default-group boot only a superadmin's own request
    makes (live check 2026-09-29: "qwen3-4b for lab-a" read "allowed"). Omitting
    group=, or naming the caller's own group, still shows the superadmin's own boot.
  v0.3.63 (replacement-loop storm fix, 2026-10-07; renumbered from 0.3.62 — the parallel release track holds that number):
  → two defects behind the 10-03..07 duplicate storm (job 68707's cohost successors:
    80 queued duplicates). (a) the Postgres workers upsert never refreshed
    started_at / walltime_seconds, so a REQUEUED job (same jobid, new STARTED_AT)
    kept its pre-requeue start in the DB forever; in enforce mode the replacement
    loop computed an expiry already in the past and submitted a successor every
    marker TTL. (b) the loop's duplicate guard was the time-limited submit
    marker/lease alone, which a successor queued behind a scheduler limit (the
    1-GPU project cap here) outlives. Now: the upsert refreshes both fields on
    conflict (empty/zero never clobbers), and the pre-walltime loop defers to
    find_inflight_job — the PBS-is-the-authority guard the request path has had
    since v0.3.36; a failed or raising query stays tolerant. Live repair 10-07:
    4 stale DB rows corrected to the true 09-30 start, 80 duplicates qdelled.
  v0.3.64 (request priority, 2026-10-07; developed and reviewed as v0.3.62; shipped in
    observe -- docs/REQUEST_PRIORITY.md):
  → [priority] in the gateway config. When a worker is full, waiting requests start
    by priority instead of arrival: per (group, user, model) a score of weighted
    tokens that halves every hour (+20k per request in flight, charged when the
    priority is decided) maps to 20/15/10/5/0 at <100k/100k/1M/10M/100M for users,
    +10 for token roles owner/admin/dev, 100 always for permanent identities:
    permanent_users names on SUPERADMIN tokens only, or permanent_tokens prefixes.
  → finished requests count from ledger records, each once by (writer host, record
    id): this host's ledger every 2 s, Postgres (both gateways) every 30 s and on
    promotion (a full, paged pass over the window every 10 min), merged -- never
    cleared, so a lagging mirror only delays; late records add their decayed share in
    any order; pruning runs from the loop every minute. Shared reads
    are bounded and never block local accounting ([priority] history_host = the
    standby's local replica). Usage-less responses are estimated, persisted in this
    host's ledger file (hand-overs keep them; not mirrored) and counted; a request
    that never reached a worker costs nothing (/health priority.accounting).
  → workers register priority_scheduling through Postgres too (schema v5; the
    mirror re-applies the schema on every connect).
  → the WORKER decides what a request carries: a worker that registered
    priority_scheduling always gets the gateway's value (the level in enforce for a
    listed group's worker and a model in [priority].models, else the neutral 20), so
    no client chooses its own priority, also after a rollback; elsewhere a client
    value from an in-scope caller is replaced by 20. course-101 (opted out) is never
    scored or changed. observe: scored and counted only; enforce: levels + new
    workers of the listed models launch with --enable-priority-scheduling
    (preemption threshold 50: only permanent requests pause running ones).
  v0.3.65 (standby SSH under OpenSSH 10, 2026-10-08):
  → [cluster] ssh_config_file = "~/.ssh/config" makes every gateway ssh use `-F` that
    file only. The STANDBY_HOST standby's sandboxed user unit runs in a user namespace
    mapping only uid 1000; after the 10-02 Ubuntu 26.04.1 upgrade OpenSSH 10.2 rejects
    the root-owned /etc/ssh/ssh_config.d/20-systemd-ssh-proxy.conf there ("Bad owner
    or permissions") and exits 255 before connecting -- the standby had no cluster SSH
    from 10-02. Unset (GATEWAY_HOST) = unchanged. A failed master start now logs ssh's own
    error and /health cluster.ssh_error shows it ("...; last start: rc=255: ...").
  v0.3.66 (failover guard + durable priority estimates, 2026-10-11):
  → a standby promotes itself only if it reaches the cluster: fresh OK SSH-master probe
    AND a bounded remote round trip (`true`, 10 s) at promotion time (`ssh -O check`
    alone only proves the local master). Otherwise held, logged once per kind, retried
    every tick, shown on /health failover {armed, promoted, held, remote}.
  → request-priority estimates are copied to Postgres (schema v6 priority_estimates,
    keyed (src_gateway, src_id)) by the mirror queue AND a 60 s reconcile (inserts what
    the mirror lacks for the six-hour window: queue drops, outages, pre-upgrade rows),
    read back by the shared pass; the reconcile pages through the whole window and
    reports success only when every page is confirmed. Exposure = since the last
    confirmed reconcile (60 s is the interval, not a bound). /health: estimates_durable
    vs estimate_mirror {pending, pages, ok, last_ok_at}; backfill and parity cover the
    table.
  → scripts/ops/llmgw-renew-tls (+ gateway/systemd llmgw-renew-tls.{service,timer},
    llmgw-tls-check.{service,timer}; NOT installed by a deploy): daily. Every run first
    checks the gateway SERVES the installed certificate (a failed hand-over stays red on
    every later run). On the standby it renews the `tailscale cert` pair under 21 days:
    eligibility first (the checkout contains the highest vX.Y.Z tag and its runtime files
    on disk match that tag by runtime fingerprint -- docs-only commits fine, runtime
    edits refused), then validate, archive, install, hand over, verify the served
    fingerprint. On GATEWAY_HOST `--check-only` alarms on the commercial *.<your-domain>
    (renewed by its buyer) and on a served/installed mismatch. Any failure marks the unit
    failed -- connect that to a monitored alert channel before relying on the timers.

  v0.4.0 (per-group submit identity, 2026-10-15; OFF until a group sets it):
  → a group with `[cluster] submit_mode = "identity"` has its PBS jobs submitted and
    cancelled as its OWN cluster account (`ssh_user`) with a gateway-generated key
    (`ssh_key`) that the account pins to one forced command,
    scripts/cluster/llmgw-submit-shell --group <g>, in the read-only tree
    /usr/local/llm-gateway. The command reads its binding (group, account, project,
    queue, models, walltime cap, idle minutes, key id) from
    <tree>/etc/groups/<g>.json, published by the gateway's own account, and accepts
    only whoami / submit / qdel / qstat (this group's gateway jobs) /
    registration-secret. It refuses to run when the account could write anything it
    trusts, when it runs as another account, or when ~/.llm-gateway is not 0700.
  → every job submitted that way has its identity (group, account, key id, claim id)
    persisted before the jobid is returned (SQLite + Postgres schema v7
    job_identities, first write wins; also in the job's Variable_List). Every cancel
    path (request deadline, background deadline sweep, DELETE, replace rollback and
    finish, standby after adoption) uses THAT identity -- whatever the group's config
    says now, enabled or not -- through a master whose forced command first answers
    `whoami` with exactly that account, group and key; a key no group names any more =
    loud failure, never the admin account. One control socket per (host, port, account,
    group, key id). Identity reads from Postgres are bounded (statement_timeout 5 s,
    8 s overall) and fall back to the job's PBS record.
  → a worker registers with its group's own secret; the server binds the registration
    to that group (another group's name = 403; the global secret cannot claim an
    identity group) and DERIVES its registry key ("id-<group>-<jid>__<served>.json";
    the worker's own reg_file is ignored), so a group secret can never write another
    group's or an admin worker's row. It is routed only after PBS confirms, for the
    exact endpoint registered: job RUNNING, owner = the account it was submitted as,
    LLMGW_GROUP, claim, key, the registered model's TOML, and the registered host among
    the job's exec hosts (as the head resolves them); a changed registration is
    re-confirmed. No "live worker beats a cold boot" fallback for an unconfirmed one,
    and a replacement successor is not "ready" until confirmed.
  → an identity worker enforces a per-job API key, HMAC(group registration secret,
    claim), derived by the forced command at submit (0600 files in the account's state
    dir; only their paths reach PBS) and by the gateway from its copy of the secret. The
    launcher hands it to SGLang through the environment and a shim that appends
    --api-key in memory (never in /proc/<pid>/cmdline). The key is sent ONLY to a
    listener proven to be the job's own server: on the node, before its readiness probe
    and every 10 s while it serves, the job checks that every LISTEN socket on its port
    belongs to its uid and is an open fd of its server's process tree (kernel socket
    tables); a squatter is refused and never receives the key, and losing the port stops
    the job. The gateway sends no credential to check a listener (only "401 without a
    key"); it trusts the job's group-authenticated "ready" registration. The proxy
    replaces every client credential header (Authorization, x-api-key) with the worker
    key for identity workers (other workers: headers unchanged). Identity groups serve
    single-node SGLang text models only, never the 2 x 4 split (admission and the forced
    command's --no-split), and need the registration secret enrolled before the first
    submit. Workers send their registration secret through a 0600 header file, never
    curl's argv, rewritten from the current secret before every registration.
    KNOWN LIMIT (owner decision 2026-10-16, PLAN 3c): if the server dies, a co-tenant who
    wins its port before the job's next listener check (polled every 10 s; not a bound)
    receives the worker key and requests. Accepted ONLY for the pilot-v040 internal pilot
    (synthetic prompts, one temporary pilot-v040 token, no worker sharing, cleanup straight
    after); real tenants wait for pinned per-job TLS.
  → worker_multi.pbs (the cohost launcher) sends the GLOBAL registration secret through
    a 0600 header file too, with its set -x trace switched off around it (the trace had
    been writing the secret into the job's PBS output file). Same request otherwise; takes
    effect at each cohost job's next start, running jobs untouched.
  → submit and registration-secret rotation are serialized in the account's state dir,
    and a submit carries the fingerprint of the gateway's copy of the group's secret:
    the forced command refuses it before qsub unless that copy is current. Rotation is
    refused while the group has an unfinished job or any listed job cannot be verified
    from its own PBS record. A database outage makes every group with a registration
    secret "unknown" (a met ceiling stays refused), before the first snapshot too.
  → an unconfirmed identity registration never enters the operational registry (no
    routing, no ownership decision; it waits as pending). Database rows of group-bound
    registrations are keyed by their own registration until confirmed, and confirmation
    state belongs to a registration, so no row -- admin or another tenant's -- can
    overwrite, hide or un-confirm another; a confirmed one never displaces a non-identity
    row (counted as a collision). Identity rows are kept once per registration, and
    when the database was read they come only from that read (a cached "ready" copy never
    outlives a row that says "stopped"). refresh() and the read-only preflight compose
    the registry with ONE function (sources, failures, dedup, admission), so they always
    decide alike. An unconfirmed registration makes its model's admission unknown only
    for the groups its worker would count for, and never turns a met ceiling into
    unknown (it can only add a worker). Stop / replace / log access by a group owner or admin is decided by PBS
    (owner, group markers, recorded identity) whenever identities are involved.
  → identity workers exist only as Postgres rows; they are routed from Postgres in
    registry_mode shadow too (the standby) and kept out of the shadow compare. An
    unreadable database keeps them as last known (reported as an issue) and the mirror
    never writes or deletes their rows. A group switched back to "admin" keeps
    accepting its running workers' registrations with its own secret. A group
    can be switched to identity only with [postgres] dsn, registry_mode shadow or
    enforce, worker_registration_secret_file and registration_url (refused at parse).
  → liveness, the duplicate guard, the deadline sweep and the stale-registry reaper
    include every account a group names with an ssh_key (identity-enabled or not) and
    every recorded identity account (PBS query_other_jobs = True); a stale identity
    worker's Postgres row is reaped (it has no shared storage JSON).
  → scripts/cluster is part of the runtime fingerprint; the pull compares the head's
    installed forced command with the tag's (git hash) and logs a WARNING on drift.
  → the pull also syncs pbs/ models/ scripts/ to /usr/local/llm-gateway when that
    directory exists, is ours and is not group/other-writable, stripping group/other
    write from every file (identity accounts share our POSIX group).
  → `gateway-admin keys generate|line|binding|publish|check|enroll`; /health identity.
  → With no identity group configured, every submit/cancel/query command is
    byte-identical to v0.3.66 (tested). Identity groups v0.4.0 cannot carry yet
    (refused at parse): cohost placement, model/toml/queue overrides, hf_token_file,
    priority launch flags. Runbook: section 5 "Submit as the group's own account".

  v0.4.2 (portal foundation, 2026-10-16; the internal user-platform plan):
  → every response carries a gateway-made `x-request-id`; the inference row stores it
    with `usage_quality` (reported | unreported; NULL on older rows = unknown), the
    stream flag, the finish/stop reason, an error class and event timings in ms after
    the body was read (boot_ready, dispatched, first_byte, first_output for streams,
    last_output, closed). SQLite migrates in place; Postgres schema v8 (nullable,
    additive; v0.4.0 never reads them).
  → `GET /v1/me/usage?range=1h|24h|7d|30d&bucket=hour|day` adds a `window`: totals, by
    model, by token, buckets, error classes, latency and TTFT percentiles (TTFT from
    chunk timing, streams only, labelled an estimate), usage-quality counts. Read from
    the Postgres mirror (both gateways' rows) when reachable, else this host's ledger
    labelled `partial`; cached 60 s per (group, user, range, bucket); bounded rows.
  → `GET /v1/status`: the models the caller can use (aliases one hop, bootable vs
    route-only, consented sharing) with the registry SNAPSHOT's state -- ready,
    booting, cold (boots on a generation request), unavailable (route-only, no
    provider worker), unknown (snapshot older than 6x registry_cache_seconds) -- ready
    and booting counts and this gateway's open requests. Never a refresh, SSH or PBS;
    no hosts, job ids or other tenants; an alias's canonical name only for superadmins.
  → `/portal`: a read-only browser page (status, own usage, help). Sign-in posts an
    existing API token ONCE (never a URL; the page stores nothing); the server keeps
    the session (SQLite `portal-sessions.db` beside the ledger, 0600; sha256 of the
    cookie secret, 12 h idle / 7 d absolute). Cookie: HttpOnly, SameSite=Strict,
    Path=/portal (never sent to /v1), Secure over TLS. Every portal request re-checks
    the token in the store: revoked = session over. CSRF secret on every POST; sign
    out, "sign out on this gateway" (sessions are per gateway). Session-store work runs
    off the event loop, bounded (503 past 2 s; the API is never held). The portal's
    views are the bearer endpoints' functions; model names are shown as the caller may
    send them (an alias-only token never sees the canonical name, in the window or in
    recent_requests). A readable mirror counts as complete only when every local row of
    the window is in it AND no peer gateway is configured (its unmirrored rows are
    unknowable here: `completeness: unknown`, `coverage.peer_gateway`); status shares routing's selector
    (`select_candidates`). `[gateway] portal_sessions_db` moves the store. Nothing in
    the portal submits, cancels, boots, issues or revokes. Browser gate in CI.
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

### Submit as the group's own account (v0.4.0)

Off by default. With it, a group's jobs run and bill as that group's cluster account,
not as the gateway's. The account holds only a public key restricted to one command;
it gives the gateway nothing secret and can revoke by deleting that one line.
Plan and contracts: `docs/PLAN_admission_control_and_submit_identity.md` 3a/3b.

1. **Tree (root, once):** `/usr/local/llm-gateway`, owned by the gateway account,
   mode 0755. The next pull fills it (pbs/ models/ scripts/, group/other write
   stripped); check `find /usr/local/llm-gateway -perm /022` prints nothing.
2. **Key (GATEWAY_HOST):** `gateway-admin keys generate --group <g> --account <acct>` prints the
   key id, the ONE `authorized_keys` line, and the group TOML lines. Copy the pair
   (0600) to the standby's `~/.config/llm-gateway/keys/` too.
3. **Account (the group owner, on the head):** add the printed line to
   `~/.ssh/authorized_keys`; `mkdir -m 700 ~/.llm-gateway`.
4. **Group TOML:** `[cluster] ssh_user`, `ssh_key`, `submit_mode = "identity"`;
   placement separate, no overrides (refused at parse otherwise). Parse it before
   writing (tomllib), as for any production config.
5. **Binding:** `gateway-admin keys publish --group <g>`; `keys check --group <g>` must
   print OK (the key reaches the account and is bound to this group and key).
6. **Registration secret:** `gateway-admin keys enroll --group <g>` (stored 0600, never
   printed); copy it to the standby the same way. `--rotate` creates a new one only when
   the group has no unfinished job (the forced command refuses otherwise: a running
   job's worker key derives from the current secret). Until a gateway holds the new
   copy its submits are refused ("not the current one") -- copy it to the standby again
   (or run `keys enroll --group <g>` there, without --rotate).
   Rotating the GLOBAL secret: PLAN 3d (versioned path, never in place, no previous-
   secret window).
7. **First boot:** a request (or `POST /v1/workers/boot`) for one of the group's models.
   Expect: PBS owner = the account, project = the group's; `/health.identity` shows the
   group; the worker becomes routable only after `identity: job N confirmed`.

Turning it off = remove `submit_mode` (back to "admin") but KEEP `ssh_user` and
`ssh_key` until that group's jobs have ended: the key is how the gateway still cancels
them as the account they were submitted as, and the account keeps them in its job
queries; its secret keeps its running workers registered. Revoking access = the account
deletes the line (the gateway then fails loudly on that group's submits and cancels).

**Rolling back to v0.3.66 (operational, not just schema).** v0.3.66 knows nothing of
identities: it cannot cancel another account's jobs, ignores `submit_mode` (it would
submit that group as the gateway's own account on the group's pbs_project) and, in
registry_mode enforce, would route to the identity workers' Postgres rows WITHOUT any
confirmation. So, while still on v0.4.0:
0. freeze the group FIRST so nothing new races the cleanup: in its TOML set
   `models = []` and `perpetual = []` (no request boots, no crash-reboot, no pre-walltime
   replacement); wait one reload (5 s) and check /health;
1. list the identity jobs on the head: `qselect -u <account>` for each identity account;
   stop each through the gateway (`DELETE /v1/workers/<jid>`, which cancels as that
   account) and confirm with `qstat -x <jid>`;
2. remove `submit_mode = "identity"` (and decide whether the group should exist at all
   under v0.3.66 semantics) on GATEWAY_HOST; let the standby sync it;
3. remove the identity rows: `delete from workers where reg_file like 'id-%';` on the
   Postgres primary (the job_identities table stays; v0.3.66 never reads it);
4. only then tag the rollback (v0.3.66 content as a higher version).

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
hf download <org>/<model> --local-dir /SCRATCH_STORE/llm-models/<model-dir>

# For GATED models — ensure the HF token is set, then download manually:
HF_TOKEN=$(cat <gateway-checkout>/secrets/hf_token) \
  hf download <org>/<model> --local-dir /SCRATCH_STORE/llm-models/<model-dir>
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
weights_dir    = "/SCRATCH_STORE/llm-models/qwen3.6-35b-a3b-fp8"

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

### A worker is known only through the mirror (Postgres `source = mirror`)

A gateway-launched job registers itself (`source = self`) on every registry write. Since
v0.5.8 each job records the outcome in its own file, beside the engine log:
`logs/workers/worker_<jobid>.register.log` on the head (one line per failure and per change
of outcome: curl exit, HTTP status, elapsed time, curl's error; never the secret).

- `FAILED curl=28 http=000 t=20...s`: timed out. Check the node's resolver: on 2026-10-20
  node01's first nameserver did not answer, every lookup took 5 s, and the old 5 s limit
  failed every registration (now 20 s; the exit-time registration keeps 5 s).
- `FAILED curl=0 http=401`: the gateway refused the registration secret.
- `SKIPPED: registration secret unreadable or empty`: the secret file on the cluster.
- No file at all: either the job was launched outside the gateway (no `LLMGW_REG_URL`;
  it can only ever be mirrored), or it was launched before v0.5.8 (older launches keep the
  old registration code, which writes no such log, until they are replaced).

Registrations run in a background reporter, so a slow gateway or resolver never delays
the worker's idle loop (and its port-ownership check); at exit the reporter is stopped
first (its whole process group, including a send whose reporter already died) and the
final state is sent last. A registration that fails stays pending and is retried after the
back-off, with no further user traffic needed; a new state is sent at once. Known limit:
stopping the senders prevents any LATER transmission, but a request the gateway already
received and is still processing cannot be ordered from the worker side; sequencing it
needs a gateway-side change (not in v0.5.8). Settings (job environment; an invalid value is noted in the
register log and the default used): `LLMGW_REG_TIMEOUT_S` 1-60 (20),
`LLMGW_REG_FINAL_TIMEOUT_S` 1-5 (5, the exit-time ceiling), `LLMGW_REG_BACKOFF_S` 0-3600 (60).
Confirm a fix with a fresh `source = self` row, not just a fast `/health`.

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
