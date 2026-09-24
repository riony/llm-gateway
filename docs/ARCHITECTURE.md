# Architecture

How the on-demand LLM gateway is put together as of Phase 6 close-out.

> The same OpenAI-compatible API is also consumed by internal agent tooling; nothing in the gateway is specific to any particular client.

## Picture

```
                             campus / Tailscale users
                                       │  HTTPS :8443 (bearer + IP allowlist)
                                       ▼
                          ┌──────────────────────────────┐
                          │  GATEWAY_HOST (active)       │
                          │  uvicorn + ssl_certfile      │
                          │  IP-allowlist middleware     │
                          │  FastAPI                     │ ◄──── gateway-admin
                          │  TokenStore (hashed)         │       (token CRUD)
                          │  WorkerRegistry              │
                          │  SSH ControlMaster ──────────┼───┐
                          └──────────────────────────────┘   │
                                                              │ one persistent
   STANDBY_HOST (passive)                                         │ multiplexed SSH
   ┌──────────────────┐                                       │ + dynamic -L
   │ uvicorn 127.0.0.1│ ─── (same idea, also has its own ssh ─┤ forwards
   │ passive=true     │      master to the GPU cluster; routes-only)     │
   └──────────────────┘                                       ▼
                                                ┌─────────────────────────┐
                                                │ HEAD_NODE (head)     │
                                                │ sshd                    │
                                                │ pbs server (qsub/qstat) │
                                                │ shared storage shared filesystem  │
                                                └─────┬───────────────────┘
                                                      │ PBS schedules
                                                      ▼
                                                ┌─────────────────────────┐
                                                │ compute node (the GPU cluster-gXX) │
                                                │ apptainer exec --nv     │
                                                │ sglang.launch_server    │
                                                │   --tp 8                │
                                                │   --tool-call-parser    │
                                                │     glm47               │
                                                │   --reasoning-parser    │
                                                │     glm45               │
                                                │ writes shared storage registry:   │
                                                │ state/workers/$JID.json │
                                                │ {host, port, state, …}  │
                                                └─────────────────────────┘
```

The big invariants:

1. **Workers register themselves on shared storage.** A JSON file per `$PBS_JOBID%%.*`
   under `${REGISTRY_DIR}/`. The gateway never needs to talk *to* the worker
   except via the dynamic forward; discovery is one-way (filesystem).
2. **Gateway ↔ cluster is one TCP connection.** SSH ControlMaster +
   `-O forward -L` per worker. No new ports opened in either direction.
   Survives long idle via `ssh.ensure_alive()` self-heal (Gotcha #22).
3. **HA via shared state.** Both gateways read the same shared storage registry via
   their own SSH masters. A worker spawned by one is reachable from either.

## Component breakdown

### `gateway/llm_gateway/` (Python, FastAPI)

| Module | Purpose |
|---|---|
| `main.py` | App wiring. Lifespan hooks for SSH master start/stop. Builds the IP-allowlist middleware from `[security].allowlist_cidrs`. Routes `/v1/{chat/completions,completions,responses,messages,messages/count_tokens}` + admin `/v1/workers` + unauthenticated `/health`. Passes `ssl_certfile/ssl_keyfile` to uvicorn iff `[tls]` is configured. |
| `config.py` | TOML loader. Knobs documented in [CONFIGURATION.md](CONFIGURATION.md). Scans `models/*.toml` once at boot and de-dups by `[gateway].served_model_name`. |
| `ssh.py` | Async wrapper around the SSH ControlMaster. `start()` daemonizes `ssh -MNf` (with DEVNULL stdio + `start_new_session` per Gotcha #26 and stale-socket unlink per Gotcha #27). `exec_remote()`, `open_forward()`, `cancel_forward()`. `ensure_alive()` re-creates the master if `ssh -O check` fails — called inline by both `exec_remote()` and `open_forward()`. |
| `workers.py` | `WorkerRegistry`. Reads shared storage via a single `find … -exec cat` per refresh (5-second cache TTL). `ensure_ready()` (blocking) and `ensure_ready_iter()` (yields phase tuples for SSE keepalive). Per-served-name `asyncio.Lock` prevents concurrent qsubs within one process. Passive mode (Phase 5) returns RuntimeError instead of submitting. |
| `proxy.py` | httpx `stream=True` end-to-end. `proxy_passthrough` for warm path; `proxy_with_coldstart_sse` emits `: gateway connected / : worker queued / : loading model, Ns elapsed` SSE comments until ready, then switches to the real upstream stream. Upstream URL uses `localhost:<port>` (Gotcha #19, campus web filter blocks `Host: 127.0.0.1`). |
| `auth.py` | Checks the hashed `TokenStore` first, then the dev plaintext list. Accepts `Authorization: Bearer` AND Anthropic `x-api-key`. Constant-time compare. Returns a label `"<user> (<label>) <prefix>…"` for log lines. |
| `tokens.py` | `TokenStore`. Tokens minted as `lgw_<32 url-safe chars>`, persisted only as SHA-256 hex hash + 12-char prefix. JSON file mode 0600. Atomic `tmp + replace()` write. Reload-on-change uses `(mtime_ns, inode, size)` fingerprint (Gotcha #20). |
| `admin.py` | `gateway-admin` CLI: `issue / revoke / list / show`. Plaintext token printed exactly once at `issue`. |

### `pbs/`

| File | Purpose |
|---|---|
| `worker.pbs` | Generic long-lived worker. Reads model TOML (`toml_section_get` — section-aware awk parser; handles inline comments and quoted strings). Validates every value with strict regex before splicing. Writes `pending/ready/failed/stopped` to shared storage registry. Sources `_backends/${BACKEND}.sh` and calls the backend-agnostic interface (`vllm_setup_env`, `vllm_launch_server`, …). Idle backstop uses `num_requests_running + num_requests_waiting > 0 || generation_tokens_total ticking` — NOT `request_success_total` (that would kill long streams; Gotcha #7). |
| `_backends/vllm.sh` | vLLM launcher. Apptainer exec with `--cleanenv --env PYTHONNOUSERSITE=1 --env HOME=…` per the cache discipline (Gotchas #1-3). NCCL_IB_HCA / NCCL_SOCKET_IFNAME from `pbs/common/hpc_env.sh`. Builds JSON for `--default-chat-template-kwargs` and `--override-generation-config` from env vars exported by worker.pbs. Short-circuits Ray when `NNODES≤1` (vllm-openai container has no Ray; Gotcha #15). |
| `_backends/sglang.sh` | Sibling launcher. Same public surface as `vllm.sh` via thin alias functions so worker.pbs is backend-agnostic. Single binary `python3 -m sglang.launch_server`; no Ray dep. Reuses `${USER_CACHE_ROOT}/.cache/llm-gateway/{sglang,triton,torch,home}`. |
| `smoke_vllm.pbs` | Phase 0 standalone smoke (boots vLLM, curls `/v1/models` + `/v1/chat/completions`, tears down). Useful when debugging without the gateway in the loop. |

### `models/`

Each TOML describes one served-model-name. Schema is documented in
[CONFIGURATION.md](CONFIGURATION.md). The gateway scans the directory at
startup; two TOMLs can reference the same weights with different backends and
different served names (which is exactly what `glm-5.2` and `glm-5.2-vllm` do).

### `scripts/`

| Script | Purpose |
|---|---|
| `stage_model.sh` | Submits a `DATAMOVER_QUEUE` PBS job that runs `hf download` to shared storage. Project `PBS_PROJECT_ADMIN`. Strict regex validation on TOML values that flow into qsub. |
| `worker_submit.sh` | Reads `[pbs]` from a model TOML, derives `-l select/walltime`, qsubs `worker.pbs` with `-v MODEL_TOML,REGISTRY_DIR,LLM_GATEWAY_BACKEND_DIR,LLM_GATEWAY_HOME,IDLE_TIMEOUT_MINUTES`. Prints jobid. Used by the gateway's `WorkerRegistry._submit()`. |
| `worker_status.sh` | Lists registered workers + curl-probes `/v1/models`. Operator convenience. |
| `worker_stop.sh` | `qdel` + remove registry. `--all` for "kill everything I own." |
| `bench_backend.py` | Apples-to-apples bench (5 short, 5 long, 1 concurrent k=4). Disables thinking in the request so decode rate isn't inflated by reasoning padding. Sets `stream_options.include_usage=true` for SGLang compat (Gotcha #24). |
| `deploy.sh` | rsync workstation → cluster (and to the secondary). Excludes `.venv/`, `logs/`. |

## Request lifecycle

### Cold start (streaming)

```
client                      gateway                      cluster
  │                           │                            │
  │ POST /v1/chat/completions │                            │
  │ Bearer token              │                            │
  ├──────────────────────────►│ auth.verify_request        │
  │                           │ ip_allowlist middleware    │
  │                           │ extract model → ModelSpec  │
  │                           │ find_ready → None          │
  │                           │ proxy_with_coldstart_sse:  │
  │                           │   open SSE                 │
  │◄──: gateway connected ────│                            │
  │                           │   ensure_ready_iter:       │
  │                           │     submit() ──────────────┼──► ssh head 'worker_submit.sh ...'
  │                           │                            │    qsub → jobid
  │◄──: worker queued ────────│                            │
  │                           │     refresh registry       │
  │                           │     (every 5 s)            │
  │◄──: loading model 5s ─────│                            │
  │◄──: loading model 10s ────│                            │
  │   ... (~3–10 min)         │                            │
  │                           │     state==ready           │
  │                           │     open_forward:          │
  │                           │       localhost:<lport> ───┼──► via ssh master:
  │                           │         → compute:<port>   │      ssh -O forward -L
  │◄──: worker ready, proxy ──│                            │
  │                           │   POST localhost:<lport>   │
  │                           │     /v1/chat/completions ──┼──► (encrypted, multiplexed)
  │◄── data: {...} ───────────│◄── data: {...} ────────────┤    SGLang streaming
  │◄── data: {...} ───────────│◄── data: {...} ────────────┤
  │   ...                     │                            │
  │◄── data: [DONE] ──────────│◄── data: [DONE] ───────────┤
  │   close                   │                            │
```

### Warm path

```
  │ POST /v1/chat/completions │                            │
  ├──────────────────────────►│ auth, IP, model            │
  │                           │ find_ready → WorkerInfo    │
  │                           │ open_forward (cached)      │
  │                           │ proxy_passthrough(httpx)   │
  │◄── 200 stream ────────────│◄── 200 stream ◄────────────┤
```

### Worker idle path (self-shutdown)

worker.pbs runs its idle loop every 30 s:
- If `vllm:num_requests_running + vllm:num_requests_waiting > 0` → reset clock.
- If `vllm:generation_tokens_total` ticked since last check → reset clock.
- Else: increment idle counter. When `idle >= idle_timeout_minutes * 60`, break.

On exit, the trap:
1. writes `state="stopped"` to registry
2. calls `vllm_cleanup()` (or `sglang_cleanup()`)
3. sleeps 2 s
4. removes the registry file

Gateway's next `refresh()` finds the file gone, the forward gets GC'd
(`_gc_forwards_locked`), and a fresh request will trigger a new boot.

## HA topology (Phase 5+6)

```
                    ┌────────────────────────────────────┐
                    │ GATEWAY_HOST (PRIMARY, active)     │
                    │  bind: 0.0.0.0:8443 (HTTPS)        │
                    │  passive: false                    │
                    │  IP allowlist: Tailscale + campus  │
                    │  systemd --user llm-gateway        │
                    └─────────────┬──────────────────────┘
                                  │
                       │          │       (independent ssh master each)
              ┌────────┘          └──────────┐
              ▼                              ▼
                                    ┌────────────────────┐
                                    │ HEAD_NODE (sshd)│
                                    │ + shared storage registry    │
                                    │ + PBS scheduler    │
                                    └─────┬──────────────┘
                                          ▲ same registry, both can read
              ┌───────────────────────────┘
              ▼
   ┌────────────────────────────────┐
   │ STANDBY_HOST (SECONDARY, passive)  │
   │  bind: 127.0.0.1:8080 (HTTP)   │
   │  passive: true                 │
   │  admin/dev access only         │
   │  systemd --user llm-gateway    │
   └────────────────────────────────┘
```

Failover (when primary dies): flip the secondary's `passive=false`, restart,
point clients at the secondary's bind. Procedure in
[OPERATIONS.md](OPERATIONS.md).

## Worker registry — schema and lifecycle

File: `${REGISTRY_DIR}/${PBS_JOBID%%.*}.json` (e.g. `25627.json`)

```json
{
  "jobid":                "25627.PBS_SERVER",
  "model":                "glm-5.2",
  "served_model_name":    "glm-5.2",
  "host":                 "COMPUTE_IP",
  "port":                 37072,
  "state":                "ready",
  "started_at":           "2026-06-29T12:14:14+08:00",
  "idle_timeout_minutes": 20,
  "last_activity":        1782706887
}
```

States:
- `pending` — job is running, vLLM/SGLang not yet bound; `host="pending"`, no port yet
- `ready` — server bound on `host:port`, last_activity stamped
- `failed` — boot died (caught by `BOOT_OK=0` path in trap)
- `stopped` — clean shutdown via idle backstop or `qdel`

The trap removes the file 2 s after writing `stopped`/`failed`. Live
discovery from the gateway never relies on file deletion — it relies on the
content being one of the terminal states or absent.

## Auth pipeline

```
HTTPS request
   │
   ▼
[1] uvicorn TLS termination (RSA-4096 self-signed)
   │
   ▼
[2] IP allowlist middleware (main.py @app.middleware)
   │   if cfg.allowlist_cidrs non-empty and request.client.host not in any
   │   → JSONResponse 403 {"error":"client IP not in allowlist"}
   ▼
[3] FastAPI route handler → auth.verify_request(req, cfg)
   │   extracts Authorization: Bearer OR x-api-key
   │   cfg.token_store.verify(token)  → hash compare against tokens.json entries
   │     where revoked_at is None
   │   falls back to cfg.bearer_tokens (dev plaintext list)
   │   401 on miss
   ▼
[4] route handler does model lookup + workers.find_ready + proxy
```

## Why these choices

- **Why register-on-shared storage, not call-the-gateway-back from the worker?**
  Compute nodes don't have outbound network policies set up for HTTP back to
  Tailscale. A shared filesystem is already there.
- **Why one SSH connection, not many?** Multiplexing keeps the firewall story
  trivial ("we use SSH"). Connection setup cost is paid once at gateway boot.
- **Why FastAPI / uvicorn directly, not nginx + ASGI?** Single binary, no
  privileged port (`:8443` non-priv), TLS termination native in uvicorn.
- **Why hashed tokens, not just plaintext file?** File leak doesn't leak
  usable secrets. Standard pattern; tiny cost (1 sha256 per request).
- **Why SGLang as default, not vLLM?** Phase 4 benchmark
  ([BACKEND_COMPARISON.md](BACKEND_COMPARISON.md)) — vLLM's `--enforce-eager`
  workaround for the glm_moe_dsa torch.compile deadlock cripples decode by
  ~15×. SGLang has no such issue.
- **Why self-signed TLS, not Let's Encrypt?** Campus IT coordination would
  be needed for DNS + cert. Self-signed for 3-5 known users is fine — the
  cert is distributed out-of-band with the bearer token.
