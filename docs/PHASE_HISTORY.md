# Phase history

Chronological narrative of how the system was built, what we decided, and
what we learned. Useful when reading the code: each major component is
anchored to the phase that produced it.

Dates are 2026, in the order things happened.

---

## Pre-phase planning (2026-06-25)

Goal stated: expose the the HPC centre the GPU cluster H200 cluster (25 nodes × 8 H200 = 200 GPUs,
sitting idle most of the time) as OpenAI-compatible inference endpoints
without dedicating GPUs to a 24/7 service. Frontier-model class (GLM-5.2
753B, future DeepSeek-V4) needs the whole node anyway, so on-demand is the
right shape.

### Locked-in decisions (carried through to today)

| Topic | Decision | Why |
|---|---|---|
| Comms | One persistent multiplexed SSH from gateway → cluster head | Trivial firewall story ("we use SSH"). No new ports either way. |
| Worker discovery | Worker writes registry JSON on shared storage; gateway reads via SSH-cat | Compute nodes don't have outbound network for HTTP callbacks. Filesystem is there. |
| State store | JSON on shared storage | Cheap, durable, shareable by future failover. |
| Idle shutdown | 20 min default; worker self-shuts via its own backstop | Avoids stranding GPU-hours when the gateway dies. |
| API surface | OpenAI compat first | Everything (Claude Code, OpenCode, etc.) speaks it. Anthropic `/v1/messages` came later for free. |
| Auth | Per-user bearer tokens via admin CLI | Per-app tokens would scale badly with multi-tool agent users. |
| Containers | Apptainer SIFs from upstream Docker images | No build pipeline needed; cluster's already on apptainer 1.4.1. |
| Weights | `/SHARED_STORAGE/.../llm-models/` | 5 TB quota. Home is 1 TB. |
| Quantization rule | First-party HF releases only — no community quants | Trustability of the weights. |

### Adversarial review (Phase 0/1 code, pre-execution)

Before the first PBS job submission, an adversarial review across 5 lenses
turned up **32 findings → 21 confirmed real**. ALL were fixed before first
boot. Highlights of what would have broken in production:

- `set -euo pipefail` + grep-no-match → both polling loops would have aborted
  on first iteration before Ray converged (GOTCHA #11)
- Missing `/dev/infiniband` bind in apptainer exec → NCCL silently regresses
  to TCP over the management NIC, 10× slower (GOTCHA #4)
- NCCL env vars not propagated through `pbs_tmrsh` to worker raylets — same
  silent perf regression (GOTCHA #5)
- `IB_HCA="mlx5"` glob → picks unconnected HCAs; correct list is
  `mlx5_0,mlx5_1,...,mlx5_5,mlx5_8,mlx5_9` (GOTCHA #6)
- Idle backstop watching `request_success_total` → would kill workers
  mid-streaming-request because streaming requests don't increment until
  finish (GOTCHA #7)
- JSON registry via heredoc → invalid JSON whenever a field contained `"`
  (GOTCHA #8)
- `pbs_tmrsh` shell strings built via string interpolation → remote RCE
  vector if a future malicious TOML showed up (GOTCHA #9)

Lesson burned in: validate every TOML value with strict regex BEFORE
splicing into any shell context. Pass values as positional args to remote
commands, never via interpolation.

---

## Phase 0 — vLLM SIF + GLM-5.2 weights staged + 1-node smoke (2026-06-26)

**Goal:** prove a single vLLM worker can serve GLM-5.2 on the cluster
end-to-end with OpenAI API.

**Deliverable:** `containers/build_vllm_sif.sh`, `scripts/stage_model.sh`,
`pbs/_backends/vllm.sh`, `pbs/smoke_vllm.pbs`.

**Vllm version pin:** v0.23.0 (the official GLM-5.2 baseline per
https://recipes.vllm.ai/zai-org/GLM-5.2). Load-bearing PRs:
- #46385 — GLM5 Router GEMM kernel
- #46189 — FLASH_ATTN_MLA_SPARSE backend (Hopper sparse MLA)
- #46452 — supported-models registry fix to include GLM-5.x

The cluster's `<cluster-env-script>` is the canonical source of
truth for IB/NCCL constants (`IB_HCA`, `MPI_IFACE`, `APPTAINER_BINDS`).
`vllm.sh` sources it instead of reinventing.

### Model choice: GLM-5.2-FP8, not BF16

Initial plan was the BF16 release (`zai-org/GLM-5.2`, ~1.5 TB on disk).
That needs 2 nodes × 8 H200 = 16 GPUs to fit. Switched to **FP8**
(`zai-org/GLM-5.2-FP8`, ~704 GB) which fits one 8×H200 node with room for
KV. zai-org publishes the FP8 release directly so it doesn't violate the
"no community quants" rule — it's their first-party FP8.

### Live result

Smoke PASSED on job 21739 — TP=8 single-node, ~9 min cold start, ~3 min
warm restart. Container `vllm-v0.23.0.sif` 7.6 GB on /SHARED_STORAGE. Weights
704 GB across 141 safetensors.

### What needed to land for the boot to actually work

A pile of small things, captured in GOTCHAS.md. The big ones:
- `apptainer exec --cleanenv --env PYTHONNOUSERSITE=1` — host
  `/usr/local/apptainer/1.4.1/.local/` leaks via `APPTAINER_HOME` (GOTCHAS #1-2)
- writable `--env HOME=…/.cache/llm-gateway/home` + per-tool cache vars
  (GOTCHA #3)
- `--enforce-eager` — CUDA graph capture hangs at 88% for FP8 MoE (GOTCHA #16)
- `--linear-backend cutlass` — FlashInfer FP8 GEMM cubin missing in
  container (GOTCHA #17)
- IPv4-only HEAD_IP via `getent ahostsv4` — IPv6 link-local kept being
  picked first and vLLM only binds v4 (GOTCHA #18)
- Skip Ray bootstrap when NNODES==1 — vllm-openai container has no Ray
  (GOTCHA #15)

### Stage script gotchas

PBS 2025.2.2 rejects `-W init_work_dir=...` with Error 15002 (GOTCHA #12).
`dm1` (datamover node) has no `module` command — guard with
`command -v module` (GOTCHA #13). HF Hub 1.x renamed `huggingface-cli` →
`hf` and removed the `[hf_transfer]` extra (GOTCHA #14).

The `DATAMOVER_QUEUE` queue WORKS as of 2026-06-26 — older notes saying it
was broken were stale. Caps: ncpus≤4, no ngpus, walltime≤120 h, max_run=2
per user.

---

## Phase 1 — `worker.pbs` + helpers + registry contract (2026-06-27)

**Goal:** long-lived generic worker driven by a model TOML, with a
self-shutdown backstop and a JSON-on-shared storage registry that a future gateway
can read.

**Deliverable:** `pbs/worker.pbs`, `scripts/worker_submit.sh`,
`scripts/worker_status.sh`, `scripts/worker_stop.sh`,
`models/glm-5.2.toml`.

### Registry contract (still in force today)

- File: `${REGISTRY_DIR}/${PBS_JOBID%%.*}.json`
- States: `pending` (booting), `ready` (vLLM bound), `failed` (boot died),
  `stopped` (clean shutdown). Trap removes the file 2 s after writing the
  terminal state.
- `last_activity` ticks every 30 s while
  `num_requests_running + num_requests_waiting > 0` OR
  `generation_tokens_total` incremented — safe for long streams (GOTCHA #7).

### Live e2e

Worker 22834, idle=3 min:
- Boot to `ready`: 9 min 33 s (cold load; warm JIT caches from Phase 0)
- `/v1/chat/completions` HTTP 200 + correct fingerprint
- Idle backstop fired ~4 min after last activity
- Registry file removed; job left the queue cleanly

### worker.pbs default `-l select=`

Originally 2-node BF16. Switched to single-node FP8 to match
`models/glm-5.2.toml`. Multi-node still supported via `worker_submit.sh`
reading `[pbs].nodes` from the TOML.

---

## Phase 2 — Gateway MVP (FastAPI) (2026-06-27)

**Goal:** OpenAI-compat HTTP gateway with bearer auth, auto-qsub, SSE
cold-start keepalive, all traffic over one SSH ControlMaster.

**Deliverable:** `gateway/llm_gateway/{main,config,ssh,workers,proxy,auth}.py`,
`gateway/pyproject.toml`, `gateway/systemd/llm-gateway.service`.

### Stack choice

FastAPI + uvicorn[standard] + httpx + pydantic. Python 3.12, installed in a
venv via the standalone `uv` (no apt, no sudo).

### Live cold start

OpenCode-triggered request → gateway received POST → qsubbed worker 22995
via SSH → emitted SSE `: loading model, Ns elapsed` every 5 s for 9 min 20 s
→ worker ready → opened SSH forward → proxied OpenAI chunks.

### Critical bug found during smoke

**Gotcha #19**: Campus web filter blocks any HTTP request whose `Host:`
header literally contains `127.0.0.1` and returns a 403 "Web Page Blocked"
HTML page — even for loopback connections that traverse the SSH tunnel.
Bisected by sweeping Host headers; `Host: 127.0.0.1` → 403, `Host: localhost`
→ 200, `Host: x` → 200. Fix: proxy URL uses `localhost:<port>`, not
`127.0.0.1:<port>`. Both `proxy_passthrough` and `proxy_with_coldstart_sse`
now use localhost.

### What the gateway intentionally doesn't do

- No gateway-side idle reaper. The worker's own backstop handles teardown.
- No state DB. The registry on shared storage is the only state.
- No structured logging / Prom metrics. journald is sufficient.
- No retries on upstream failure. Client retries are the right layer.

---

## Phase 3 — Per-user hashed tokens + systemd autostart (2026-06-27)

**Goal:** more than one human user; survive workstation reboot.

**Deliverable:** `gateway/llm_gateway/tokens.py`,
`gateway/llm_gateway/admin.py` (the `gateway-admin` CLI),
`admin/README.md`, systemd unit `enable --now`.

### Token format

`lgw_<32 url-safe base64 chars>`. Persisted only as **SHA-256 hex hash +
first 12 chars (prefix)**. Plaintext shown ONCE at issue. Atomic
`tmp + replace()` write to `~/.config/llm-gateway/tokens.json` (mode 0600).

### Reload-on-change

First version used `st.st_mtime_ns` for cache invalidation. Rapid CLI writes
(revoke immediately followed by issue) could collide in the same nanosecond
bucket on ext4 (GOTCHA #20). Widened the fingerprint to
`(mtime_ns, inode, size)` — atomic replace always changes the inode, so
the check always invalidates regardless of timestamp granularity.

### systemd

User unit at `~/.config/systemd/user/llm-gateway.service`, `enable --now`.
Survives logout and reboot. `ReadWritePaths` constrained to `/tmp` (for the
ssh master socket), the gateway project dir, and `%h/.config/llm-gateway`.

### Live verification

Rapid `issue → request → revoke → request` loop × 3 — all 6 status codes
correct (200/401/200/401/200/401).

---

## OpenCode integration + tool-calling + reasoning (2026-06-27)

**Goal:** prove the gateway works against a real agent harness.

**Deliverable:** OpenCode config update at `~/.config/opencode/opencode.json`
adding `default-group/glm-5.2`. End-to-end agent run (bash tool invocation, model
emits structured tool_call, OpenCode executes, model summarizes).

### Plumbing change: parsers in the model TOML

First OpenCode request errored with
`"auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser to be set`.
Added three flags, plumbed through model TOML → worker.pbs → vllm.sh:

```toml
[backend_args]
enable_auto_tool_choice = true
tool_call_parser        = "glm47"
reasoning_parser        = "glm45"
```

vLLM 0.23.0 registers parser names in `vllm/tool_parsers/__init__.py` via
`register_lazy_module`, NOT via decorators on each module file (GOTCHA #21).
`glm45` covers GLM-4.5 / 5.2 lineage; `glm47` adds streaming-string
improvements per upstream issue #32829.

Reasoning parser `glm45` is registered to `DeepSeekV3ReasoningParser` which
dispatches to `DeepSeekR1ReasoningParser` (the `<think>…</think>` splitter)
when the request has `chat_template_kwargs.thinking=true` (or
`enable_thinking=true`).

### Operational issue: SSH master expiry

`Gotcha #22`: default `ControlPersist=30m` → master exits after long idle
(e.g. weekend) → next request submits a worker that boots fine, but
`open_forward` fails with rc=255. Added `ssh.SSHMaster.ensure_alive()`
self-heal called by both `exec_remote()` and `open_forward()`. Also bumped
default `ssh_persist = "yes"` — belt-and-braces.

### AUTH OPEN false alarm

`Gotcha #23`: startup logged "AUTH OPEN — no bearer tokens configured" even
when `tokens_file` was set. Auth was fine; just the warning was wrong (it
only checked the dev plaintext list, not the hashed store).

---

## Max-reasoning configuration (2026-06-29)

**Goal:** lock in maximum thinking / reasoning effort server-side AND
client-side, belt-and-braces.

### Findings

Reading `/SHARED_STORAGE/.../glm-5.2-fp8/chat_template.jinja`:

- `enable_thinking` — bool, gates `<|system|>Reasoning Effort: <effective>`
  prepend and opens with `<think>`. Explicit `false` → opens with
  `<think></think>` (skip-think shortcut).
- `reasoning_effort` — `'high'` keeps effort at "high"; **anything else
  (including undefined) yields `'max'`**, the highest level. z.ai's hosted
  API uses `"max"`.

Model card sampling defaults: temperature=1.0, top_p=0.95.
`max_position_embeddings = 1,048,576` (1M). Bumped `max_model_len` from
32K → 128K to give reasoning headroom (z.ai's API caps at 128K too).

### Plumbed through

Model TOML:
```toml
[backend_args]
max_model_len            = 131072
enable_thinking_default  = true
reasoning_effort_default = "max"
temperature_default      = 1.0
top_p_default            = 0.95
```

worker.pbs reads them with `toml_section_get` and exports as env.
vllm.sh builds two JSON args from those env vars:
- `--default-chat-template-kwargs '{"enable_thinking":true,"reasoning_effort":"max"}'`
- `--override-generation-config '{"temperature":1.0,"top_p":0.95}'`

OpenCode side: per-model `options` block with the same `chat_template_kwargs`
+ `temperature` + `top_p` + `max_tokens`. Request-level wins over server
defaults, so the explicit client override is just redundant insurance.

---

## Phase 4 — backend evaluation: vLLM vs SGLang vs llama.cpp vs TensorRT-LLM (2026-06-29)

**Goal:** prove the "backend swap = one TOML edit" claim from the original
charter; identify a faster backend if there is one.

**Deliverable:** `pbs/_backends/sglang.sh`, `containers/build_sglang_sif.sh`,
`models/glm-5.2-sglang.toml` (initially distinct, later promoted to default),
`scripts/bench_backend.py`.

### Up-front research

Per-backend GLM-5.2 support, capturing the state of the world as of
2026-06-26:

| Backend | Verdict | Why |
|---|---|---|
| vLLM v0.23.0 | works, eager-mode handicapped | FP8-MoE CUDA-graph capture hangs at 88% with `glm_moe_dsa`; production needs `--enforce-eager` |
| SGLang v0.5.14-cu130 | **GREEN — production-ready** | First-party cookbook recipe; FP8 fits 1 node; glm47/glm45 parsers; CUDA graphs work |
| llama.cpp | deferred | No tensor parallel for `glm_moe_dsa`; 7/8 H200s would sit idle. Only community GGUFs exist (no zai-org first-party). |
| TensorRT-LLM v1.3.0rc19 | deferred | GLM-5.2 not in supported-models matrix; DSA PRs still open; engine builds multi-hour |

### Live benchmark (single-node 8×H200, TP=8, max_tokens=512, thinking disabled)

| Metric | vLLM 0.23.0 (--enforce-eager) | SGLang 0.5.14 | SGLang × |
|---|---:|---:|---:|
| TTFT (single, p50) | 0.39 s | 0.11 s | 3.5× |
| Decode throughput (single) | 5.4 tok/s | 80.9 tok/s | **15.0×** |
| Aggregate throughput (k=4) | 22.7 tok/s | 245.6 tok/s | **10.8×** |
| TTFT under concurrency (k=4 p50) | 0.96 s | 0.41 s | 2.3× |

Full methodology + results: [BACKEND_COMPARISON.md](BACKEND_COMPARISON.md).

### Side-quest: can vLLM be saved by removing --enforce-eager?

Tried it on worker 25529. Worker_TP4 errored inside
`torch._inductor.graph._compile_to_module`; the other 7 TP ranks deadlocked
on `shm_broadcast` waiting for it. 24 minutes stuck before `qdel -W force`.
The hang has *moved* from "CUDA graph capture at 88%" to
"torch.compile inductor compile_to_module" — same symptom, different layer.
The eager workaround stays.

### Two SGLang-specific gotchas

- **#24** — SGLang strictly requires `stream_options.include_usage=true` for
  the `usage` block to appear in streaming chunks. vLLM emits it either way.
  The benchmark sets the flag unconditionally.
- **#25** — `enable_thinking=true` default means the chat template prepends
  `<|system|>Reasoning Effort: Max` to every request. The benchmark sets
  `chat_template_kwargs.enable_thinking=false` so decode rate measurements
  aren't inflated by reasoning padding.

### Production decision (adopted)

SGLang is now the default backend at `model="glm-5.2"`. vLLM remains as
`model="glm-5.2-vllm"` for regression testing when vLLM 0.24+ ships the
FP8-MoE fix. File swap done; OpenCode config needed no change because the
served name didn't change.

---

## Phase 5 — HA secondary gateway on GATEWAY_HOST (2026-06-29)

**Goal:** survive workstation outages. Secondary gateway with shared state.

**Deliverable:** secondary on GATEWAY_HOST + `[gateway].passive` config
flag + reused worker registry via independent SSH masters.

### Architecture choice

Initial Phase 5 had STANDBY_HOST as the active primary and GATEWAY_HOST as the
passive secondary. Phase 6 inverted that (see below) — making the
server-class host with campus + Tailscale connectivity the production
primary.

### `passive` mode

```python
async def ensure_ready(self, spec):
    ...
    if self.cfg.passive:
        raise RuntimeError("passive gateway — primary should boot the worker")
    ...
```

main.py catches that and returns HTTP **503**. SSE path yields a `"failed"`
phase. Failover = flip the flag + restart.

### Two install-time gotchas

- **#26** — OpenSSH 8.0 on Rocky 8: `ssh -MNf` daemonizes by fork-and-exit-
  parent, but the daemon child inherits any PIPE'd stdout/stderr from
  `asyncio.create_subprocess_exec`. `proc.communicate()` then waits forever
  for the pipes to close (the daemon never closes them). Gateway hangs at
  "starting ssh master" and uvicorn never binds. Ubuntu 24.04's OpenSSH 9.x
  closes FDs more aggressively (workstation didn't hit this). Fix:
  `stdin=stdout=stderr=DEVNULL + start_new_session=True`.
- **#27** — stale `/tmp/llm-gateway-master.sock` from prior run: `ssh -MNf`
  prints "ControlSocket already exists, disabling multiplexing" and exits 0
  without creating a master. `check()` later finds whatever stale process
  owned the socket and reports the master alive. Gateway proceeds against
  a broken master. Fix: `Path(self.control_path).unlink(missing_ok=True)`
  before every `ssh -MNf`.

### Token sync caveat

`tokens.json` is currently scp'd manually from primary → secondary on
issue/revoke. Long-term option is to move the file to shared storage and have both
gateways SSH-cat it. For the operator-of-one case, manual scp is fine.

### Live e2e

Chat through secondary → existing worker on the GPU cluster → `"SECONDARY_OK"` in 1.5 s.
Passive-mode safety check: request for a model with no worker → HTTP 503.

---

## Phase 6 — campus exposure with self-signed TLS (2026-06-29)

**Goal:** let 3-5 named users hit the gateway from campus / Tailscale
without their tokens crossing the wire in cleartext. Simple management
("3-5 users, don't over-engineer").

**Deliverable:** `[tls]` + `[security].allowlist_cidrs` config sections,
~20-line IP allowlist middleware in main.py, uvicorn TLS wiring, RSA-4096
self-signed multi-SAN cert, `admin/USER_ONBOARDING.md`.

### What got dropped from the original Phase 6 plan

Originally proposed Caddy + Let's Encrypt + rate limiting + audit log +
token expiry + usage analytics. For 3-5 users that's overkill. What
actually shipped:
- uvicorn terminates TLS directly (no Caddy)
- Self-signed cert with 10-year expiry (no Let's Encrypt)
- Just the IP-allowlist middleware (no rate limit; 3-5 users won't DoS
  themselves)
- journald logging (no separate audit log)
- Revocation, not expiry (sufficient for operator-of-one)

### Topology flip

| | Phase 5 | Phase 6 |
|---|---|---|
| STANDBY_HOST | active, 127.0.0.1:8080 | **passive**, loopback only (admin/dev) |
| GATEWAY_HOST | passive, GATEWAY_IP:8080 | **active**, **0.0.0.0:8443 HTTPS** |

The server-class host with both campus and Tailscale interfaces becomes
the production primary. Workstation drops to dev/admin role.

### Cert

```
openssl req -x509 -newkey rsa:4096 -nodes -days 3650 -sha256 \
  -keyout tls.key -out tls.crt \
  -subj "/CN=llm-gateway" \
  -addext "subjectAltName=IP:GATEWAY_IP,IP:GATEWAY_IP,IP:127.0.0.1,DNS:GATEWAY_HOST,DNS:localhost"
```

Multi-SAN, RSA-4096, until 2036. Distributed to users via
[USER_ONBOARDING.md](../admin/USER_ONBOARDING.md). Clients trust it via
`SSL_CERT_FILE` (Python/curl) or `NODE_EXTRA_CA_CERTS` (Node/Bun/OpenCode).

### IP allowlist

```toml
[security]
allowlist_cidrs = ["<tailnet-cidr>", "<campus-cidr>", "127.0.0.0/8"]
```

Tailscale CGNAT + campus subnet + loopback. Anything else → 403 BEFORE
auth even sees the request. ~20-line FastAPI middleware in `main.py`.

### Cert-algo gotcha

- **#28** — First cert was ED25519. All openssl/curl/Python clients
  accepted it. Bun (which OpenCode compiles with) rejected with the cryptic
  `unknown certificate verification error`, even with
  `NODE_TLS_REJECT_UNAUTHORIZED=0`. Regenerated with `rsa:4096 -sha256` and
  Bun accepted it first try. **Lesson:** for max client compatibility on
  a self-signed cert, stick with RSA + SHA-256 until ED25519 is universal.

### Live verification (all from STANDBY_HOST)

- HTTPS `/health` via Tailscale → 200, cert validated against tls.crt ✓
- HTTPS `/health` via campus IP → 200 ✓
- `/v1/chat/completions` via HTTPS → `"HTTPS_OK"` in 1.8 s ✓
- `/v1/messages` (Anthropic surface) via HTTPS → structured thinking + text
  content block ✓
- OpenCode (Bun) via `NODE_EXTRA_CA_CERTS` → `"RSA_OK"` ✓
- Allowlist deny test: temporarily restricted to `127.0.0.0/8`, hit from
  STANDBY_HOST's Tailscale IP → HTTP 403 ✓; restored → 200 ✓

---

## Long-context investigation (2026-06-29 evening)

**Goal:** raise the served context window from 128K toward 0.5M–1M, the
model's native `max_position_embeddings=1,048,576`.

### What we measured

Pre-deployment, I estimated per-token KV at ~90 KB (assuming MLA-style
latent compression: kv_lora_rank=512 + qk_rope_head_dim=64 across 78 layers
at bf16). That would have made 1M context for 3 concurrent sessions fit in
~270 GB of KV cache — well under the ~424 GB free post-weights on 8× H200.

**Empirical reality:** SGLang's DSA backend allocates ~1 MB per token slot,
~10× what MLA math suggests. The extra goes to indexer state per layer,
page metadata (page_size=64), and write-policy bookkeeping. From the
worker boot log: `max_total_num_tokens=224256` at `mem_fraction_static=0.80`
on 8× H200.

### Two probes, two failures

1. **`max_model_len=786432` at `mem_fraction_static=0.80`** (worker 25875)
   - Engine accepted up to **181,817 actual tokens** (4.5-6.7 s TTFT)
   - HTTP 400 on anything above ~224K: `"Input length exceeds the maximum allowed length (224250 tokens)"`
   - The `context_len=786432` was advisory; the hard cap was `max_total_num_tokens`

2. **Hierarchical KV cache** (`enable_hicache=true`, `hicache_ratio=6.0`,
   worker 25940)
   - First boot OOM'd at CUDA-graph capture — `mem_fraction=0.85` left only
     1.85 GB free per GPU; graph capture needed 1.94 GB. Backed off to 0.82.
   - Pool grew slightly: `max_total_num_tokens=253824` (vs 224K without).
   - **Hicache does NOT extend the per-request KV cap.** A 300K-token
     request still got HTTP 400 at 253,818.
   - **3× slowdown on warm requests:** the 200K probe took 20.5 s vs 6.7 s
     without hicache. The write-through write policy + page-tier
     bookkeeping costs real time per page.

### Why hicache didn't help

Reading SGLang internals: `enable_hierarchical_cache` extends the **radix
prefix cache** (the inter-request prefix-sharing structure) into a CPU
tier, NOT the per-request KV pool. It helps when multiple requests share
a common prefix (e.g. system prompt); it does nothing for a single
in-flight request that needs more KV slots than the GPU pool provides.

For DSA models where each decode step only attends to top-K tokens, you
might *think* the rest could live on CPU — but SGLang's current
implementation requires the entire prefix's KV to be resident before the
top-K kernel runs. No streaming/page-fault path.

### Where the ceiling actually sits

| `mem_fraction_static` | KV pool (GB) | Max single request | Notes |
|---|---:|---:|---|
| 0.85 | ~169 | ~170K | Phase-4 baseline; conservative |
| **0.80** | **~226** | **~250K** | what we shipped |
| 0.75 | ~282 | ~280K | possible but activation-tight |
| 0.70 | ~338 | ~336K | risky — graph capture barely fits |
| 0.65 | ~395 | ~393K | very tight; weight floor at 704 GB |
| <0.62 | — | OOM at boot | weights don't fit in `static` budget |

### Real paths to >256K context on this hardware

- **FP8 KV cache** — would halve per-token storage. SGLang ships `fp8_e4m3`
  KV only on Blackwell (B200), not Hopper. Re-evaluate when SGLang adds
  Hopper FP8 KV.
- **Sequence parallel** — SGLang has DSA prefill context-parallel options
  (`enable_dsa_prefill_context_parallel`); could split a long prompt across
  GPUs. Untested for this model.
- **Bigger HBM box** — 16× H200 (multi-node) doubles available KV pool to
  ~850 GB → ~850K single-request. Means re-validating multi-node MPI/Ray
  paths, which we explicitly punted on.
- **Different model** — Mamba-style or other sub-quadratic-KV models would
  hit any context ceiling we wanted, at the cost of accuracy on the
  benchmarks GLM-5.2 dominates.

### Settled config (interim) — then re-opened by FP8 KV

`max_model_len = 262144` (256K), `gpu_memory_utilization = 0.80`,
`enable_hicache = false`. Doubles the original 128K with no perf
regression. We left it here for a few hours believing the per-token KV
floor was an architectural limit.

### FP8 KV cache breakthrough — 512K landed

A user-prompted re-investigation: try `--kv-cache-dtype fp8_e4m3` despite
the cookbook saying it's Blackwell-only. **It works on Hopper in SGLang
v0.5.14.** When passed together with the default (DSA) attention backend,
SGLang auto-routes both prefill and decode to a new fused kernel:

```
Set DSA backends for fp8_e4m3 KV Cache: prefill=flashmla_kv, decode=flashmla_kv.
```

This replaces the prior `flashmla_sparse` (prefill) + `fa3` (decode) pair
with a single FP8-KV-aware `flashmla_kv` kernel for both phases. Effect:

| Metric | bf16 KV (prior) | **FP8 KV (new)** | Δ |
|---|---:|---:|---|
| `max_total_num_tokens` | 298,176 | **540,864** | **+81%** |
| `max_model_len` (configured) | 297,984 | **524,288 (512K)** | +76% |
| TTFT short prompt (p50) | 0.10 s | 0.066 s | −30% |
| Decode single (long) | 80.9 tok/s | 76.0 tok/s | −6% (within noise) |
| Aggregate k=4 concurrent | 245.6 tok/s | 239.4 tok/s | −3% |
| TTFT concurrent k=4 (p50) | 0.41 s | 0.17 s | −58% |

Verified empirically: 500K-token prompts accepted and processed in
~25 s wall (prefill dominates; decode throughput unchanged). Anthropic
`/v1/messages` surface and OpenCode tool-calling unaffected.

### Final settled config (2026-06-29 evening)

```toml
[backend_args]
max_model_len          = 524288       # 512K
gpu_memory_utilization = 0.85
kv_cache_dtype         = "fp8_e4m3"   # the prize
# attention_backend left unset (= DSA auto)
```

OpenCode client `limit.context = 524288`. Three concurrent sessions can
each have ~170K-token contexts in the same KV pool.

Gotcha #32 filed: cookbook claims about platform-specific features should
be re-tested per SGLang release; the FP8-KV-on-Hopper claim was already
stale in v0.5.14.

### Post-script — vLLM+LMCache also can't reach 1M (2026-06-29 evening, +2h)

After FP8 KV landed, one more 1M-context attempt via vLLM 0.23.0 +
LMCache CPU offload (`--kv-transfer-config '{"kv_connector":
"LMCacheConnectorV1","kv_role":"kv_both"}'` + `LMCACHE_MAX_LOCAL_CPU_SIZE=400`).
The architecture-research agent reported LMCache as the proper production-
ready CPU spill path in vLLM (newer than the old `--swap-space` flag).

Result: same architectural wall. vLLM's pre-startup KV validation refused
to boot at max_model_len=1M, reporting estimated ceiling of **551,424**
tokens with `gpu_memory_utilization=0.92`. The LMCache CPU pool is **not
counted** toward per-request KV — just like SGLang's `enable_hierarchical_cache`,
it extends the cross-request prefix cache only.

This is a **second independent confirmation** of the same architectural
pattern: no vendor (vLLM, SGLang, TRT-LLM) has shipped per-token GPU↔CPU
paging for attention kernels. The attention kernel expects contiguous K/V
in HBM throughout the request's lifetime. PCIe bandwidth (~50× slower
than HBM) makes per-token streaming impractical even if implemented.

Gotcha #33 filed. The `models/glm-5.2-vllm-lmcache.toml` is retained as a
documented "tried, failed for this reason" config; production stays at
SGLang FP8 @ 512K. Real paths to >540K per-request would need different
hardware (Blackwell), FP4 KV (not implemented), or sequence parallel
(untested for GLM-5.2). Deferred indefinitely.

### Three gotchas filed

- **#29** — SGLang's reported `context_len` is advisory; the hard
  per-request cap is `max_total_num_tokens` (the GPU KV pool size). Both
  numbers appear in the boot log; trust the smaller.
- **#30** — Hicache extends the *radix prefix cache* across requests, not
  the per-request KV pool. Helps multi-turn sessions with shared prefixes;
  no help for single long-prompt requests. Also adds ~3× per-request
  latency under write-through policy.
- **#31** — Enabling hicache shifts memory accounting enough that the
  CUDA graph capture phase can OOM at the same `mem_fraction_static` that
  worked without it. Back off `mem_fraction_static` by at least 0.03 when
  flipping hicache on.

---

## What was explicitly deferred (not in scope)

- **Phase 4 — DeepSeek-V4 onboarding.** When the model is released, add
  `models/deepseek-v4.toml` with `tool_call_parser="deepseek_v4"`,
  `reasoning_parser="deepseek_v4"`. Roughly mechanical.
- **Phase 6 — auto-renewing Let's Encrypt cert via DNS-01.** Would need
  campus DNS coordination. Not worth it for 3-5 users.
- **Per-token rate limiting** — not needed at our scale.
- **Audit log analytics** — journald is enough.
- **Multi-tenant quotas / billing** — out of scope.
- **OpenAI / Anthropic API parity beyond what vLLM/SGLang expose natively**
  — translation layer would be a project on its own.
- **TensorRT-LLM** — re-evaluate when v1.3 GA ships with GLM-5.2 in the
  supported-models matrix.
- **llama.cpp** — never fits this hardware shape; skip permanently.
- **CUDA graphs on vLLM** — re-test on vLLM 0.24+; for now stay
  `--enforce-eager`.

## The 28 numbered gotchas

A consolidated index lives in [GOTCHAS.md](GOTCHAS.md). They span every
phase and several distinct surfaces (apptainer environment leaks, PBS
quirks, OpenSSH version differences, parser-name registry conventions,
filesystem-clock granularity, TLS algorithm choices). The pattern: every
~3 hours of dev time produced ~1 numbered gotcha.
