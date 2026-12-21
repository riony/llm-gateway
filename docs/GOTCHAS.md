# Gotchas

Numbered footguns encountered while building this gateway, with root cause +
fix. They're load-bearing: skipping the fix breaks something specific. The
numbering matches references in commit history and the `internal notes`
memory file.

## Container / apptainer environment leaks

### #1 — APPTAINER_HOME NFS leak via `/usr/local/apptainer/1.4.1/.local/`

**Symptom:** Inside the container, Python's `site` module loads stale
packages (e.g. an old `transformers`) from `$HOME/.local/lib/.../site-packages`
that don't exist locally but are NFS-mounted and visible.

**Cause:** `module load apptainer/1.4.1` sets `APPTAINER_HOME=/usr/local/
apptainer/1.4.1`. Apptainer treats this as `$HOME` inside the container.
Python's user-site loader looks at `$HOME/.local/...` → NFS-mounted dir
with stale packages.

**Fix:** `apptainer exec --cleanenv --env HOME=${USER_CACHE_ROOT}/home ...`.
Located in `pbs/_backends/{vllm,sglang}.sh` → `_vllm_apptainer_cmd()`.

### #2 — Python user-site loading needs disabling

**Symptom:** Even with `HOME` overridden, Python still loads packages from
the host user-site if `PYTHONNOUSERSITE` isn't set.

**Fix:** `apptainer exec --env PYTHONNOUSERSITE=1 ...` in addition to the
HOME override. Belt-and-braces.

### #3 — flashinfer/triton/torch caches need writable persistent dirs

**Symptom:** First inference dies with
`Assertion failed: !cubin.empty() || isPathValid(path_)` because flashinfer
can't find precompiled cubins, OR torch.compile crashes trying to write to
a read-only $HOME.

**Fix:** All four cache env vars set to subdirs of
`${USER_CACHE_ROOT}=/SHARED_STORAGE/.../.cache/llm-gateway`:
```
FLASHINFER_CACHE_DIR=$USER_CACHE_ROOT/flashinfer
TRITON_CACHE_DIR=$USER_CACHE_ROOT/triton
TORCHINDUCTOR_CACHE_DIR=$USER_CACHE_ROOT/torch/inductor
HF_HOME=$USER_CACHE_ROOT/huggingface
XDG_CACHE_HOME=$USER_CACHE_ROOT
```

## NCCL / InfiniBand

### #4 — Missing `/dev/infiniband` bind silently regresses to TCP

**Symptom:** Multi-GPU works but the all-reduce is 10× slower than expected.
No error in logs.

**Cause:** Without `--bind /dev/infiniband:/dev/infiniband`, the container
can't see the IB verbs. NCCL falls back to TCP over the management NIC.

**Fix:** Include `--bind /dev/infiniband:/dev/infiniband` in
`APPTAINER_BINDS`. Set in `pbs/common/hpc_env.sh` (cluster-wide).

### #5 — NCCL env doesn't propagate through `pbs_tmrsh` to worker raylets

**Symptom:** Single-node TP works. Multi-node TP works for the head but
worker raylets fall back to TCP NCCL.

**Cause:** `pbs_tmrsh` (HPC-X's SSH-without-SSH for PBS-allocated nodes)
does NOT inherit the local environment. `apptainer exec` doesn't either
without explicit `--env`.

**Fix:** Pass NCCL env vars as `--env NCCL_IB_HCA=… --env NCCL_SOCKET_IFNAME=…`
on BOTH the head's apptainer command AND inside the `pbs_tmrsh` remote
script for each worker raylet. See `_backends/vllm.sh:vllm_start_ray_cluster()`.

### #6 — `IB_HCA="mlx5"` glob picks unconnected HCAs

**Symptom:** NCCL bring-up fails with timeouts on `mlx5_6` / `mlx5_7`.

**Cause:** The the GPU cluster compute nodes have 10 mlx5 devices, but only
mlx5_0..5,8,9 are wired up. The glob "mlx5" matches all 10, including
disconnected ones.

**Fix:** Explicit list:
`IB_HCA="mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_8,mlx5_9"`. Lives
in `pbs/common/hpc_env.sh`.

## Worker.pbs / idle loop

### #7 — Idle backstop on `request_success_total` kills long streams

**Symptom:** Worker shuts down mid-streaming-request after 20 min idle even
though the stream is still emitting tokens.

**Cause:** `vllm:request_success_total` only ticks when a request **completes**.
A 30-minute streaming generation looks idle for the entire duration.

**Fix:** Use a combination of in-flight signal AND token-rate ticks:
```
busy =  num_requests_running + num_requests_waiting > 0
     OR generation_tokens_total has incremented since last check
```
See worker.pbs idle loop. Reset clock if `busy=1`.

### #8 — JSON via heredoc emits invalid JSON for `"`-containing fields

**Symptom:** Gateway can't parse a registry file because the model name
contained a quote.

**Cause:** `cat <<EOF` substitutes bash variables into the heredoc without
JSON-escaping.

**Fix:** Build JSON via `python3 -c 'import json; json.dump(...)'`,
passing values through env vars (`PYTHON_SAFE_FIELD=$BASH_VAR python3 -c …`).
Used in worker.pbs's `write_registry()`.

### #9 — pbs_tmrsh shell strings via interpolation = RCE

**Symptom:** A malicious model TOML with `name = "; rm -rf ~; #"` could
execute arbitrary shell on a compute node.

**Cause:** Original code did `pbs_tmrsh "$node" bash -c "ray start …
--head-ip=${HEAD_IP} …"` — direct interpolation.

**Fix:** Pass values POSITIONALLY:
```bash
pbs_tmrsh "$node" bash -lc 'sif="$1"; head_ip="$2"; ...' \
  ray-start "$VLLM_SIF" "$HEAD_IP" "$RAY_PORT" ...
```
Plus strict regex validation on every TOML value (`^[A-Za-z0-9._-]+$` etc.)
before splicing anywhere.

### #10 — TP=8 across 2 nodes regresses, not improves

**Symptom:** vLLM with `tensor_parallel_size=16` (8 GPUs × 2 nodes) is
slower than TP=8 with PP=2.

**Cause:** Tensor parallelism does dense all-reduces every layer. Over
the inter-node link those all-reduces saturate IB and add latency.
Pipeline parallelism does point-to-point transfers, much friendlier to IB.

**Fix:** For multi-node, always TP=8 inside-node × PP=N across-nodes. NOT
TP=(8×N). Documented in vLLM multi-node guide.

### #11 — `set -euo pipefail` + grep-no-match aborts the polling loop

**Symptom:** Polling for `ray status` to converge: loop exits on iteration
1 with no error because `grep -oE` returns 1 when there's no match yet
(Ray hasn't started).

**Cause:** Pipefail propagates the first non-zero exit.

**Fix:** `|| true` on every `grep`/`awk` inside the polling loop AND wrap
the whole pipe in `{ ... } 2>/dev/null || true`. Visible in
`vllm.sh:vllm_wait_ray_cluster()`.

## PBS / cluster-side

### #12 — PBS 2025.2.2 rejects `-W init_work_dir=...`

**Symptom:** `qsub` exits 15002 with no useful message.

**Fix:** Don't use `-W init_work_dir=`. Set cwd inside the job script
(`cd "${PBS_O_WORKDIR}"`).

### #13 — `dm1` (datamover node) has no `module` command

**Symptom:** `stage_model.sh` errors with `module: command not found`.

**Fix:** `command -v module` guard around every `module load`. dm1 uses
system Python 3.9.25 directly; that's enough for `hf download`.

### #14 — HF Hub 1.x renamed `huggingface-cli` → `hf`

**Symptom:** `huggingface-cli download …` fails with "command not found"
after a fresh `pip install huggingface_hub`.

**Other changes in HF 1.x:**
- `[hf_transfer]` extras key removed → install as separate package:
  `pip install huggingface_hub hf_transfer`
- `--resume-download` is now the default; pass no flag

**Fix:** `hf download "$HF_REPO" --local-dir "$WEIGHTS_DIR" --max-workers 8`.

### #15 — `vllm-openai` container ships without Ray

**Symptom:** Multi-node bring-up fails with "no module named ray" inside
the apptainer exec.

**Cause:** `docker://vllm/vllm-openai:v0.23.0` doesn't include Ray.

**Workaround:** Short-circuit `vllm_start_ray_cluster()` and
`vllm_wait_ray_cluster()` when `NNODES≤1`. Single-node uses vLLM's `mp`
(multiprocessing) executor backend, no Ray needed.

For real multi-node: rebuild the SIF with `pip install ray` baked in. Not
on the critical path for our 1-node FP8 deployment.

## vLLM-specific

### #16 — `--enforce-eager` required for GLM-5.2-FP8 on TP=8

**Symptom:** vLLM hangs at 88% during CUDA graph capture. Only 3 of 8 TP
workers finish; 5 wait on a missing barrier indefinitely.

**Cause:** A torch.compile / CUDA-graph bug in vLLM 0.23.0 specific to
FP8 MoE on `glm_moe_dsa`. We re-tested without the workaround on 2026-06-29
(worker 25529) — the hang has moved to `torch._inductor.graph.
_compile_to_module` but still produces a `shm_broadcast` deadlock across 7
of 8 ranks. Bug is still present.

**Fix:** `--enforce-eager` (disables CUDA graphs entirely). ~15× slower
decode but boots reliably. Document the loss in
[BACKEND_COMPARISON.md](BACKEND_COMPARISON.md). Re-enable when vLLM 0.24+
ships a fix.

### #17 — FlashInfer FP8 GEMM cubin missing in container

**Symptom:** First inference dies with
`Assertion failed: !cubin.empty() || isPathValid(path_)`.

**Cause:** The flashinfer wheel in the vllm-openai container lacks
precompiled cubins for the FP8 path on Hopper. JIT compile target is
attempted but writes to a read-only $HOME.

**Fix:**
- `--linear-backend cutlass` bypasses the flashinfer linear path.
- Leave `--moe-backend` at `auto` (forcing `cutlass` errors with
  "CUTLASS FP8 MoE backend is disabled for this configuration"; the
  auto path picks a working backend).
- Plus writable caches per Gotcha #3.

### #18 — HEAD_IP must be IPv4 (`getent ahostsv4`)

**Symptom:** Smoke curl `http://${HEAD_IP}:${PORT}/v1/models` from inside
the same node fails with connection refused, even though the worker is
clearly bound.

**Cause:** `getent hosts` was returning the IPv6 link-local address first
(`fe80::da94:24ff:febc:434a`). vLLM binds 0.0.0.0 (IPv4 only). Probes to
the v6 address fail.

**Fix:**
```bash
HEAD_IP=$(getent ahostsv4 "${HEAD_NODE}" | awk '/STREAM/ {print $1; exit}')
[ -n "${HEAD_IP}" ] || HEAD_IP=$(hostname -I | awk '{print $1}')
[ -n "${HEAD_IP}" ] || HEAD_IP="${HEAD_NODE}"
```

## Gateway (Phase 2+)

### #19 — Campus web filter blocks `Host: 127.0.0.1` even on loopback

**Symptom:** Gateway's httpx proxy to `http://127.0.0.1:<lport>` returns a
403 with a "Web Page Blocked" HTML page from the campus filter — even
though the connection is loopback and the bytes traverse an SSH tunnel.

**Cause:** Layer-7 deep packet inspection by the campus filter recognizes
`Host: 127.0.0.1` as a known SSRF / port-scan pattern and intercepts. The
fact that the connection is loopback doesn't help — the filter is on the
network path between source and dest interception layer.

**Bisected by header content:** `Host: 127.0.0.1` → 403. `Host: localhost` →
200. `Host: anything-else` → 200.

**Fix:** httpx upstream URL uses `http://localhost:<lport>`, not
`http://127.0.0.1:<lport>`. Both `proxy_passthrough` and
`proxy_with_coldstart_sse` in `proxy.py`.

### #20 — Token-store mtime reload races

**Symptom:** Rapid `gateway-admin revoke && gateway-admin issue` could
leave the gateway serving the stale token set — the gateway's mtime cache
check matched the previous read because both writes landed in the same
nanosecond bucket on ext4.

**Cause:** First version used only `st.st_mtime_ns` for cache
invalidation. ext4's mtime granularity isn't fine enough to distinguish
back-to-back atomic-replace operations.

**Fix:** Widen the fingerprint to `(mtime_ns, inode, size)`. Atomic
`tmp + replace()` always changes the inode, so the check always
invalidates regardless of timestamp granularity. See
`tokens.py:_load_locked()`.

### #21 — vLLM 0.23.0 parser names are registered in `__init__.py`, not per-module

**Symptom:** Grepping `register_module` to find the right
`--tool-call-parser` value returns nothing useful for GLM.

**Cause:** vLLM 0.23.0 uses **lazy module registration** for parsers — the
registry is built from a dict in `vllm/tool_parsers/__init__.py` and
`vllm/reasoning/__init__.py`. Individual parser files don't have
`@register_module` decorators.

**Fix:** Read the `register_lazy_module(...)` dict in `__init__.py`. For
GLM-5.x:
- `tool_call_parser = "glm47"` (handles streaming-string improvements per
  upstream issue #32829; backwards-compatible with GLM-4.5 / 5.2 emission
  format)
- `reasoning_parser = "glm45"` (the only glm-family reasoning parser
  registered)

For DeepSeek-V4 onboarding: `deepseek_v4` for both.

### #22 — SSH ControlMaster expires after `ControlPersist=30m` of idle

**Symptom:** After a weekend, the next request submits a worker that boots
fine, but `ssh -O forward` fails with rc=255 "Control socket connect:
No such file or directory". Gateway logs a Python traceback in journald
but the SSE response to the client is empty.

**Cause:** Default `ControlPersist=30m` means the multiplexed master exits
after a 30-min traffic gap. Until the next request comes in, the gateway
thinks everything's fine.

**Fix:** Two layers:
1. `ssh.SSHMaster.ensure_alive()` checks via `ssh -O check` and (re)starts
   the master under a lock if dead. Both `exec_remote()` and
   `open_forward()` call it as their first line.
2. Default config bumped to `ssh_persist = "yes"` (never expires).
   Self-heal is then belt-and-braces.

### #23 — `AUTH OPEN` warning was a false alarm with tokens_file only

**Symptom:** Service log says
`AUTH OPEN — no bearer tokens configured` even though tokens.json exists
with active entries.

**Cause:** Startup check only looked at `cfg.bearer_tokens` (the dev
plaintext list), ignoring `cfg.token_store`. Auth path was always correct
(401/200); only the warning was misleading.

**Fix:** Check both:
```python
has_dev_tokens   = bool(cfg.bearer_tokens)
has_store_tokens = bool(cfg.token_store and not cfg.token_store.empty())
if not (has_dev_tokens or has_store_tokens):
    log.warning("AUTH OPEN ...")
```

## SGLang-specific

### #24 — SGLang omits `usage` from streaming responses by default

**Symptom:** Benchmarks against SGLang report 0 completion tokens for
every streaming request.

**Cause:** SGLang implements the OpenAI spec correctly — `usage` in
streamed responses is opt-in via `stream_options.include_usage=true`.
vLLM is more permissive and emits it either way.

**Fix:** Always include `"stream_options": {"include_usage": true}` in
request bodies when you need token counts in a stream. `bench_backend.py`
sets it unconditionally.

### #25 — GLM-5.2 chat template injects a system prompt by default

**Symptom:** First reasoning-disabled bench showed huge variance because
the model still prepended thinking.

**Cause:** `chat_template.jinja` prepends
`<|system|>Reasoning Effort: <effective>` whenever `enable_thinking` is
true (the default).

**Fix:** Benchmarks that want clean decode-rate numbers should set
`chat_template_kwargs.enable_thinking=false` in the request body. The
template then skips the system prompt and emits `<think></think>` (empty)
to keep the chat-template grammar valid.

Production clients (OpenCode, Claude Code) leave it on.

## Phase 5 — secondary gateway

### #26 — OpenSSH 8.0 `ssh -MNf` hangs under asyncio.create_subprocess_exec

**Symptom:** Gateway on Rocky 8 (OpenSSH 8.0p1) hangs at "starting ssh
master" indefinitely. Service is "active" per systemctl, but uvicorn
never binds to its port. Ubuntu 24.04 (OpenSSH 9.x) doesn't show this.

**Cause:** `ssh -MNf` daemonizes by fork-and-exit-parent. The daemon child
inherits any PIPE'd stdout/stderr from `asyncio.create_subprocess_exec`.
As long as the daemon holds those FDs open (it does, never closes them),
`proc.communicate()` waits forever for them to close.

**Fix:** `stdin=stdout=stderr=DEVNULL + start_new_session=True` on the
create_subprocess_exec call. We lose the exact ssh error message on
failure, but `check()` already covers the "did it work?" question.

```python
proc = await asyncio.create_subprocess_exec(
    *args,
    stdin=asyncio.subprocess.DEVNULL,
    stdout=asyncio.subprocess.DEVNULL,
    stderr=asyncio.subprocess.DEVNULL,
    start_new_session=True,
)
await proc.wait()
```

See `ssh.py:SSHMaster.start()`.

### #27 — Stale ControlPath socket silently disables multiplexing

**Symptom:** Gateway restarts and `ssh -O check` succeeds (because some
old stray ssh process still holds the socket alive), but actual `ssh`
operations behave as if there's no master.

**Cause:** `ssh -MNf -o ControlPath=PATH` against an EXISTING path prints
`ControlSocket … already exists, disabling multiplexing` and exits 0
without creating a new master. The client believes the master is up
(because `check()` finds the orphan process), but it's not the master
we just tried to start.

**Fix:** `Path(self.control_path).unlink(missing_ok=True)` before every
`ssh -MNf`. Already present in `ensure_alive()`; now also in `start()`.

## Phase 6 — TLS

### #28 — Bun's TLS stack rejects ED25519 self-signed certs

**Symptom:** OpenCode (Bun-compiled binary) fails to connect to the
HTTPS gateway with cryptic `Error: unknown certificate verification error`.
Setting `NODE_TLS_REJECT_UNAUTHORIZED=0` doesn't help. Other clients
(curl, openssl s_client, Python httpx, Node 22) accept the cert fine.

**Cause:** Bun's TLS implementation uses BoringSSL with stricter validation
rules; doesn't trust ED25519 self-signed certs out of the box.

**Fix:** Regenerate the cert with `rsa:4096 -sha256`:
```bash
openssl req -x509 -newkey rsa:4096 -nodes -days 3650 -sha256 \
  -keyout tls.key -out tls.crt \
  -subj "/CN=llm-gateway" \
  -addext "subjectAltName=IP:..,DNS:.."
```

**Lesson:** For self-signed certs distributed to mixed clients, stick with
RSA-2048/4096 + SHA-256 until ED25519 support is universal. We'll revisit
in 2030.

## Long-context investigation (Phase-6 long-ctx work)

### #29 — SGLang `context_len` is advisory; `max_total_num_tokens` is the real cap

**Symptom:** Set `max_model_len=786432` expecting 768K-token requests to
work. Engine accepted prompts up to ~224K and returned HTTP 400 on
anything larger: `"Input length (227277 tokens) exceeds the maximum
allowed length (224250 tokens)"`.

**Cause:** SGLang's `--context-length` flag tells the engine "the model
architecture supports up to this many positions," not "this is what you
can serve." The actual per-request hard cap is `max_total_num_tokens`,
the KV pool capacity computed from `mem_fraction_static` × HBM. Both
numbers appear at the bottom of the server_args block in the boot log;
trust the smaller one.

**Fix:** Read `max_total_num_tokens` from the boot log and set
`max_model_len` no higher than that. Don't trust the model's
`max_position_embeddings`; the engine's pool sizing is the real constraint.

### #30 — `enable_hierarchical_cache` does NOT extend per-request KV

**Symptom:** Enabled `--enable-hierarchical-cache --hicache-ratio 6.0`
hoping to use the 2 TB of compute-node RAM as a KV spillover pool for
1M-token requests. `max_total_num_tokens` barely budged (224K → 254K)
and requests beyond that still got HTTP 400. Worse, the 200K probe that
ran in 6.7 s without hicache took **20.5 s with hicache enabled** — the
write-through page bookkeeping adds real latency.

**Cause:** Hicache extends the **radix prefix cache** (the inter-request
prefix-sharing tree), not the per-request KV pool. It speeds up
multi-turn sessions with shared prefixes; it does nothing for a single
in-flight request that needs more KV slots than the GPU pool has. For
DSA models the kernel still requires the entire context's KV resident
before top-K attention runs — there's no page-fault path.

**Fix:** Leave hicache OFF for long-prompt workloads. To grow per-request
context: lower `mem_fraction_static` (bounded by the weight floor), use
sequence-parallel inference, or wait for FP8 KV on Hopper.

### #33 — vLLM's LMCache CPU offload does NOT extend per-request KV either

**Symptom:** Set `--kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}'` with `LMCACHE_MAX_LOCAL_CPU_SIZE=400`. Engine refused to start at `max_model_len=1048576`:

```
ValueError: To serve at least one request with the model's max seq len (1048576),
(60.02 GiB KV cache is needed, which is larger than the available KV cache
memory (31.57 GiB). Based on the available memory, the estimated maximum
model length is 551424.
```

The pre-startup validation counts the **GPU pool only**; the LMCache CPU pool is invisible to it. At `gpu_memory_utilization=0.92` the per-request ceiling is ~551K — essentially identical to SGLang FP8's 540K.

**Cause:** Like SGLang's `enable_hierarchical_cache` (GOTCHAS #30), LMCacheConnectorV1 is a **cross-request prefix cache extension**, not per-request KV streaming. Multiple requests sharing a system prompt get cheap prefix re-use across the GPU↔CPU boundary; a single 1M-token request still needs its KV fully GPU-resident throughout its lifetime.

**Architectural reality:** No vendor — vLLM, SGLang, TRT-LLM — has shipped per-token GPU↔CPU paging for attention kernels. The attention kernel expects contiguous K/V tensors in HBM at every decode step. PCIe is ~50× slower than HBM bandwidth, so streaming per-token wouldn't be practical even if it were implemented.

**Fix:** None at the backend layer. Real paths to >540K per-request context:
- FP4 KV cache (not yet implemented for `glm_moe_dsa`)
- Sequence parallel (`enable_dsa_prefill_context_parallel` in SGLang — untested)
- Multi-node TP+PP (more aggregate HBM)
- Newer hardware with native FP8-KV (Blackwell) or coherent CPU memory
- Different model with sub-quadratic KV (Mamba-style)

**Lesson:** "CPU offload" in LLM serving today means **prefix cache extension**, not per-request KV expansion. We verified this twice — once with SGLang hicache (GOTCHAS #30) and again with vLLM LMCache. The pattern is industry-wide as of mid-2026.

---

### #32 — FP8 KV cache DOES work on Hopper in SGLang v0.5.14, despite the cookbook saying "Blackwell-only"

**Symptom (or rather, a missing problem):** The Phase-4 research and SGLang cookbook explicitly said
> "On Hopper/H200, KV-cache auto = bf16 (fp8_e4m3 only on Blackwell, where DSA routes through TRT-LLM backend)"
so we left `kv_cache_dtype` at the default for the first month of operation, capping context at ~298K.

**Reality (2026-06-29 evening):** Pass `--kv-cache-dtype fp8_e4m3` while keeping `--attention-backend` at the default (`dsa`), and SGLang v0.5.14 prints:

```
Set DSA backends for fp8_e4m3 KV Cache: prefill=flashmla_kv, decode=flashmla_kv.
```

It auto-routes BOTH prefill and decode to the FP8-KV-aware `flashmla_kv` kernel pair, replacing the prior `flashmla_sparse`/`fa3` combo. KV cache halves per-token storage → max_total_num_tokens roughly doubles (298K → 540K at mem_fraction=0.85). Decode throughput is unchanged within noise. TTFT is actually ~30% better (the new kernel is fused tighter).

**Fix:** Set `kv_cache_dtype = "fp8_e4m3"` in the model TOML. Don't override `attention_backend` — let SGLang auto-detect and route to the right kernels.

**Lesson:** Cookbook claims that say "feature X is platform Y only" should be **verified empirically** every release, not taken as eternal truth. SGLang lands kernels quarterly; what was Blackwell-only in 0.5.10 might be everywhere by 0.5.14. Cost of testing: one cold boot (~5 min warm). Cost of believing the cookbook for a month: served 1.8× less context than possible.

---

### #31 — Enabling hicache OOMs CUDA-graph capture at the same `mem_fraction_static` that worked without it

**Symptom:** With `mem_fraction_static=0.85` and no hicache, worker boots
fine. Flip `enable_hierarchical_cache=true` at the same memory fraction
and the worker crashes during CUDA graph capture: `"CUDA out of memory.
Tried to allocate 1.94 GiB. GPU 0 has a total capacity of 139.80 GiB of
which 1.85 GiB is free."` — short by ~100 MB.

**Cause:** Hicache's per-page metadata + write-through staging buffers
live on GPU and tighten the post-static available memory just enough to
overflow the graph-capture buffer. Visible in the boot log: per-GPU KV
size grew from 23.68 GB (no hicache) → 27.82 GB (hicache @ same
mem_fraction).

**Fix:** When flipping hicache on, back off `mem_fraction_static` by
≥0.03 (e.g. 0.85 → 0.82) to give graph capture room. Or disable
hicache entirely (we did).

---

### #34 — SGLang `/metrics` is off by default; worker idle-loop silently fell back to a pure clock timer

**Symptom:** Worker.pbs idle backstop has been "working" for months on
SGLang in the sense that workers do eventually idle out at exactly the
configured timeout — but never because of activity-aware reset. Long
streaming generations that crossed the 20-min mark were at risk of being
torn down mid-stream.

**Cause:** Two compounding defaults:
1. SGLang ships `/metrics` **off** by default (vLLM ships it on). Without
   `--enable-metrics`, the SGLang server returns `{"detail":"Not Found"}`
   on `GET /metrics`.
2. The worker.pbs idle loop's `scrape_metrics()` uses `curl -fsS` which
   exits non-zero on the 404 → `out=""` → loop hits its "scrape failed,
   keep last_active_at" branch every iteration. `last_active_at` never
   gets bumped, idle countdown ticks from boot, worker idles out
   regardless of actual traffic.

Additionally even when metrics WAS on (vLLM workers), the SGLang
launchers would have read the wrong prefix: the loop hardcoded
`vllm:num_requests_running` / `vllm:generation_tokens_total`, but SGLang
uses `sglang:num_running_reqs` / `sglang:generation_tokens_total`.

**Fix (commit @ 2026-06-30):**
1. Add `enable_metrics = true` to `models/glm-5.2.toml` (`backend_args`).
2. Parse + validate + export `ENABLE_METRICS` in `pbs/worker.pbs`.
3. Emit `--enable-metrics` from `pbs/_backends/sglang.sh` when true.
4. In the idle loop, pick metric NAMES by `${BACKEND}` (sglang prefix vs
   vllm prefix). Now activity scraping actually works end-to-end.

**Lesson:** "Defaults are on for tool X" does not generalize. Always
verify the assumed monitoring path WORKS (probe the endpoint and inspect
the body), not just that the code that should consume it is wired up.

---

### #35 — `deploy.sh --delete` wipes the cluster-side worker registry, orphaning live workers

**Symptom:** After a fresh `bash scripts/deploy.sh` to the cluster, the
gateway's `/v1/workers` suddenly returns `{"workers": []}` while
`qstat -u CLUSTER_USER` still shows the LLM worker as `R` (running). The
worker is alive and serving but invisible to the gateway, so the next
request boots a SECOND worker for the same model.

**Cause:** `deploy.sh` rsync's the project tree with `--delete`. The
local `state/workers/` directory on the workstation is always empty
(state lives on the cluster). Without `--exclude 'state/'`, rsync
deletes the cluster-side `state/workers/*.json` to match the empty
source → registry is gone → gateway's directory-watcher purges the
in-memory worker → orphan.

**Fix:** Added `--exclude 'state/'` to deploy.sh. Recover from past
incidents by `qdel`-ing the orphan and submitting a fresh worker via
`worker_submit.sh`.

**Lesson:** When using `rsync --delete` to push code, **explicitly
exclude any directory that is authored on the destination side**. The
state/ dir is one example; logs/ was already excluded for the same
reason.

---

### #36 — Caching-bar design: pool parity measures a proxy; hit rate is the quantity

**Symptom:** Round-1 HiCache A/B (2026-09-12, GLM-5.3, 6 bars pre-registered) failed
write_back on "device-pool parity >= 0.97x control" (510,272 vs 580,480 tokens =
0.879x) — while write_back was simultaneously the STRONGEST arm where it mattered:
c20 TPOT 121.8 ms vs write_through 228.7 ms and control 236.0 ms, and c20
token-weighted combined L1+L2 hit 0.471 vs write_through 0.136. The bar as written
fails the better configuration.

**Cause:** With a working host tier, the device pool is L1 and the host pool is L2;
the quantity users feel is the end-to-end hit rate (share of prompt tokens served
from cache vs re-prefilled cold). Device-pool size is a proxy that ignores L2
entirely. "A smaller L1 backed by a working L2 can beat a larger L1 alone."

**Fix:** Re-specify caching bars as: token-weighted combined L1+L2 hit rate >= X and
cold-prefill share <= Y, measured per concurrency leg. On this stack (v0.5.18) that
is computable two ways — `sglang:prefill_effective_tokens_total{mode=host_hit|device_hit|input}`
rates from /metrics, or offline from the engine log's
`Prefill batch ... #cached-token:` lines (token-weighted). Tooling: `r_hitrate.py` in
the spike dir (STANDBY_HOST `~/spike-vllm-hisparse/`). Round-2 bars were pre-registered with this metric (c20 hit
>= 0.40).

**Second lesson (crediting fixes):** a discrete cliff (host hits 55k -> 118 tok/s
between c12 and c20) is not bandwidth saturation — that shape is backpressure or a
fallback switching in. Characterize the mechanism (10-s instrumentation across the
transition, identify which counter moves with the cliff) BEFORE adopting a policy
change that "fixes" it; otherwise the fix is credited the way a no-op flag gets
credited (see the DSpark align-flag audit, 2026-09-11).

---

## Pattern observations

- ~1 numbered gotcha per ~3 hours of dev time. Most were filesystem-/
  environment-leak / version-skew bugs, NOT algorithm bugs.
- Three classes of bug repeated:
  - **Inherited FDs from parent process** (#26 + similar issues elsewhere)
  - **Filesystem cache invalidation** (#20)
  - **Silent fallback / silent disable** (#4, #15, #22, #24, #27)
- The pattern "X exits 0 but silently disables Y" is by far the worst.
  Always probe for the positive condition (does the thing actually work),
  not just the exit code.
- Strict regex validation of TOML inputs before any shell splice has paid
  off zero times in production (no malicious TOML ever appeared) and
  remains the single most important habit. Cost: ~10 lines of `_validate`.
