# GLM-5.3 — deployment notes

**Model:** `zai-org/GLM-5.3` — 753B FP8 MoE, `glm_moe_dsa` arch.
**Served as:** `glm-5.3` · **Tier L** — 1 node × 8 H200 · on-demand.
**Status:** onboarded + smoke/quality/context/decode validated — **not yet deployed**
(commit + worker registration held pending go).

## Model facts

- Architecture is **identical to GLM-5.2** (`glm_moe_dsa` / `GlmMoeDsaForCausalLM`);
  Z.ai states "every gain comes from post-training". `config.json` is byte-for-byte
  the same as GLM-5.2-FP8 except `transformers_version` (5.12.0 → 5.15.0).
  Served with the **GLM-5.2 recipe** (same SIF `sglang_v0515.sif`), *not* the
  flash's day-0 `glm5_next` build, which will not load `GlmMoeDsaForCausalLM`.
- 753B total · 78 layers · 256 routed + 1 shared experts (top-8 active) ·
  hidden 6144 · vocab 154880 · **1M context** · native FP8 (e4m3, block 128×128).
- Weights = **755.66 GB FP8** (141 safetensors shards) at
  `/SCRATCH_STORE/llm-models/glm-5.3`.
- **Thinking is always-on at the checkpoint.** `thinking.type: "disabled"` is
  explicitly unsupported in 5.3. `reasoning_effort` levels are `low / high / max`
  (no "xhigh"); **`max` is the default and Z.ai's stated recommendation for
  coding**. New chat-template knobs vs 5.2: `reasoning_effort` + `clear_thinking`
  (default false; strips thinking in chat scenarios when true).

## Current configuration (`models/glm-5.3.toml`)

| Setting | Value | Why |
|---|---|---|
| `max_model_len` | **503040** | the 1M-context setting in SGLang units (measured same as glm-5.2) |
| `tensor_parallel_size` | 8 | 755.66 GB / 8 = 94.5 GB/GPU, proven at 5.2 |
| `gpu_memory_utilization` | 0.85 | 0.90 risks CUDA-graph OOM (5.2 finding) |
| `kv_cache_dtype` | `fp8_e4m3` | 2× bf16 capacity; required for 1M ctx |
| `chunked_prefill_size` | 8192 | 32768 OOMs this arch (5.2 finding) |
| `max_running_requests` | 16 | few-user; does not change KV pool (see gotchas) |
| speculative | EAGLE, topk 1, 2 draft tokens, **rejection sampling on** | quality-neutral + ~5% decode |
| parsers | `reasoning_parser=glm45`, `tool_call_parser=glm47` | same as 5.2 |
| effort default | `enable_thinking_default=true`, `reasoning_effort_default="max"` | official rec |

## Onboarding validation (2026-08-29)

**Tier-0 smoke** (`54192.PBS_SERVER`) — passed. Weights present (`model dir: yes`),
boot 4 min, coherent output on say-ok / math / count; the `code` prompt exposed
the empty-`content` artifact (see gotchas).

**Phase 1 — quality gate** (`54508.PBS_SERVER`) — passed. EAGLE spec-decode is
output-neutral: 512-number monotonic integrity probe returned 0 gaps / 0 dups /
`finish=stop`, 4391 chars clean. Server config confirmed `tp 8`, `fp8_e4m3` KV.

## Configuration sweep — quality > context > speed

### Context sweep (`context_sweep`, 54521/54516)

All four `max_model_len` values boot healthy and serve at **flat** throughput.

| max_model_len | boot | throughput (16× 8K-in/1K-out) | KV `#tokens` |
|---|---|---|---|
| 503040 (491K) | 205 s | **804 tok/s** | 503040 |
| 262144 (256K) | 205 s | 741 tok/s | 503040 |
| 131072 (128K) | 205 s | 734 tok/s | 503040 |
| 65536 (64K) | 205 s | 747 tok/s | 503040 |

**Conclusion: context length setting is free.** Throughput is flat (±noise); more
importantly the KV pool reserves `#tokens: 503040` regardless of the flag —
SGLang sizes it from `mem_fraction_static`, not `--context-length`. There is no
throughput or memory benefit to dialing down. **Use the full 503040** (this
table originally mislabeled 503040 as "1M" — it is 491K tokens; see the 1M
investigation below for why 1M is not reachable).

### Decode sweep (`decode_sweep`, 54575)

1M context, 32× 2K-in/512-out decode-heavy load.

| case | boot | throughput |
|---|---|---|
| `nospec` (spec-decode OFF) | 220 s | 1097 tok/s |
| `base` (EAGLE 2-draft, 8K prefill) | 205 s | **1152 tok/s** (+5%) |
| `draft4` (≠4 — flag ignored, still 2-draft) | 205 s | 1365 tok/s ⚠️ |
| `prefill32k` (32K chunk) | 410 s | 1282 tok/s |

**Conclusion: keep EAGLE 2-draft + 8K prefill.** EAGLE gives a modest but real
~5% over no-spec and is quality-neutral (Phase 1). The `draft4` spike is the
*same* config as `base` (run-to-run noise on 14 s bursts: ±20%), and 32K prefill
only doubled boot time for no gain. The shipped TOML already matches `base` —
**no change warranted; the sweep validated the existing config rather than
improving on it.**

## Gotchas found in testing

**1M context is NOT reachable on this shape (2026-09-05 investigation).** The
model natively supports 1M, but the deployed 8×H200 TP=8 shape cannot serve it:

- Physics: 89.56 GB weights/GPU + 141 GB HBM → 48.7 GB free → 503,040-token
  fp8 KV pool (28.8 GB). 1M tokens needs ~57.6 GB/GPU — does not fit.
- Setting `--context-length 1048576` alone **boots but lies**: server
  advertises `context_len=1048576`, then rejects real >503K inputs with
  `400: Input length exceeds the maximum allowed length (503098)`. Admission
  is capped at `max_req_input_len = min(context_len, max_token_pool_size) - 5`
  (tp_worker.py:343).
- `--max-total-tokens 1048576` would need 2× physical KV — invalid.
- Hierarchical KV (`--enable-hierarchical-cache`) only extends the *radix*
  (prefix) cache to host RAM; per-request admission still caps at the GPU
  pool. Not a 1M path.
  Write policy under concurrency (v0.5.18, 2026-09-13): `write_through_selective`
  collapses at c16–c20, `write_back` holds ≥0.91 combined hit through c20 — see
  `docs/benchmarks/2026-09-13_glm53-hicache-round2.md`.
- HiSparse (`--enable-hisparse`, the DSA sparse-attention path, GLM-5
  supported): 4 validation legs (58550/58560/58593/58594/58596):
  - With EAGLE: crashes at boot — `register_mapping` never called on the
    draft path (`full_to_hisparse_device_index_mapping` AttributeError).
    Identical code in all SIFs v0515–v0518, so no version fix.
  - Without EAGLE, mem-fraction 0.85/0.80: `HiSparseCoordinator` OOMs —
    `req_to_host_pool` is `(slots × ctx/compress_ratio)` int64 **on GPU**;
    at 48 PBS-derived slots that is 16 GiB/GPU with only 3.97–13.14 free.
  - Without EAGLE + `--max-running-requests 16` (58596): **boots healthy,
    quality intact** — but admission STILL caps at the device pool
    (543,546 tokens): `max_token_pool_size` is the *device* pool; the
    host-backed hisparse tier is behind the admission gate. A >543K input
    400s.
- Net: on this 8×H200 shape the practical per-request context ceiling is the
  GPU KV pool (~503K–543K depending on slot count). 1M needs either a bigger
  shape (16×H200 PP=2 / 2 nodes), or an SGLang release where hisparse
  admission accounts for the host tier.

**Empty `content` on hard closed-ended prompts (thinking exhausts budget).**
257 thinking tokens consumed a 256-token `max_gen_toks` → `finish=length`,
empty `content`. This is the same checkpoint-level always-on behavior proven on
flash. There is **no clean server-side fix**: `enable_thinking=false` only
re-routes thinking into `content` (still truncates); SGLang
`thinking_budget` / `--enable-strict-thinking` are unenforced (#25536).
Benchmarks must run thinking-ON and **annotate the empty rate** — do not publish
the raw number as capability. Agentic (DeepSWE/SWE) loads are unaffected.

**`--speculative-num-draft-tokens` is silently ignored** by this SGLang build.
Passing 4 still reports `speculative_num_draft_tokens: 2` in `/get_server_info`.
EAGLE draft depth is `topk × steps`, not that flag — do not trust it in future
sweeps.

**KV pool is sized by `mem_fraction_static`, not `--context-length`.** Confirmed
again here: all four context values reserve the identical `#tokens: 503040`.
Lowering `max_running_requests` or `max_model_len` does not free KV.

## Test results — vs published

*(Pending Tier-1/benchmarks — this note covers deployment config only. The
753B model has not yet run the closed-ended suite; the empty-content gotcha
above governs how those must be reported once it does.)*

## Deploy checklist

1. Commit `models/glm-5.3.toml` + this note (the gateway catalog reads committed
   `models/*.toml`; an uncommitted TOML is why glm was 404 "unknown model" earlier).
2. Register the worker (`g53f-1…6` in `internal planning notes`).
3. Reboot primary gateway (`GATEWAY_HOST`, GATEWAY_IP) — held per deploy gate.