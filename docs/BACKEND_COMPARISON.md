# Backend comparison (Phase 4)

Apples-to-apples evaluation of inference backends for **GLM-5.2-FP8** on
**8× H200, single node, TP=8**. Conducted 2026-06-29.

## TL;DR

SGLang v0.5.14 is the production default. It's **15× faster decode**,
**11× higher concurrent throughput**, and **3.5× lower TTFT** than vLLM
v0.23.0 on this exact model. The gap is real, reproducible, and rooted in
a specific vLLM bug — see "Why the gap" below.

## Methodology

Tool: `scripts/bench_backend.py` (head-to-head, gateway-side; both backends
register distinct served-model-names so the same gateway routes to either).

Phases per backend:
1. **Warmup** — 1 trivial request to populate JIT caches
2. **5× short prompts** (max_tokens=128) → median TTFT + median decode rate
3. **5× long prompts** (max_tokens=512) → median TTFT + median decode rate
4. **Concurrent burst** (k=4 parallel, max_tokens=512) → aggregate tok/s,
   median TTFT under contention

Per-request body:
```json
{
  "model": "<served-name>",
  "stream": true,
  "max_tokens": <N>,
  "temperature": 1.0,
  "top_p": 0.95,
  "stream_options": {"include_usage": true},
  "chat_template_kwargs": {"enable_thinking": false},
  "messages": [{"role": "user", "content": "<prompt>"}]
}
```

`enable_thinking=false` matters: with thinking on, the model spends a chunk
of its budget reasoning before emitting content. That inflates "time per
token" if you only measure wall-clock / completion_tokens. Disabling it
gives a clean decode-rate measurement on the same path the worker would
actually run.

`stream_options.include_usage=true` matters: **SGLang omits the `usage`
block from streaming responses unless this is set** (Gotcha #24). Without
it, `completion_tokens` stays 0 in every chunk and the bench reports
nonsense.

## Results

Workers booted on the same model, same FP8 weights, same hardware. Each
backend ran the full bench independently; benches were not interleaved.

| Metric | vLLM 0.23.0 (`--enforce-eager`) | SGLang 0.5.14 | SGLang advantage |
|---|---:|---:|---:|
| TTFT, single-stream, p50 | **0.39 s** | **0.11 s** | **3.5× faster** |
| TTFT, single-stream, p95 | 0.40 s | 0.21 s | 1.9× |
| Decode throughput, single-stream | **5.4 tok/s** | **80.9 tok/s** | **15.0× faster** |
| Aggregate throughput, k=4 concurrent | **22.7 tok/s** | **245.6 tok/s** | **10.8×** |
| TTFT, k=4 concurrent, p50 | 0.96 s | 0.41 s | 2.3× |

Concurrency scaling:
- vLLM: 22.7 / 5.4 ≈ 4.2× from k=1 → k=4 (essentially perfectly linear,
  because per-request decode is so slow the GPU is barely contended).
- SGLang: 245 / 81 ≈ 3.0× from k=1 → k=4 (sub-linear — at this throughput
  there IS contention on the indexer kernel and KV pages).

Sub-linear scaling on SGLang is the expected shape of a saturated GPU.
Linear scaling on vLLM is a smell — it's only "linear" because the eager
mode is leaving the GPU 90% idle on per-request decode.

## Why the gap

It's not that SGLang has better kernels — both backends have the same
underlying CUTLASS / FlashInfer paths. The difference is **whether CUDA
graphs work on `glm_moe_dsa` (FP8)**.

### vLLM 0.23.0 on GLM-5.2-FP8 has a torch.compile / CUDA-graph deadlock

Original symptom (Phase 0): CUDA graph capture hangs at 88% completion.
TP4 worker stalls; the other 7 ranks wait on a missing barrier. Worker
never finishes startup. Workaround: `--enforce-eager` (disables CUDA graphs
entirely). The worker boots, but every decode step pays full Python
dispatch cost — hence ~5 tok/s.

We retested with `--enforce-eager` REMOVED on worker 25529 (2026-06-29) to
see if it still hangs. It does, but the failure has *moved*:

```
10:48:06  Worker_TP4  ERROR  torch._inductor.graph._compile_to_module (line 2505)
10:48:26  Worker_TP0  INFO   Compiling a graph for compile range (1, 42) takes 39.65 s
10:48:28  Worker_TP0  INFO   Compiling a graph for compile range (43, 8192) takes 40.95 s
10:49:06  EngineCore  INFO   No available shared memory broadcast block found in 60 seconds.
                             This typically happens when some processes are hanging…
10:50:06  EngineCore  INFO   (same)
… repeats every 60 s for 24 minutes ...
```

Symptom is identical (one TP rank dies, the others deadlock on
`shm_broadcast`), at a different layer (`torch.compile` inductor instead of
CUDA-graph capture). Looks like a new tensor-parallel torch.compile bug
introduced after the original capture issue was partially fixed. We
qdel'd the job and left `--enforce-eager` as the workaround.

### SGLang doesn't share this bug

SGLang has its own kernel selection for `glm_moe_dsa`: indexer-topk via
sgl-kernel, flashmla_sparse for prefill, fa3 for decode. Its CUDA graph
capture path doesn't go through vLLM's broken torch.compile flow, and on
the test the graphs capture cleanly. Result: real decode performance, ~80
tok/s.

## What this means

The 15× number is a **vLLM-bug tax**, not a fundamental SGLang advantage.
If vLLM 0.24+ ships a fix for the `glm_moe_dsa` torch.compile / graph
deadlock, both backends would likely show similar numbers (the kernels are
the same).

But that fix isn't in v0.23.0, and we're not going to ship a hobbled
backend to users. SGLang is the production default until vLLM fixes this.

## Other backends evaluated (skipped)

### llama.cpp

Verdict: **wrong tool for the hardware**.

- zai-org does **not** publish a GGUF release. Only community GGUFs exist
  (`unsloth/GLM-5.2-GGUF` is the most reputable: UD-Q4_K_M 466 GB,
  UD-Q5_K_M 561 GB, Q8_0 801 GB, BF16 1.51 TB).
- llama.cpp **does not implement tensor parallel for `glm_moe_dsa`**.
  Multi-GPU only works via layer-split (`-ts`). On 8× H200, you'd burn
  7 GPUs idling.
- Community benchmark on H200 with Q2_K_XL: ~8.7 tok/s. Order of magnitude
  slower than vLLM-eager, two orders slower than SGLang.

Use case it would fit: single-GPU dev box, or a CPU-RAM-rich host where
"correctness" trumps throughput. Not this cluster.

### TensorRT-LLM v1.3.0rc19

Verdict: **defer until v1.3 GA + GLM-5.2 lands in the supported-models matrix**.

- v1.3.0rc19 (2026-06-23) still RC. Changelog mentions "Update K2.5 and
  GLM-5 into CI perf test" but the supported-models matrix lists
  `GlmMoeDsaForCausalLM` mapped only to GLM-5.0/5.1.
- Active blockers: open PRs #15574 / #15513 for DSA cross-layer indexer
  top-k sharing (explicitly targeting GLM-5.2). Bug #15610 reports
  illegal-address warp errors on GLM-5.2-NVFP4 prefill (B200).
- Engine builds take **multi-hour** on H200, plus ~750 GB of intermediate
  disk. Each rebuild = an evening lost.
- We'd be the production guinea pig for an RC release of a complex compiled
  engine. Bad trade for 3-5 users.

Container path (when ready): `nvcr.io/nvidia/tensorrt-llm/release:1.3.0`.
trtllm-serve speaks OpenAI compat natively — no Triton needed. Re-evaluate
when v1.3 GA ships.

## Reproducing

```bash
# 1. Build the SGLang SIF (one-time, ~7 min, ~11 GB)
ssh CLUSTER_USER@HEAD_NODE_IP 'bash <gateway-checkout>/containers/build_sglang_sif.sh home'

# 2. Boot both workers in parallel (each ~3-10 min cold start)
ssh CLUSTER_USER@HEAD_NODE_IP \
  'bash <gateway-checkout>/scripts/worker_submit.sh <gateway-checkout>/models/glm-5.2.toml'
ssh CLUSTER_USER@HEAD_NODE_IP \
  'bash <gateway-checkout>/scripts/worker_submit.sh <gateway-checkout>/models/glm-5.2-vllm.toml'

# 3. Wait for both to report state=ready in /v1/workers

# 4. Run the bench against each
export LLM_GATEWAY_TOKEN=lgw_…
python3 <gateway-checkout>/scripts/bench_backend.py \
  --base-url https://<gateway-host>:8443 \
  --model glm-5.2 \
  --concurrent-k 4 \
  --out /tmp/bench-sglang.json

python3 <gateway-checkout>/scripts/bench_backend.py \
  --base-url https://<gateway-host>:8443 \
  --model glm-5.2-vllm \
  --concurrent-k 4 \
  --out /tmp/bench-vllm.json
```

Each backend bench costs ~1 worker-hour of H200 time (boot + benchmark +
idle teardown). Budget 2 hours total + cluster queue wait.

## Operational note

The vLLM TOML (`models/glm-5.2-vllm.toml`) is retained specifically for
this kind of regression testing. When vLLM ships a fix, swap which TOML
holds `name="glm-5.2"` and re-bench. The "backend swap = one TOML edit"
claim from the project charter holds — we've now done it twice (Phase 4
to make SGLang default, and would again on vLLM-recovery).

## Late update — FP8 KV cache on Hopper (2026-06-29 evening)

The Phase-4 numbers above were taken at `kv_cache_dtype=bf16` (auto). On a
hunch the cookbook was stale, we set `kv_cache_dtype=fp8_e4m3` on the SGLang
worker. **It works on Hopper in SGLang v0.5.14** despite the docs claiming
otherwise — SGLang auto-routes the DSA path to a new `flashmla_kv` kernel
for both prefill and decode (replacing the prior `flashmla_sparse`+`fa3`
combo).

Result: per-token KV slot is roughly halved → `max_total_num_tokens`
went from 169K (bf16 @ 0.85) → 540,864 (fp8_e4m3 @ 0.85) → **3.2× more
slots in the same HBM budget**. Production `max_model_len` is now 524,288
(512K). Decode rate is within 6% of the bf16 baseline; TTFT is actually
30% better thanks to the fused kernel.

The vLLM-vs-SGLang gap reported above (×15 on decode) is therefore an
**underestimate of the current production gap**: SGLang on FP8 KV vs vLLM
on enforce-eager bf16 is closer to ×14 decode + 4-8× context. vLLM has
no equivalent of the FP8 KV / flashmla_kv path for `glm_moe_dsa` as of
v0.23.0.

See [GOTCHAS.md](GOTCHAS.md) #32 for the full story. Production config
in `models/glm-5.2.toml`.
