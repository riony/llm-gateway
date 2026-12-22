# GLM-5.3 at 1M context on one node — route 1: vLLM HiSparse fork + Mooncake (2026-09-14)

Can one 8×H200 node serve GLM-5.3 at 1M context and still reuse prefixes for
multi-turn agents? Earlier spikes on the vLLM HiSparse fork left a gap:
standalone HiSparse reaches 1M but reuses ~1.6% of prefixes (follow-up TTFT
~53 s); the OffloadingConnector keeps ~90% reuse but admission stalls above
~450K. Route 1 swaps in `MooncakeStoreConnector`, which the fork lists as a
validated connector. Test only; production GLM (64591, SGLang) was not touched.
Job 64666 on node20 (the first attempt, 64661, died in setup: see lessons).

## Setup

vLLM fork e8ef1e07bd (0.28.1rc1.dev455) over `vllm-v0.28.0-cu129.sif`; TP8, fp8
KV, `--max-model-len 1048576`, prefix caching, `hisparse_config.host_pool_gib 384`,
MTP 3 draft tokens, `--max-num-batched-tokens 8192 --max-num-seqs 256`, mem 0.92;
`--kv-transfer-config {"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both"}`
with `mooncake_master` and the HTTP metadata server on the node (embedded mode, tcp,
48 GB global segment, 4 GB local buffer).

Pass bar, set before the run: a 900K+ single request returns HTTP 200 **and**
follow-up TTFT is single-digit seconds at the 75K first-turn agent shape
(`spike_bench_v2`, c=12).

## Multi-turn reuse (c=12, 12 sessions × 13 turns)

First turn p50 75,414 prompt tokens; follow-ups p50 80,658 (max 84,935).

| Metric | Value |
|---|---|
| First-turn TTFT p50 / p90 | 83.5 / 127.4 s |
| **Follow-up TTFT p50 / p90** | **160.6 / 230.5 s** (n=144) |
| TPOT p50 / p90 | 171 / 267 ms (5.9 tok/s per request) |
| Prefix hit, local / Mooncake | 0.0% / 0.0% in every scheduler sample of the run (207) |
| GPU KV usage; running / waiting | 90–100%; 0–6 / 6–12 |
| Errors | 0 (all HTTP 200) |

Follow-ups are slower than first turns: nothing is reused, every turn prefills
its whole context again, and the small GPU pool makes requests queue. Mooncake
stores KV, but lookups never become hits, and the store itself was failing from
09:53 on: 1,007 `batch_put` calls lost some keys (TRANSFER_FAIL, typically 4–97 of
~2,700 per batch; 323,937 error lines), while the connector's own metrics reported
0 save errors. The 48 GB global segment was probably full. For scale, SGLang
on the production flags at c=12 runs TPOT p50 21 ms
(`2026-09-13_glm53-hicache-round2.md`, GLMHCV).

## Admission ladder (one request at a time)

| Target | Prompt tokens | Result | Wall |
|---|---|---|---|
| 400K | 400,018 | 200 | 86.8 s |
| 550K | 550,018 | 200 | 113.8 s |
| 700K | 700,018 | 200 | 150.4 s |
| 900K | 900,018 | 200 | 230.0 s |
| 1M | — | **no response**: last prefill activity 10:45:32, then the engine sat idle (0 running, 0 waiting) with the client still waiting; qdel at 10:54. Store failures had been happening all run, so they are not a clear cause | — |

Admission beats the OffloadingConnector (900K vs ~450K) but 1M did not complete,
and the reuse bar fails outright.

## Verdict

**Fails.** Why, from the fork's source: any second connector is wrapped in
`_HiSparseMultiConnector`, and host KV is imported back only for
`NixlConnector`/`NixlPullConnector` with `load_kv_async`, i.e. a prefill/decode
peer. So on one node no connector gives both 1M admission and reuse.

**Decision (owner, 2026-09-14): stop pursuing 1M on one node.** The remaining
route, NIXL prefill/decode disaggregation, needs a second node. Production stays
at 503,040 tokens on SGLang.

## Setup lessons

- `mooncake_master` links `libcuda.so.1`: run it with `apptainer exec --nv`
  (64661 died without it).
- The head does not mount `/SCRATCH_STORE`: anything to read from the head goes
  under `$HOME`.
- The metadata server's default port is 8080; the master logs a heartbeat
  every 10 s (~50 MB over 5 h).

## Artifacts (head, `~/spike-build/route1/`)

`glm_1m.pbs`, `engine_glm1m.log`, `mooncake_*.log`, `mooncake.json`,
`raw_r1m_c12.jsonl`, `ladder.json`, `r1_ladder.py`, `r1_turns.py`,
`archive/64661/` (the failed first attempt).
