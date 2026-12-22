# DeepSeek V4.1 Flash — D3 control arm and DSpark gate (2026-09-13)

Does DSpark speculative decoding pay at production shape, which block size and
memory fraction, and is the candidate safe to serve? Test only; production medium
(64153, no speculation) was not changed. All runs: `sglang-dev-dsv41.sif`, TP4 +
EP4, `dsv4` attention, `flashinfer_mxfp4` MoE, 512K context, chunk 4096,
`--swa-full-tokens-ratio 0.1`, engram host table on, verify mode `static`. Engines
launched standalone on 127.0.0.1 (never `worker.pbs`, which registers under the
production served name); one flash test job at a time.

## D3 — control arm at production shape (job 64157, node20)

Shared 245,530-token prefix (tokenizer-calibrated; production prompts are ~244K
with ~99% prefix-cache hits), unique short tail per request, 600-token completions,
temperature 0, streamed. 16 samples per level (32 at c=8), same prompts in every arm.
Prefix-cache hit 99.9% everywhere.

| Arm | Mem | KV pool | decode tok/s per request, c=1 / 2 / 4 / 8 | Aggregate c=8 | TTFT p50 c=1 / c=8 | Accept p50 |
|---|---|---|---|---|---|---|
| no-spec (production) | 0.78 | 9,407,488 | 97.5 / **44.6** / 43.9 / 35.8 | 231 | 0.83 / 3.61 s | — |
| DSpark b4 | 0.75 | 7,543,040 | 136.6 / 112.5 / 88.4 / 57.7 | **332** | 0.87 / 3.62 s | 3.5–3.7 |
| DSpark b6 | 0.75 | 7,543,040 | 142.3 / 112.1 / 84.3 / 53.7 | 308 | 0.87 / 3.64 s | 4.1–4.3 |
| DSpark b4 | 0.78 | 8,636,416 | 136.6 / 111.3 / 82.9 / 55.5 | 320 | 0.84 / 3.56 s | 3.5 |

- DSpark leaves TTFT unchanged and raises decode 40% (c=1) to 150% (c=2).
- b4 beats b6 at c≥4; b6 is ~4% ahead only at c=1.
- b4 at 0.78 boots and matches b4 at 0.75 within 1–4% with a 14.5% larger pool,
  so the production fraction can stay when DSpark is added.

**The c=2 cliff is in production, not in DSpark.** With no speculation, two
concurrent requests each drop from 97 to 45 tok/s and the aggregate (81.6) is
below one request's (85.6). The engine log rules out a missing CUDA graph: bs=2 is
in the captured list and the batch-of-2 decode lines read `cuda graph: True` at
19–49 tok/s, against 66–68 for one request and 176 for four. The slowdown is tied
to steps of exactly two decode tokens; the kernel responsible is not identified.
**Update 2026-09-14 (job 64566):** removing bs=2 from the captured decode graphs changes
nothing (c=2 47.0 vs 46.1 tok/s per request); step time is ~11 ms at bs=1 and ~23.5 /
~26 ms at bs=2 / bs=4. The special case is the fast bs=1 step, not a slow bs=2 graph —
possibly expected MoE small-batch behaviour.
DSpark verify steps carry ~10 tokens at c=2 and do not show it. (The earlier
attribution of the cliff to block-4 speculation was measured under `static`
before any control arm existed.)

## Quality and integrity gate (job 64187, node04)

Candidate = the exact flag-set to deploy: the live 64153 launch plus
`--speculative-algorithm DSPARK --speculative-dspark-block-size 4
--cuda-graph-max-bs-decode 64`. A diff of `server_args` against 64153 shows only
those keys (and the derived CUDA-graph config) differ, across 495 keys.

| Check | Candidate | no-spec control |
|---|---|---|
| draft loaded (`get_server_info`) | DSPARK, 5 draft tokens | — |
| 10-task battery | 10/10 | 10/10 |
| numbered list N=256 and N=2048, 3 repeats each | clean | clean |
| numbered list N=2048 at c=8 (8 × 3 repeats) | 24/24 clean | not needed |
| multi-turn tool call (prior tool_calls in history) | 4/4 flat | 4/4 flat |

Block 4 means 5 draft tokens, inside the envelope of the DSV4 KV-corruption bug
(#32038, draft tokens > 4), hence the long-output probe. **But the numbered list
barely exercises the verify rollback where that bug lives:** accept p50 was 5.00
of 5 during those runs, with partial accepts in only 0–6% of decode log lines. A
clean result there is weak evidence.

## Rollback-stress gate (jobs 64209, 64214, node04)

The model reverses a list of random 5-digit numbers (temperature 0). Random digits
defeat the draft — partial accepts in every decode log line, accept p50 3.8–4.6 —
and every position is checkable.

- **v1 (64209) was misleading.** It scored by position (one skipped number marks
  every later line wrong) and capped output at `N*8+2000` tokens; reasoning runs to
  ~20K tokens, so outputs in both arms were cut off, some before any answer. It
  showed the candidate far worse (0/8 exact at c=8 vs 5/8). Kept for the record.
- **v2 (64214)** saves the text, scores by alignment and gives a `N*10+30000` budget.
  All 48 requests finished with `stop`.

| Arm | N=400 c=1 | N=400 c=8 | N=1500 c=8 | Total exact | Omitted | Extra | Substituted / garbled |
|---|---|---|---|---|---|---|---|
| DSpark candidate | 7/8 | 5/8 | 5/8 | 17/24 | 10 | 0 | 0 |
| no-spec control | 8/8 | 5/8 | 3/8 | 16/24 | 10 | 1 | 0 |

Every error in both arms is a single omitted (or once, repeated) number, never a
wrong or garbled one and never a loop. The model writes the reversed list in its
reasoning and copies it out; the failing cases already have the gap in the
reasoning, and lists 104 and 107 fail in both arms at the same positions (132 and
338). **DSpark adds no errors.**

## Block 3 — outside the #32038 envelope (job 64257, node04)

Block N runs N+1 draft tokens (server_info: block 3 → 4, block 4 → 5), so block 3
sits outside the bug envelope (draft tokens > 4). The checkpoint is trained with
`text_config.dspark_block_size = 5`; the server accepts any block > 0 and sets
draft tokens = block + 1 (`speculative_hook.py`, `deepseek_v4_backend.py`), so
blocks 3 and 4 both run a shortened draft. Block 3 and a paired block-4 control
ran on the same node the same afternoon, mem 0.78 (pool 8,636,416 tokens both):

| c | b3 decode p50 | b4 decode p50 | b3 aggregate | b4 aggregate | TTFT p50 b3 / b4 | accept p50 b3 / b4 |
|---|---|---|---|---|---|---|
| 1 | 119.6 | 131.0 | 108.5 | 119.3 | 0.65 / 0.62 s | 3.15 / 3.48 |
| 2 | 108.5 | 109.2 | 176.0 | 183.2 | 1.08 / 1.05 s | 3.12 / 3.48 |
| 4 | 84.8 | 94.0 | 256.9 | 273.3 | 1.84 / 1.79 s | 3.12 / 3.70 |
| 8 | 67.3 | 65.5 | 355.1 | 355.6 | 3.58 / 3.55 s | 3.22 / 3.60 |

Block 3 trails block 4 by 0–10% (about 5% on average) and still decodes 23% (c=1)
to 143% (c=2) faster than no-spec. Its gate matches block 4: battery 10/10,
numbered list N=2048 clean at c=1 and c=8 (24/24), tool calls 4/4, reverse-copy
7/8 (N=400) and 4/8 (N=1500) exact with omissions only (1 and 5 missing, 1 extra,
0 substituted). **Block 3 is the deploy choice**: it removes the only live
correctness risk for about 5% of speed.

## Production settings — canary vs no-spec, paired (2026-09-13 17:23–17:50)

Canary 64281 (block 3) went live at 15:55 as a second replica beside 64153;
medium then had no user traffic, so both workers were driven with identical
synthetic agent sessions straight from the head (`logs/pbs/dsv41-canary-synth-2026-09-13/`):
multi-turn coding-agent sessions over the gateway's own source (~60K-token
context, explain → pytest test → run_shell tool call + canned result → follow-up
→ refactor), `reasoning_effort: max` (what the gateway injects), server-default
sampling, `max_tokens` 32768. 35 requests per worker, 0 errors, every tool call
flat, every finish `stop` or `tool_calls`.

| Sessions | Canary decode p50 / p10 | No-spec decode p50 / p10 | TTFT p50 canary / no-spec | Canary accept p50 (p10–p90) |
|---|---|---|---|---|
| 1 | 116.2 / 104.0 | 97.1 / 93.9 | 0.65 / 0.60 s | 2.92 (2.50–3.60) |
| 2 | 115.0 / 87.6 | 55.5 / 44.5 | 0.79 / 0.68 s | 2.85 (2.51–3.42) |
| 4 | 80.4 / 61.3 | 43.0 / 38.2 | 0.79 / 0.65 s | 2.90 (2.61–3.36) |

At `reasoning_effort: max` block 3 accepts 2.89 tokens per step (844 engine-log
lines, cron probe windows excluded), about 10% below the 3.12–3.22 of the test
shape, and still decodes 20% (c=1) to 107% (c=2) faster than no-spec. The c=2
cliff reproduces in no-spec at production settings (97 → 56 tok/s). TTFT is
0.05–0.14 s higher on the canary. Output lengths differ between the arms because
sampling is not greedy, so end-to-end latency is not compared.

## What a production change would involve

The backend has no speculative-decoding keys, so the change is one line in
`models/deepseek-v4.1-flash.toml`: append `--speculative-algorithm DSPARK
--speculative-dspark-block-size 3 --cuda-graph-max-bs-decode 64` to `custom_args`,
everything else unchanged (mem 0.78, 512K). Rollout is a canary first: a
second replica submitted with the gateway's own `worker_submit.sh` flags from a
head-only TOML under `staging/canary/`, guarded by `scripts/ops/llmgw-canary-watch`
(two consecutive garbled probes → qdel the canary); promotion = commit the TOML,
tag, retire the no-spec worker. No `--speculative-dspark-align-verify-tokens-to-graph-tier`: it
is inert under `static`, and `SGLANG_RAGGED_VERIFY_MODE=compact` (which activates
it) crashes in the engram forward with engram-host on (job 64040). Then commit →
tag (head sync) → swap the worker per `docs/runbooks/model-swap.md`.

## Caveats

- D3 ran on node20 next to the live medium worker (shared CPU and memory bandwidth);
  the gates ran alone on node04.
- Prompts are synthetic (a code-and-log prefix, reverse-copy lists) and the
  requests used `reasoning_effort: low`; the gateway injects `max` in production,
  so production accept length may differ.
- Engines hit a bus error at teardown in two jobs, always after measurement; no
  core files were written.

## Artifacts (head, `<gateway-checkout>/logs/pbs/`)

- `dsv41-d3-2026-09-13/`: `d3.pbs`, `d3_harness.py`, `DSV41D3.o64157`,
  `d3_<arm>.json`, `engine_<arm>.log`.
- `dsv41-qg-2026-09-13/`: `qg.pbs`, `toolcall_probe.py`, `DSV41QG.o64187`,
  `qg_*`, `server_args_*`, `rb.pbs` + `rcopy_probe.py` (v1, 64209),
  `rb2.pbs` + `rcopy_probe2.py` (v2, 64214), `rb*_*.json`, `rb*_engine_*.log`.
- `dsv41-cells-archive/`: copies of the earlier `/tmp/dsv41*.pbs` cell scripts.
