# GLM-5.3 HiCache round 2 — write policy under concurrency (2026-09-13)

Track A round 2: why `write_through_selective` collapses at high concurrency,
whether `write_back` keeps its pool at mem 0.90, and whether DSpark/EAGLE accept
length holds under sustained high utilisation. Test only; production GLM-5.3
(62794, v0.5.15, no HiCache) was not touched.

## Setup

- Job **64148** (`GLMR2`), COMPUTE_NODE_g05, 8×H200, one test job with the arms run
  serially (owner rule: at most one live and one test job per model).
- SGLang **v0.5.18** (`sglang_v0518.sif`). Recipe = round-1/hc2 cell F: TP8,
  ctx 503040, fp8_e4m3 KV, chunk 8192, EAGLE 5-1-6, max-running 40, page 64,
  `--enable-hierarchical-cache --hicache-ratio 2 --hicache-io-backend kernel`.
- Load: `spike_bench_v2.py` exact-token agentic sessions (74,160-token first
  turn, 753-token follow-ups, 220-token outputs, 13 turns); `hicache_ab.py`
  forced-eviction probe (~92K-token prefix); `hc_load.py` for the sustained arm.
- Bars: token-weighted combined L1+L2 hit rate and cold-prefill share per leg
  (`r_hitrate.py`), not device-pool parity.

| Arm | Policy | Mem fraction | KV pool (tokens) | Engine life |
|---|---|---|---|---|
| 1 `wts` | write_through_selective | 0.90 (first rung) | 581,888 | 11:10–11:52, no crash |
| 2 `wb` | write_back | 0.90 (first rung) | 581,888 | 11:57–14:12, no crash |
| 3 `acc` | on the `wb` engine | — | — | 120 min sustained c20 |

## Results per concurrency leg

| Leg | Policy | Combined hit | Cold share | TTFT p50 / p90 | TPOT p50 / p90 |
|---|---|---|---|---|---|
| c12 | wts | 0.909 | 0.091 | 3.8 / 20.2 s | 19.9 / 30.8 ms |
| c14 | wts | 0.982 | 0.018 | 5.0 / 5.9 s | 20.7 / 27.3 ms |
| c16 | wts | **0.841** | 0.159 | 20.5 / 33.0 s | 38.7 / 108 ms |
| c20 | wts | **0.347** | **0.653** | 96.7 / 121.9 s | 148 / 265 ms |
| c12 | wb | 0.910 | 0.090 | 4.5 / 17.6 s | 22.9 / 38.6 ms |
| c16 | wb | 0.979 | 0.021 | 7.4 / 8.6 s | 23.8 / 34.7 ms |
| c20 | wb | 0.938 | 0.062 | 13.2 / 32.4 s | 24.5 / 64.4 ms |

Reference, round-1 no-HiCache control (driver 63693): c12 TTFT 52.6 s /
TPOT 234 ms; c20 TTFT 122.9 s / TPOT 236 ms.

Forced-eviction probe (turn-2 TTFT after eviction vs cold turn 1):
wts 743 ms vs 11,457 ms (6.5%); wb 848 ms vs 11,410 ms (7.4%).

## The write_through_selective cliff — which counter moves

Counter rates from full `/metrics` dumps at each leg edge (tp_rank 0):

| wts leg | load-back tok/s | load-back ops/s | s per load-back | s per eviction | backup tok/s | host-hit tok/s |
|---|---|---|---|---|---|---|
| c12 | 460K | 5.2 | 0.42 | 0.119 | 42.6K | 57.1K |
| c14 | 859K | 9.8 | 0.42 | 0.054 | 13.1K | 106.8K |
| c16 | 274K | 3.2 | 0.47 | 0.146 | 55.1K | 27.8K |
| c20 | 38K | 0.66 | 0.41 | 0.223 | 69.9K | 2.5K |

The host pool is full (~1.16M tokens) in every leg of both arms, so pool
overflow does not separate them. From c14 to c20, load-backs become 15× rarer
while each one takes as long as before (~0.42 s), each eviction takes 4× longer,
and backups keep flowing at a rising rate. Bandwidth saturation would slow every
operation; here operations stop being issued. That is the signature of locked or
ineligible radix nodes, which fits write-through locking nodes pending write-ack.
`write_back` keeps load-backs at 427K–696K tok/s with flat per-op durations
(eviction 0.16–0.18 s, backup 8–9 ms).

Not established: v0.5.18 exposes no write-queue depth (no series matched
`write` or `pending`), so the lock hypothesis rests on the op-rate pattern, not a
direct queue reading.

## Sustained load (arm 3, write_back engine)

- 12:11:30–14:11:33, c20, 4,398 requests, **0 errors**, 350.5M prompt / 879K
  completion tokens; running requests p50 7 (admission bounded by the KV pool).
- EAGLE accept length p50 by quarter: 3.28, 3.27, 3.28, 3.29 (engine log);
  sampler 3.305 in the first 30 min vs 3.285 in the last 30 min (99.4%).
  Bar "hour-2 ≥ 85% of hour-0": **pass**. No accept-length decay under sustained
  same-shape load.
- Combined hit over the 120 min: 0.888 (quarters 0.880 / 0.891 / 0.890 / 0.889),
  lower than the c20 bench leg because `hc_load` loops sessions with no think time.

## Bars

| Bar | wts | wb |
|---|---|---|
| Evicted-prefix turn-2 TTFT ≤ 25% of cold | pass (6.5%) | pass (7.4%) |
| Agentic TPOT within +15% of no-HiCache | pass (every leg below the 234 ms control) | pass |
| Accept length hour 2 ≥ 85% of hour 0 | — | pass (~100%) |
| Zero engine crashes over ≥ 4 h | 42 min, none | 2 h 14 min in round 2; **4.4 h, none** in job 64262 |
| Combined hit / cold share per leg | falls to 0.841 at c16, 0.347 at c20 | ≥ 0.910 at every leg |

Numeric hit and cold-share thresholds were not fixed before measuring; they are
the owner's to set.

## Caveats

- Round-1 write_back booted at 0.87 and reached 83 s TTFT at c20; round 2 at 0.90
  reached 13 s. The bigger pool may be the reason, but the two were not isolated.
- The sampler's `sglang:cache_hit_rate` gauge read ~0 during the sustained arm;
  use the log-derived combined hit, not that gauge.

## Does production evict? (62794 log + ledger, 2026-09-11 16:00 → 09-13 15:00)

Same log-derived metric as the bars (`#new-token` / `#cached-token` per TP0
prefill batch). Over 47 h the production worker's combined hit is **0.670**.
13 of 95 half-hours ran at ≥ 90% KV-pool usage, and they hold **52.5% of all
cold prefill**. Three episodes, all real multi-user traffic per the usage ledger:

| Episode (SGT) | Pool / queue | Combined hit | Users (requests) |
|---|---|---|---|
| 09-11 21:00–22:30 | 0.90–0.93, queue ≤ 26 | 0.00–0.04 | 5 users, 64 requests |
| 09-12 00:30–02:00 | 0.98–1.00, 9 running, queue 20–25 | 0.00–0.46 | 2 users, 124 requests |
| 09-12 20:00–22:30 | 0.99, ≤ 9 running | 0.04–0.81 | 6 users, 995 requests |

Outside the episodes the worker runs at median 1 request with 0.98–0.999 hit, so
HiCache pays only during these bursts — but they carry half of all cold prefill.
(The ledger's `cached_tokens` is 0 for every GLM row: the worker does not report
cache hits.)

## Endurance — write_back ≥ 4 h (job 64262, g05)

Same round-2 write_back engine (v0.5.18, mem 0.90 first rung, pool 581,888),
bench legs at the start, 240 min sustained c20, the same legs again at the end.

- Engine up **4.4 h under load** (15:14–19:38), no errors: the ≥ 4 h crash bar
  round 2 missed is met.
- Sustained 240 min: 8,773 requests, **0 errors**, 699M prompt / 1.75M completion
  tokens. Accept length p50 by quarter 3.26 / 3.28 / 3.26 / 3.27 (flat); combined
  hit by quarter 0.882 / 0.885 / 0.888 / 0.894 (0.887 overall).

| Leg | Combined hit start / end | TTFT p50 start / end | TPOT p50 start / end |
|---|---|---|---|
| c12 | 0.918 / 0.918 | 3.9 / 4.7 s | 20.0 / 23.8 ms |
| c16 | 0.980 / 0.979 | 7.4 / 7.7 s | 22.7 / 23.9 ms |
| c20 | 0.923 / 0.949 | 12.6 / 12.3 s | 25.3 / 25.5 ms |

No drift at c16/c20; c12 ended 19% slower on TPOT, but the end value matches
round 2's 22.9 ms, so the start reads low rather than the end degraded.

## Container upgrade alone — v0.5.15 vs v0.5.18, production flags (job 64500, g05)

First step of the split rollout: both containers booted serially in one test job
with production 62794's exact flags and **no HiCache** (TP8, 503040 context, fp8 KV,
mem 0.90, chunk 8192, EAGLE 5-1-6, max-running 40, page 64). Replication check: the
v0.5.15 arm's `server_args` match 62794 on all 422 keys.

| | v0.5.15 (production) | v0.5.18 |
|---|---|---|
| KV pool at mem 0.90 | 635,776 | 661,888 (+4.1%) |
| Battery / integrity N=256 & N=2048 c=1 / N=2048 c=8 / tool calls | 10/10 · 3/3 · 3/3 · 24/24 · 4/4 | 10/10 · 3/3 · 3/3 · 24/24 · 4/4 |
| Reverse-copy N=400 c=8 (exact / aligned) | 3/8 · 3190/3200 | 4/8 · 3194/3200 |
| Bench c4: TTFT p50 / p90, TPOT p50 | 0.40 / 0.61 s, 9.9 ms | 0.31 / 0.44 s, 7.3 ms |
| Bench c8: TTFT p50 / p90, TPOT p50 / p90 | 0.64 / 8.1 s, 17.5 / 123 ms | 0.33 / 2.2 s, 12.2 / 40 ms |
| Bench c8 wall time | 154.5 s | 77.8 s |
| EAGLE accept p50 (p10) | 5.97 (3.54) | 5.97 (3.75) |

v0.5.18 is equal on every quality check and faster on every latency figure. Of the
61 `server_args` keys that differ, 60 are options added or renamed in v0.5.18 at
their defaults; the one existing key whose value changed is `cuda_graph_config`:
**prefill CUDA graphs go from `disabled` to `breakable`** (decode, verify and draft
graphs are captured at the same batch sizes). That, the 4% larger pool (fewer
evictions at c8), or both may explain the latency gain; not isolated. The bench
prompts are filler text (accept ≈ 6 of 6), so absolute decode speeds are higher
than on real traffic; the comparison between containers is what counts.

## Production canary on v0.5.18 — rolled back by its guard (2026-09-13 23:20 → 09-14 00:00)

Canary job 64537 (v0.5.18, production flags, pbs.mem 2000gb) ran beside 62794 from
23:20 and took most GLM traffic (ties go to the newest worker): 250 requests from
2 users, 0 errors, per-request decode 176 vs 143 tok/s, accept 3.08 vs 3.20. The
cron guard (`scripts/ops/llmgw-canary-watch`, probe every 10 min) scored 3 of 4
runs garbled on the reverse-copy check — one line mixing digits and text, no
wrong digits — and qdel'd the canary at 00:00:13 after the second consecutive
hit. All GLM aliases fell back to 62794 without a crash-reboot.

Diagnosis job GLMRCD (64562): the probe's exact prompt (reverse 120 numbers,
temperature 0, `reasoning_effort: low`) 20 times on each container, answers kept.

| Container | Runs with digit+text lines | What the lines are |
|---|---|---|
| v0.5.15 | 0 / 20 | — (19 of 20 answers drop the same two numbers: a model omission) |
| v0.5.18 | **5 / 20** | the whole thinking block inside `content`: a draft of the list, checking prose ("Looks good. Need final only."), a literal `</think>`, then the answer |

**v0.5.18 sometimes fails to split GLM's reasoning from its answer**, so clients
would receive the model's thinking and a raw `</think>` token in the message
text. The two containers ship different `parser/reasoning_parser.py` files
(md5 dccfb6bd… vs f5c28572…). The guard caught a real regression; the GLM
container upgrade is on hold until the cause is understood.

Leak rate by `reasoning_effort` on v0.5.18 (GLMLEAK 64568, 12 runs each, same prompt):

| Effort | Leaks |
|---|---|
| max (the gateway's GLM default, `reasoning_effort_default = "max"`) | 0 / 12 |
| unset (template default) | 0 / 12 |
| low (what the canary probe sends) | 3 / 12 |

The parser is not the cause: `force_reasoning` is decided identically in both
containers and `Glm45Detector` only gained a `force_nonempty_content` option. In
every leaking run the reasoning block is ordinary (~3,000–3,300 characters) and
`content` holds one `</think>`: the model closed its thinking early, kept going,
and closed it again, and the parser split at the first tag. Default-effort
traffic would not leak; clients that ask for `low` would, about a quarter of the
time.

Root-cause work (2026-09-14, all on v0.5.18 unless noted):

| Suspect | Test | Result |
|---|---|---|
| reasoning parser | diff of `Glm45Detector` and the base detector, `force_reasoning` sites | same logic both versions; ruled out |
| special-token stripping | `_patch_reasoning_skip_special_tokens` | GLM not in its list; unchanged; ruled out |
| end-of-turn stop | GLMSTOP 64575: 20 runs as-is vs 20 with `<|user|>`/`<|endoftext|>`/`<|observation|>` as `stop_token_ids` | every run stops on `<|user|>` (154827); 7/20 vs 5/20 leaks; ruled out |
| prompt rendering | new v0.5.18 low-effort toggle (`effort_kwarg`) | set only for Nemotron-3-Super templates (`low_effort`); GLM-5.3's template has none; its "supports only 'low'" warning never appears; ruled out |
| speculative decoding | GLMISO 64572, EAGLE off | 11/20 leaks; not the cause |
| prefill CUDA graphs (v0.5.18 default `breakable`, v0.5.15 `disabled`) | GLMISO 64572, `--disable-prefill-cuda-graph` | 0/20 leaks, and low-effort reasoning back to v0.5.15's brief form in 19/20 runs |

The leaking answers are `reasoning</think>answer</think>answer<|user|>`: the model
itself writes a second `</think>` and repeats itself. It happens only in long
low-effort reasoning; v0.5.15 at low effort reasons briefly (~2 s per request)
and never gets there. Both containers render the same prompt
(`<|system|>Reasoning Effort: Low … <|assistant|><think>`), so the difference is
numerical, and the prefill-graph change is the one variable that moves it.
Confirmation run with `--disable-prefill-cuda-graph` (leak rate by effort, gate,
reverse-copy, bench): GLMFIX 64584.

**GLMFIX (64584), v0.5.18 + `--disable-prefill-cuda-graph`:** 0/56 leaks on the
N=120 prompt (max, low, unset × 12, plus 20 low); low effort reasons briefly again
(22 chars); gate clean (battery 10/10, integrity c=1 and c=8, tool calls 4/4);
bench c4 TTFT p50 0.44 s / TPOT p50 9.1 ms, c8 TTFT p50 0.47 s / p90 0.68 s,
TPOT p50 15.7 ms, wall 77.2 s (v0.5.15 154.5 s; v0.5.18 default 77.8 s).

**The leak is GLM's own and exists in production.** On the long N=400 prompt, the
answer can come back as `…69807</think>95649…`: the whole list, a second
`</think>`, the list again. GLMLONG (64587), 24 seeds at low + 8 at max, c=8,
full content checked:

| N=400 reverse-copy | low | max |
|---|---|---|
| v0.5.15 (production) | **5 / 24** | 0 / 8 |
| v0.5.18 + `--disable-prefill-cuda-graph` | **3 / 24** | 0 / 8 |

Production v0.5.15 already leaks on about 1 in 5 long low-effort requests; the
candidate is no worse (and is clean on short prompts, where default v0.5.18 was
not). Default-effort (max) traffic did not leak in any arm. Canary v2 = v0.5.18 +
`--disable-prefill-cuda-graph`, from `staging/canary/glm-5.3.toml`, submitted
2026-09-14 ~02:12. A gateway-side guard that strips a stray `</think>` and the
repeated segment would help any container; owner decision.

**Promoted 2026-09-14.** Canary v2 (64591) served 233 requests from 2 users in its
first hour with 0 errors and 6/6 clean guard probes (v1 had 3/4 garbled);
latency p50 1.80 s. Released as **v0.3.35** (`models/glm-5.3.toml`: container
sglang_v0518.sif, `--disable-prefill-cuda-graph`; parsed keys identical to the
canary TOML), deployed 03:20:33; 62794 (v0.5.15) retired 03:20:58. 64591 is the
only GLM worker; the GATEWAY_HOST cron guard on it stays for 24 h as monitoring.
Next on this track: write_back HiCache as a separate change on top of v0.5.18.

## write_back on the production flag set (GLMHCV 64613, 2026-09-14)

v0.3.35's GLM flags (v0.5.18, `--disable-prefill-cuda-graph`) + `--enable-hierarchical-cache
--hicache-ratio 2 --hicache-write-policy write_back --hicache-io-backend kernel`, mem 0.90.

- Gate: battery 10/10, integrity N=256/2048 c=1 3/3 and N=2048 c=8 24/24, tool calls 4/4.
- Leaks: 0/36 (max, low, unset × 12); low-effort reasoning brief (22 chars).
- 60 min sustained c20: 2,079 requests, 0 errors, engine alive; combined hit by
  quarter 0.872 / 0.883 / 0.878 / 0.877, accept 3.25 / 3.19 / 3.27 / 3.30 (no drift).

| Leg | Combined hit | TTFT p50 / p90 | TPOT p50 / p90 | Load-backs tok/s (ops/s) | s per eviction |
|---|---|---|---|---|---|
| c12 | 0.917 | 3.9 / 12.8 s | 21.0 / 31.3 ms | — | — |
| c16 | 0.979 | 7.8 / 9.0 s | 23.9 / 32.2 ms | 675K (7.8) | 0.141 |
| c20 | 0.923 | 16.3 / 36.4 s | 27.9 / 64.7 ms | 437K (5.2) | 0.165 |
| c20 after 60 min | **0.862** | 16.1 / 43.6 s | 27.4 / **104 ms** | 304K (3.6) | 0.191 |

Held, not canaried: the c20 leg after sustained load lost hit rate, with load-backs
issued less often at unchanged per-op time and evictions ~35% slower — a faint form
of the write_through locking signature. Round 2/3 on default v0.5.18 showed neither
(c20 eviction 0.160–0.162 s/op; c20 after 4 h 0.949). One leg is not a trend:
GLMHCV2 measures the c20 leg at 0 / 60 / 120 min of sustained load. A canary would
also need an evening burst to show the eviction benefit at all.

**GLMHCV2 (64619): no drift.** Same flag set, the c20 leg at 0, 60 and 120 min of
sustained c20 (4,193 sustained requests, 0 errors, engine up 2.4 h):

| c20 leg | Combined hit | TTFT p50 / p90 | TPOT p50 / p90 |
|---|---|---|---|
| 0 min | 0.874 | 14.1 / 41.8 s | 27.2 / 93.7 ms |
| 60 min | 0.862 | 15.4 / 40.8 s | 26.4 / 110.2 ms |
| 120 min | 0.876 | 15.6 / 40.9 s | 26.7 / 94.7 ms |

The GLMHCV drop (0.923 → 0.862) was run-to-run variation. On the production flag
set write_back holds ~0.87 combined hit at c20 — below the 0.92–0.95 of default
v0.5.18 (prefill CUDA graphs off costs some prefill speed under c20 queueing), far
above no HiCache (v0.5.15 at c12: TTFT 52.6 s, TPOT 234 ms). Recommendation: canary
during an evening peak, the only time the eviction benefit is visible; canary v3 TOML
staged at `staging/canary/glm-5.3.toml` on the head (not submitted).

**Residual leak in production, and a guard lesson (2026-09-14 07:30).** The cron
guard on 64591 — now the only GLM worker — scored its 28th probe garbled: the
known double-`</think>` leak (`64485</think>71077`) on the short low-effort
prompt. So `--disable-prefill-cuda-graph` cuts the short-prompt rate (0/56 on an
isolated engine) but live concurrent traffic still shows it (~1 in 28 probes). It
is GLM's own behaviour, also present on v0.5.15, not a new regression. The real
risk was the guard: left armed after promotion it would have qdel'd the sole GLM
worker on one more hit. Both production guards were switched to `--dry-run` at
07:36, and `llmgw-canary-watch` now refuses to qdel when no other ready worker
serves the same model. Production runs v0.5.18 with
`--disable-prefill-cuda-graph` since v0.3.35 (64591); v0.3.34 aligned `pbs.mem` with
production (2000gb).

**No gateway-side `</think>` rewrite (owner decision 2026-09-14).** A guard would be a
GLM-specific stream rewriter that cannot tell a leaked `</think>` from a real one in the
answer (code, prompt discussions), for a slip that only happens when a client explicitly
asks for low effort: the gateway injects `max` otherwise (`reasoning_effort_default`).
Known issue; revisit only if a client reports it. A generic fallback, if ever needed,
would be a per-model effort floor beside `reasoning_effort_default`, not a rewriter.

## Production canary v3 (write_back) → promoted 2026-09-15 (v0.3.38)

Canary 64723: production flags plus `--enable-hierarchical-cache --hicache-ratio 2
--hicache-write-policy write_back --hicache-io-backend kernel`.
- Submitted 2026-09-14 10:56 from `staging/canary/hicache-wb/glm-5.3.toml` beside 64591
  (no HiCache); ready 11:02; cron guard armed.
- GPU pool 581,888 tokens (64591: 661,888), plus a 1,163,840-token host pool.
- Real traffic from 11:02 to 23:00 (`glm-ab-report`, worker TP0 logs plus the usage ledger):

| | 64591 (no HiCache) | 64723 (write_back) |
|---|---|---|
| Requests | 2,560 | 4,371 |
| Errors | 5 | 0 |
| Latency p50 / p90 (end to end) | 1.9 / 13.3 s | 2.2 / 11.6 s |
| ms per output token (p50) | 7.4 | 7.2 |
| Combined prefix hit, all hours | 0.934 | 0.978 |
| Combined prefix hit, 20:00–23:00 | 0.92–0.94 | 0.97 |
| Cold (recomputed) prompt tokens | 22.3M of 340M (6.6%) | 13.4M of 611M (2.2%) |
| Decode tok/s per request, evening | 184–212 | 180–193 |
| Guard probes garbled | 6 of 125 (known low-effort `</think>` slip; dry-run) | 0 of 72 |

**No cost visible.** The canary took 1.7× the traffic with 12% less GPU KV space.
Decode speed, ms per token and accept length stayed the same within workload noise.
Tail latency was better, with 0 errors.

**Caveat: the hit-rate gap is flattered by routing.** At low load the gateway sends ties to
the newest worker, so the canary saw its own sessions' follow-ups, while 64591 got overflow
turns whose earlier context lived on the canary. The controlled evidence for the
eviction benefit remains GLMHCV2 (~0.87 at c20, no drift over 2 h).

The evening load peaked at queue 4, not the 20–26 of the 09-11/12 bursts, so the
heavy-eviction case was not retested live.

**Decision (owner, 2026-09-15): promote.**
- `models/glm-5.3.toml` gains the HiCache keys, with `write_back` in `custom_args`.
- 64591 is retired, and 64723 becomes the sole GLM worker.

## What a production change would involve

`write_back` is the only policy that holds at c16–c20. Moving the production
worker to it is more than a flag: container v0.5.15 → v0.5.18 (HiCache with
speculative decoding needs v0.5.18), plus `--hicache-write-policy write_back`,
`--page-size 64` and mem 0.90 as tested. `worker.pbs` reads `enable_hicache`,
`hicache_ratio` and `hicache_io_backend` but has no write-policy key, so the
policy would go in `custom_args`. Boot the exact final flag-set as a test before
any canary.

Order (owner review 2026-09-13): the container upgrade first, as its own change,
matched as closely as possible to today's config and validated; then write_back
as a second change. Bundling them would leave any regression unattributable on
the busiest tier.

## Artifacts (head, `/home/CLUSTER_USER`)

- Job script `spike-build/glm_r2.pbs`; output `spike-build/GLMR2.o64148`.
- Engine logs `spike_r2_wts.log`, `spike_r2_wb.log`.
- `spike-build/r2/`: per-leg bench JSON (`results_v2.jsonl`, `raw_r2_*`),
  probe results `hcab_r2_*`, 10-s samplers `r2_*_metrics.txt`, full dumps
  `r2_*_full_*`, sustained-load log `r2_acc_load.txt`, counter analysis
  `r2_counters.py`.
