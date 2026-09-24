# Future work

Items that were considered, scoped, or partially attempted during the
initial project (Phases 0-6 + the long-context investigation) and explicitly
**deferred** rather than implemented. They aren't blocking the current
production deployment but are worth re-evaluating periodically.

Last updated: 2026-09-17 (item 13: worker API node targeting / status codes / qstat).

---

## 1. DeepSeek-V4 onboarding

**State:** waiting on first-party HF release.

**Why deferred:** the original Phase 4 charter included a second model
profile to prove "backend swap = one TOML edit." We did that via SGLang
adoption; DeepSeek-V4 specifically was always conditional on availability.

**What lands when ready:**
- `models/deepseek-v4.toml` (mostly copy of `glm-5.2.toml` with new hf_repo,
  weights_dir, parameter count)
- `tool_call_parser = "deepseek_v4"` + `reasoning_parser = "deepseek_v4"`
  (the registered SGLang names — per [GOTCHAS #21](GOTCHAS.md))
- New `scripts/stage_model.sh` invocation to pull weights via DATAMOVER_QUEUE
- If model is BF16 only: multi-node bring-up (see item 2 below)

**Trigger:** when `huggingface.co/deepseek-ai/DeepSeek-V4` (or equivalent
first-party path) appears.

**Effort:** ~1 hour of mechanical work + 1 PBS-hour to test, assuming
single-node FP8 release.

---

## 2. Multi-node BF16 / >753B model support

**State:** code partially in place; vllm-openai container lacks Ray.

**Why deferred:** the GLM-5.2-FP8 release fits on a single 8× H200 node.
The "let's serve 2-node BF16" path was the original plan but FP8
sidelined it. Code paths in `pbs/_backends/vllm.sh` for Ray bootstrap
and `pbs_tmrsh` worker startup are written and tested via the original
Phase 0 adversarial review, but they short-circuit at `NNODES==1` because
the upstream `vllm/vllm-openai:v0.23.0` container doesn't ship Ray.

**What's needed:**
- Rebuild the vLLM SIF with `pip install ray` baked in (via
  `containers/build_vllm_sif.sh` with a build-time overlay, or a
  `Dockerfile.gateway` that inherits from upstream + adds Ray)
- Re-test the multi-node Ray bootstrap end-to-end on 2 × 8 H200
- Document the failure modes (Ray address discovery, NCCL all-reduce
  over inter-node IB)

**Trigger:** any model release that doesn't fit on one node, OR a need
to serve BF16 GLM-5.2 specifically for accuracy reasons.

**Effort:** ~½ day to rebuild the SIF + ~2-4 hours of cluster time to
debug Ray inter-node bring-up (we know it works on this cluster from
`<cluster-env-script>` but never
end-to-end with vLLM).

---

## 3. vLLM regression re-test on 0.24+

**State:** vLLM 0.23.0 needs `--enforce-eager` for `glm_moe_dsa` due to
the torch.compile deadlock (GOTCHAS #16). The retained
`models/glm-5.2-vllm.toml` exists specifically for this regression test.

**Why deferred:** SGLang is 15× faster currently. Until vLLM ships the
MoE perf fixes tracked in upstream issue #46654, there's no benefit.

**Trigger:** vLLM 0.24 or 0.25 release (monitor
https://github.com/vllm-project/vllm/releases).

**Test:** swap `models/glm-5.2-vllm.toml`'s `enforce_eager` to `false`,
submit a worker, run `scripts/bench_backend.py` against it, compare to
the SGLang baseline in `docs/benchmarks/`. If decode ≥38 tok/s at 256K
context, vLLM is back in contention.

**Effort:** ~1 hour (one cold boot + one bench run).

---

## 4. FlashInfer linear backend re-enable

**State:** disabled via `--linear-backend cutlass` in `vllm.sh` because
the upstream container's FlashInfer wheel doesn't ship the cubin for
FP8 GEMM on Hopper (GOTCHAS #17).

**Why deferred:** cutlass works. The FlashInfer path would be marginally
faster but isn't critical.

**Trigger:** FlashInfer's next release including the missing FP8 GEMM
cubin (track https://github.com/flashinfer-ai/flashinfer).

**Test:** rebuild the vLLM SIF with the new FlashInfer, drop
`LINEAR_BACKEND=cutlass` override, boot, smoke-test, bench.

**Effort:** ~30 min.

---

## 5. Sequence-parallel inference for >512K per-request context

**State:** untested. SGLang has `--enable-dsa-prefill-context-parallel`
specifically for DSA models. We've never tried it.

**Why deferred:** 512K is sufficient for all known use cases on this
deployment. Sequence parallel adds inter-GPU all-reduce overhead during
prefill, which may or may not be a net win.

**What it does:** splits a single long sequence across multiple GPUs so
each holds 1/N of the tokens. Effective per-request context could go to
~1M-2M before hitting HBM ceilings again. Decode performance impact
unknown — likely 10-30% slower due to extra all-reduce traffic.

**Trigger:** real user demand for >512K context. (None today.)

**Test:** add `enable_dsa_prefill_context_parallel = true` to
`models/glm-5.2.toml`, bump `max_model_len` to 1M, boot, probe with
800K+ prompts via `scratchpad/long_ctx_probe.py`, measure decode rate
via `scripts/bench_backend.py`.

**Effort:** ~1 hour. Failure mode: hangs at boot or accuracy degrades
in long-context recall tests.

---

## 6. FP4 KV cache for `glm_moe_dsa`

**State:** not implemented in SGLang or vLLM as of mid-2026.

**Why interesting:** would halve per-token KV slot again (FP8 → FP4),
pushing per-request context to ~1M on the current 8× H200 setup
without any other changes.

**Trigger:** SGLang's `glm_moe_dsa` backend adds FP4 KV (look for
`dsa_*_backend = flashmla_fp4_kv` or similar in the args dump), OR vLLM
ships equivalent.

**Test:** flip `kv_cache_dtype = "fp4"` (or whatever the actual flag
name turns out to be) in `models/glm-5.2.toml`, reboot, verify
max_total_num_tokens roughly doubles again.

**Effort:** ~30 min once the kernel ships.

---

## 7. Hardware upgrade considerations

**State:** documented, no plan.

**What would unlock:**

| Hardware | Win | Caveat |
|---|---|---|
| Blackwell B200/B300 | Native FP8 KV in TRT-LLM, denser HBM (192 GB per GPU), larger KV pools | Significant capex |
| GH200 | NVLink-C2C between Grace CPU and Hopper GPU at ~900 GB/s — actually makes CPU offload of MoE experts viable (43 tok/s reported in research) | Different cluster topology; not in our procurement path |
| Multi-node 16× H200 | 2× aggregate HBM → 1M-2M per-request context, multi-user scaling | Requires Ray-in-container (item 2 above) |

**Trigger:** institutional hardware refresh, OR specific workload that
needs guarantees only the new hardware can provide.

---

## 8. Per-token rate limiting

**State:** explicitly skipped in Phase 6 (3-5 users, not needed).

**Trigger:** if active user count grows past ~10 OR if a single user's
workload starts saturating the worker and impacting others.

**What it'd look like:** `[security].rate_limit_per_min = 60` in
`config.toml`, ~30-line middleware in `main.py` using an in-memory
sliding-window counter per token prefix. Phase 6's original proposal
had this scoped out.

**Effort:** ~1 day. Skip until needed.

---

## 9. Audit log analytics

**State:** journald handles raw logs; no structured audit emitted.

**Trigger:** any compliance / billing-by-usage requirement.

**What it'd look like:** structured `audit.jsonl` written by a
middleware: `{ts, user, prefix, ip, model, status, prompt_tokens,
completion_tokens, ms}`. Then `gateway-admin usage --user X --since 7d`
reads the file.

**Effort:** ~½ day to write, ~½ day to test rotation. Skip until needed.

---

## 10. Per-tenant quotas

**State:** explicitly scoped out as "Phase 7+" in Phase 6 proposal.

**Trigger:** multi-team deployment where one team's runaway agent could
exhaust another team's GPU-hours.

**Effort:** non-trivial. Would need persistent storage (current token
store is rotation-friendly hash-only) + scheduling integration.

---

## 11. Reasoning effort exposed as per-request OpenCode tier

**State:** server default is `max`; per-request `chat_template_kwargs`
override works but client UIs don't surface it.

**What it'd look like:** OpenCode's `--reasoning-effort high|max` flag
(or `Cmd-K` UI in the TUI) → `chat_template_kwargs.reasoning_effort`
override per turn. Useful when you know a question doesn't need full
reasoning.

**Effort:** depends on OpenCode upstream. Not our code to change. If
OpenCode adds a generic `--option key=value` passthrough, we'd document
the recipe.

---

## 12. Two-vendor independent confirmation: per-request KV streaming

**State:** confirmed twice that SGLang's hicache and vLLM's LMCache both
extend cross-request prefix sharing only, NOT per-request KV (GOTCHAS
#30, #33). No vendor has shipped per-token KV streaming as of mid-2026.

**Re-evaluate:** check SGLang and vLLM release notes every 6 months for
"per-token KV swap", "streaming KV", or "GPU-CPU KV paging". If one of
these terms ever appears, the per-request 512K ceiling can be broken
without hardware changes.

---

## 13. Worker API: node targeting, lifecycle status codes, full qstat pull

**Requested:** 2026-09-17 (owner), after v0.3.43 shipped the replace command.

**State (what exists today):**
- *Node targeting:* `worker_submit.sh --hosts <node>` exists and the gateway uses it
  internally (v0.3.39 `_pick_pinned_host` pins the next boot AWAY from a node that
  just failed). There is no API or per-request way for an operator to say "boot this
  worker on hpc-the GPU cluster-gNN". `POST /v1/workers/boot` takes only the model.
- *Status:* `GET /v1/workers` lists registry state (`pending|booting|ready|stopped`)
  and `/health.replacements` / `.crash_reboot` / `.admission` carry their own phases.
  Nothing maps a worker to one lifecycle code that also covers the PBS side
  (queued, held, running-but-not-registered, failed with exit status, walltime
  exhausted) or the boot-failure reasons the gateway already knows
  (`_start_failure`: F/X/held, start-deadline qdel, bad-node pin).
- *qstat:* `GET /v1/admin/workers/{jobid}/pbs-stats` returns a hand-parsed subset
  plus the last 2000 chars of `qstat -f` / `qstat -xf` text. The JSON form
  (`qstat -f -F json <id>`, which `pbs_job_status` already runs internally) is not
  exposed, so callers cannot get `resources_used.gpu_usage`, `exec_vnode`,
  `Variable_List`, `comment` or `Exit_status` as structured fields.

**Why deferred:** each piece exists as an internal helper; none was exposed because
the admin SPA and benchboard had no consumer for it yet. The replace command and
benchboard v2 now do.

**Trigger:** benchboard v2 Phase A (needs structured per-worker status + qstat JSON)
and the first replace run on a live worker (operator wants to pick the node).

**What lands (one release, v0.3.4x):**
1. `POST /v1/workers/boot` and `POST /v1/admin/workers/{jobid}/replace` accept an
   optional `"node": "hpc-the GPU cluster-gNN"` (single-node jobs only; validated against
   `pbsnodes` name + queue `Qlist` + free shape via the v0.3.40 capacity check,
   refused with 409 when the node cannot take the job, so the request never
   queues). Passed through as `--hosts`. Explicit node wins over the bad-node pin.
2. `GET /v1/workers/{jobid}/status` → one document per worker:
   `{"jobid", "served", "group", "code", "detail", "since", "pbs": {...}}` with a
   closed set of codes: `queued` (with PBS comment), `held`, `starting` (R, not yet
   registered), `loading` (registered pending/booting), `ready`, `draining`
   (replace/walltime successor live), `stopping`, `stopped`, `failed` (with
   `Exit_status` / `_start_failure` reason), `walltime_exhausted`, `unknown`
   (registry and PBS disagree or query failed — never reported as stopped).
   Non-superadmins see only their group's workers (same rule as DELETE).
3. `GET /v1/admin/workers/{jobid}/pbs?full=1` → the parsed `qstat -f -F json`
   record (falls back to `qstat -xf -F json` for finished jobs), untruncated,
   `Variable_List` redacted of anything matching `*TOKEN*|*SECRET*|*KEY*`
   (worker jobs carry the registration secret in their environment). Superadmin
   and group owner only, read-only, 10 s SSH timeout like `pbs-stats`.
4. `/health` unchanged; benchboard reads 2 and 3 instead of shelling to `qstat`.

**Effort:** ~1 day including tests: the status mapper is the only new logic
(table-driven from `job_state`/`substate`/registry state), plus the redaction
test for `Variable_List`. Node validation reuses `pbs_capacity` + `_free_nodes`.

---

## How to add to this list

When something gets explicitly deferred (not just postponed today but
ruled out of scope for the moment), add a numbered section here with:

1. **State** — what exists in the code today
2. **Why deferred** — what we learned during the original push
3. **Trigger** — what event would make it worth re-opening
4. **What lands** — concrete deliverable
5. **Effort** — rough time estimate

The point of this doc is to give a future maintainer a clear answer to
*"why didn't they do X?"* — and a starting recipe if X becomes relevant.
