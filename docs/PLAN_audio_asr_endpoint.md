# Audio transcription endpoint (MERaLiON-3-3B-ASR): design and rollout

2026-09-14. Scope for a push tonight or tomorrow, alongside the GLM HiCache
decision and the vLLM/SGLang review.

**Status 2026-09-15: built as v0.3.39.** Owner decisions: test under gateway-admin first,
the ASR worker perpetual through the 09-25 lab-a trial, the internal port pinned by
the backend, and the 09-13 incident fixes bundled into the same tag. Deviations from the
design below: the promoted TOML is a new `models/meralion-3-3b-asr.toml` (the `_pending/`
copy is left for its owner's unpushed commits); images/video do not yet record usage
(the helper `_record_simple_usage` exists for them).

## Scope

**In**
- `POST /v1/audio/transcriptions` on the gateway (OpenAI-compatible multipart).
- A new `meralion_asr` backend script.
- Two `worker.pbs` changes.
- Promoting the 3B TOML into `models/`.
- Serving under `gateway-admin` first, then exposing it to `lab-a`.

**Out**
- `/v1/audio/translations` and streaming transcription.
- `verbose_json`, `srt` and `vtt`: the sidecar returns no timestamps.
- MERaLiON-3-10B: transformers-only, so it stays in `models/_pending/`.
- Accounting by audio duration, which needs a ledger schema change.
- Sharing a GPU with other models.

## Facts that shape the design

These come from sidecar probe job 65019 (2026-09-14) and from reading the code.

| Fact | Consequence |
|---|---|
| The sidecar ignores `model` and `response_format` and always returns `{"text": ...}`. Every variant, including `bogus-model` and no model, returned 200. | The gateway must enforce the model name itself. It serves `json` and `text` (converting) and refuses the rest. |
| The sidecar has `--served-model-name`, `--internal-port` (0 = auto; auto picked 127.0.0.1:18000) and `--gpu-memory-utilization`. | Pass all three. Without `--served-model-name`, `/v1/models` reports the weights path as the id. |
| The sidecar has no `/health` or `/metrics` (404). It serves only `/v1/models` and `/v1/audio/transcriptions`, and is ready in about 80 s. | See the next row. |
| Worker activity comes only from `worker.pbs` scraping `http://HEAD_IP:PORT/metrics`. The worker writes `last_activity` to the registry, and the gateway reaper reads it. | A 404 there means "never active". The worker would be reaped, or self-exit, one idle timeout after boot even while in use. **It must scrape the internal vLLM's `/metrics`.** |
| The production gateway venv has no `python-multipart`, so `request.form()` is unavailable. | Parse the two needed fields with the standard library. No new dependency to install on GATEWAY_HOST. |
| Only the chat path records usage; the images route records nothing. | The audio route records its own usage row (0 tokens, latency, status, jobid). |
| The `lab-a` project's 4-GPU cap is full: 3 member jobs plus Qwen3.6 worker 64926. | A worker booted under lab-a's project would queue, and the guard would answer every request with a 503. |
| `container` wins over `container_home` in `worker.pbs`. | The pending TOML already boots the tested `vllm-v0.16.0.sif`. Set both to it for clarity. |
| The pending TOML has `walltime = "04:00:00"`. | The worker would die every 4 h. Use `336:00:00`, as other SCHEDULER_QUEUE workers do. |

## Changes

### 1. `pbs/_backends/meralion_asr.sh` (new)

Implements `meralion_asr_{setup_env,launch_server,wait_server_ready,cleanup}` plus the
`vllm_*` aliases, the same way as `comfyui.sh`.

- **setup_env:** `module load apptainer/1.4.1 squashfuse/0.5.2`, `CUDA_VISIBLE_DEVICES=0`
  (PBS exports the UUID form), overlay path from `toml_section_get backend_args python_overlay`
  (default `/SCRATCH_STORE/llm-models/meralion_pkgs`).
- **launch_server:**
  ```
  INTERNAL_PORT=<free 127.0.0.1 port picked now>
  apptainer exec --nv --bind /SCRATCH_STORE:/SCRATCH_STORE --bind /SHARED_STORAGE:/SHARED_STORAGE \
      --env PYTHONPATH=$OVERLAY --env PYTHONNOUSERSITE=1 $VLLM_SIF \
      python3 -m meralion_3_asr.serve serve --model $WEIGHTS \
        --served-model-name $SERVED_NAME --host $HEAD_IP --port $PORT \
        --internal-port $INTERNAL_PORT --gpu-memory-utilization $GPU_MEM_UTIL \
        --internal-log $LOG_DIR/internal-vllm.log
  export METRICS_URL=http://127.0.0.1:$INTERNAL_PORT/metrics
  ```
- **wait_server_ready:** poll `/v1/models` (as `vllm.sh` does), then check that the id equals `$SERVED_NAME`.
- **cleanup:** kill the sidecar's process group, which also stops the internal vLLM.

### 2. `pbs/worker.pbs` (two lines, no effect on other backends)

- Line 175: add `meralion_asr` to the `backend.name` allowlist.
- `scrape_metrics`: use `${METRICS_URL:-http://${HEAD_IP}:${PORT}/metrics}`. The internal
  server is plain vLLM, so the existing `vllm:*` metric names apply unchanged.

### 3. Gateway (`main.py`, `config.py`)

**`POST /v1/audio/transcriptions`:**
1. Authenticate (`verify_request_ctx`).
2. Enforce the size limit. Check `Content-Length` first, then read the stream with a running
   cap (`audio_max_upload_mb`, default 200; the sidecar's own cap is 512). Over the limit: 413.
3. Scan the multipart body with the standard library for `model` (required: 400 if missing,
   as OpenAI does) and `response_format`. `json` (the default) and `text` are supported;
   anything else gets a 400 naming the supported formats.
4. `_resolve_model` (ACL, alias, group gate). Require `spec.model_type == "audio_asr"`,
   otherwise 400.
5. Boot or route using the images-route pattern: `_boot_group_for`, a route-only refusal,
   `find_ready`, then `ensure_ready`. This inherits the v0.3.37 duplicate-submit guard.
6. `_open_forward`, then POST the **raw bytes** with the original `Content-Type`, so the
   boundary is preserved. Timeout 300 s (a 90 s clip took 233 ms).
7. Response: pass `json` through unchanged; for `text`, return `PlainTextResponse(body["text"])`.
   Upstream errors map to 502 with the upstream status in the message.
8. Record usage: `usage_db.record(..., prompt_tokens=0, completion_tokens=0,
   cached_tokens=0, latency_ms, status, jobid, requested_model)`.

**Guard in `_handle`:** an `audio_asr` model on the chat, completions, embeddings, responses or
messages routes gets a 400 pointing to `/v1/audio/transcriptions`. This stops a chat client
from cold-booting an ASR GPU.

**Config:** `audio_max_upload_mb: int = 200` on `GatewayConfig`.

### 4. `models/meralion-3-3b-asr.toml` (promoted from `_pending/`)

- `backend.name = "meralion_asr"`; `container` and `container_home` both set to `vllm-v0.16.0.sif`.
- `pbs.walltime = "336:00:00"`.
- `backend_args.python_overlay` set to the `meralion_pkgs` path; `gpu_memory_utilization = 0.85`
  (as benched).
- `meralion-3-10b.toml` stays in `_pending/`.

### 5. Group config on GATEWAY_HOST (runtime state, not git; validate with tomllib before `mv`)

- **Test phase:** add `meralion-3-3b-asr` to `gateway-admin` `[serving].models`. It boots under
  `PBS_PROJECT` on `SCHEDULER_QUEUE`.
- **lab-a phase:** add it to `lab-a` `routed_models` (route-only on the gateway-admin
  worker; `shares_workers_with = ["gateway-admin"]` is already set). Route-only consumers
  cannot boot, so either keep it in `gateway-admin` `perpetual` through the 09-25 trial, or
  accept 503s while it is idled out.

## Decisions

- **(a) Test under gateway-admin first:** yes. It's also forced by lab-a's full GPU cap. lab-a
  then gets it route-only on the gateway-admin worker, so the trial's GPU hours are charged to
  `PBS_PROJECT`. **Owner call:** perpetual through 09-25 (one H200 on SCHEDULER_QUEUE held
  continuously), or on-demand with 503s whenever it has idled out.
- **(b) Internal port:** pin it, but not to a constant. The backend picks a free local port at
  launch and passes it explicitly. That's deterministic and logged, avoids the auto-pick race
  when two 1-GPU workers share a node, and gives `METRICS_URL` a known target.

## Tests

- **Gateway unit tests** (mocked registry and httpx transport; no cluster, no shared SSH socket):
  - multipart scan: model first, last or missing; quoted names; file part before `model`;
  - 413 by `Content-Length` and by streamed size;
  - non-audio model gives 400; route-only gives 503;
  - the forward preserves the body bytes and `Content-Type`;
  - `response_format` json, text and unsupported;
  - a usage row is recorded;
  - the chat guard gives 400.
  - The full suite stays green.
- **Scripts:**
  - `bash -n` on the new and changed scripts;
  - `worker_submit.sh --dry-run` for glm-5.3, deepseek-v4.1-flash, qwen3.8-27b-fp8 and sdxl
    is unchanged;
  - the meralion dry-run shows the expected select.
- **Cluster:**
  - boot with `worker_submit.sh` (gateway-admin, SCHEDULER_QUEUE) until the registry shows ready;
  - `curl` from the head straight to the worker (no token);
  - after a request, the worker's registry `last_activity` moves, which proves the
    metrics override works.
- **Gateway E2E, run by the owner or Ly with their tokens** (this session handles no tokens):
  - `json` and `text` responses;
  - a 413 on an oversized file;
  - a 400 for a chat request to the ASR model;
  - then the lab-a check through `https://<gateway-host>:8443/v1/audio/transcriptions`.

## Rollout sequence

| When | Step | Tag |
|---|---|---|
| Tonight 23:00 | GLM A/B report, then promote or roll back the HiCache canary. `models/glm-5.3.toml` only; kept separate from audio so any regression can be attributed. | own tag |
| Tonight | Build the audio pieces and pass the unit tests and dry-runs. **No deploy.** | — |
| Tomorrow AM | Audio release: code, backend, `worker.pbs`, promoted TOML. Pull, handover and head sync. Check `/health` version, unchanged aliases and running workers; `worker.pbs` changes only affect new boots. Then the gateway-admin group edit, boot the ASR worker, direct test, owner E2E. | next tag |
| Tomorrow PM | After E2E passes: lab-a `routed_models` (+ perpetual if chosen), Ly E2E. | config only |
| Parallel | DeepSeek vLLM-vs-SGLang benchmark: vLLM DSV4.1 image to SIF, then one flash test job. No gateway change. | — |

**Rollback:**
- Deploy the previous tag (the route disappears).
- `qdel` the ASR worker and remove it from the group config.
- `worker.pbs`'s `METRICS_URL` override is inert when unset.

## Risks

- **course-101 is untouched.** The route is additive, and the `worker.pbs` edits are no-ops for other
  backends; confirmed by the dry-runs.
- **Gateway memory.** Uploads are held in memory up to the cap, per concurrent request, so
  check GATEWAY_HOST's free RAM before raising the cap.
- **GPU use.** A whole H200 for a 3B model (0.85 of memory, as benched); `--gpu-memory-utilization`
  could come down later.
- **Response formats.** Clients asking for `verbose_json`, `srt` or `vtt` get a clear 400,
  not a silent format mismatch.

**Effort:** backend plus `worker.pbs` about 1 h; route, guard and tests about 2.5 h; TOML 15 min;
deploy plus direct test about 1 h.
