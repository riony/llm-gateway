# Configuration reference

Every TOML knob across the gateway and model configs, with defaults and
semantics.

## Gateway config — `~/.config/llm-gateway/config.toml`

Loaded by `llm_gateway/config.py`. Resolution order:
1. `--config FLAG` to the `llm-gateway` CLI
2. `$LLM_GATEWAY_CONFIG`
3. `./config.toml`
4. `~/.config/llm-gateway/config.toml`

Missing file → defaults (open auth, plain HTTP on 127.0.0.1:8080). Useful
for dev; not what production wants.

### `[gateway]`

| Key | Default | Meaning |
|---|---|---|
| `bind_host` | `"127.0.0.1"` | Interface to bind. `"0.0.0.0"` for all interfaces (production). |
| `bind_port` | `8080` | Listen port. `8443` is the production HTTPS port. |
| `passive` | `false` | If true, refuse to qsub new workers (returns 503). Only routes to workers already in the registry. Used on the HA secondary. |
| `cold_start_max_seconds` | `1500` | How long to wait for a worker to become ready before timing out (504 / SSE `timeout` phase). 25 min covers worst-case cold loads. |
| `audio_max_upload_mb` | `200` | Largest multipart upload `POST /v1/audio/transcriptions` accepts (413 above it). Held in memory per request; the MERaLiON sidecar's own cap is 512 MB. (v0.3.39) |
| `portal_sessions_db` | `""` (= `~/.config/llm-gateway/portal-sessions.db`) | v0.4.2. Where the read-only `/portal` keeps its browser sessions (SQLite, 0600). The environment variable `LLMGW_PORTAL_SESSIONS_DB` is the fallback (the test suite uses it); the file is host-local and never synced. | Sessions are per gateway: after a failover users sign in again. |
| `admission_control` | `warn` | v0.3.40. Before a cold-boot submit: is the project under its GPU cap, is there a free node in the queue with the job's shape, and is the group's `max_workers_per_model` respected? `warn` logs what would be refused (`/health.admission.would_refuse`); `enforce` refuses with 503 and creates no job; `off` skips the checks. | v0.3.41: pre-walltime replacement successors are exempt from the ceiling (their predecessor is still live by design); the capacity check still applies to them. `/health.duplicates` counts ready workers only.
| `peer_health_urls` | `[]` | v0.3.44. `/health` URLs of the OTHER gateways (e.g. `["https://<standby-host>:8443/health"]` on GATEWAY_HOST). Before a worker replacement qdels the predecessor it waits for their `routing.inflight` on that job to reach zero (after one registry refresh + 5 s, so they have seen the replace marker); an unreachable peer holds the drain until `drain_timeout_seconds`. `[failover] peer_health_url` is added automatically. Boot-only (`[gateway]`): needs a hand-over. |
| `boot_start_deadline_seconds` | `300` | v0.3.40. A submitted worker still queued after this long is `qdel`'d and the boot fails (503 with PBS's comment): the caller has timed out anyway. 0 disables. |
| `registry_cache_seconds` | `5` | TTL for the cached registry view. Lower → fresher worker discovery, more SSH round-trips. |
| `keepalive_interval_seconds` | `5` | Cadence of SSE `: loading model, Ns elapsed` keepalive comments during cold start. |
| `upstream_request_timeout` | `600` | Per-upstream-request httpx timeout. Long generations may need this high. |
| `forward_port_low` | `39000` | Lower bound of the local port pool used for dynamic SSH `-L` forwards. |
| `forward_port_high` | `39999` | Upper bound of same. |

### `[cluster]`

| Key | Default | Meaning |
|---|---|---|
| `user` | `"CLUSTER_USER"` | Cluster username for SSH. |
| `host` | `"HEAD_NODE_IP"` | Cluster head node. The hostname `HEAD_NODE` doesn't resolve from this workstation; use the IP. |
| `ssh_port` | `22` | SSH port on the head. |
| `llm_gateway_home` | `"/home/CLUSTER_USER/llm-gateway"` | Where the project lives on the cluster. Worker.pbs reads its TOML from here. |
| `registry_dir` | `"/home/CLUSTER_USER/llm-gateway/state/workers"` | Where workers write their `{jobid}.json`. Gateway reads via SSH-cat. |
| `ssh_master_path` | `"/tmp/llm-gateway-master.sock"` | Unix socket path for the SSH ControlMaster. |
| `ssh_persist` | `"yes"` | OpenSSH `ControlPersist`. `"yes"` = never expire. Self-heal (`ensure_alive`) still handles unexpected drops. |

### `[models]`

| Key | Default | Meaning |
|---|---|---|
| `dir` | `<package_root>/../models` | Directory of model TOMLs to scan at boot. Override to point at a different layout (e.g. `/usr/local/llm-gateway/models/`). |

### `[auth]`

| Key | Default | Meaning |
|---|---|---|
| `tokens_file` | unset | Path to the hashed token store (managed by `gateway-admin`). Without this, falls back to `tokens` plaintext list. |
| `tokens` | `[]` | Inline plaintext list (dev / migration only). Checked AFTER the hashed store. |
| `allow_anonymous` | `false` | v0.3.45. Anonymous access happens ONLY when this is true AND neither `tokens_file` nor `tokens` is set. Authentication fails closed otherwise: a store with no active token (last one revoked) answers 401, and a tokens file that cannot be read answers 503 to token requests (the last good list keeps serving if it was read before). Before v0.3.45 both cases made every request anonymous. |

### `[tls]` *(Phase 6)*

| Key | Default | Meaning |
|---|---|---|
| `cert_file` | unset | Path to a PEM-encoded certificate. Required to enable HTTPS. |
| `key_file` | unset | Path to the PEM-encoded private key. Mode 0600. Required to enable HTTPS. |

Both must be set for TLS to engage; either missing → plain HTTP (dev /
loopback only).

### `[security]` *(Phase 6)*

| Key | Default | Meaning |
|---|---|---|
| `allowlist_cidrs` | `[]` | List of CIDR strings. If non-empty, requests whose source IP is not in any listed network get HTTP 403 BEFORE auth checks run. Empty → no IP filtering. |

## Production primary config

```toml
# ~/.config/llm-gateway/config.toml on GATEWAY_HOST
[gateway]
bind_host = "0.0.0.0"
bind_port = 8443
passive   = false
cold_start_max_seconds     = 1500
registry_cache_seconds     = 5
keepalive_interval_seconds = 5
upstream_request_timeout   = 600

[cluster]
user             = "CLUSTER_USER"
host             = "HEAD_NODE_IP"
llm_gateway_home = "/home/CLUSTER_USER/llm-gateway"
registry_dir     = "/home/CLUSTER_USER/llm-gateway/state/workers"
ssh_master_path  = "/tmp/llm-gateway-master.sock"
ssh_persist      = "yes"

[models]
dir = "/home/CLUSTER_USER/llm-gateway/models"

[auth]
tokens_file = "~/.config/llm-gateway/tokens.json"

[tls]
cert_file = "~/.config/llm-gateway/tls.crt"
key_file  = "~/.config/llm-gateway/tls.key"

[security]
allowlist_cidrs = ["<tailnet-cidr>", "<campus-cidr>", "127.0.0.0/8"]
```

## Production secondary config (passive)

```toml
# ~/.config/llm-gateway/config.toml on STANDBY_HOST
[gateway]
bind_host = "127.0.0.1"
bind_port = 8080
passive   = true            # do not auto-qsub workers
cold_start_max_seconds     = 1500
registry_cache_seconds     = 5
keepalive_interval_seconds = 5
upstream_request_timeout   = 600

[cluster]
user             = "CLUSTER_USER"
host             = "HEAD_NODE_IP"
llm_gateway_home = "/home/CLUSTER_USER/llm-gateway"
registry_dir     = "/home/CLUSTER_USER/llm-gateway/state/workers"
ssh_master_path  = "/tmp/llm-gateway-master.sock"
ssh_persist      = "yes"

[models]
dir = "<gateway-checkout>/models"

[auth]
tokens_file = "~/.config/llm-gateway/tokens.json"
```

No `[tls]` / `[security]` — loopback only, plain HTTP. The secondary is
admin/dev-only as long as the primary is healthy.

## Model TOMLs — `models/*.toml`

Each file describes one served-model-name. The gateway scans the directory
once at boot. Two files can reference the same weights with different
backends and different served names (e.g. `glm-5.2.toml` is SGLang;
`glm-5.2-vllm.toml` is vLLM).

### `[model]`

| Key | Required | Meaning |
|---|---|---|
| `name` | yes | Internal model identifier. Becomes the primary key in `cfg.models[…]`. |
| `display_name` | no | Human-readable label (logs, future UI). |
| `hf_repo` | yes | HuggingFace repo for weight staging (`scripts/stage_model.sh`). |
| `parameters_b` | no | Param count in billions, documentation only. |
| `dtype` | no | `fp8`, `bf16`, `fp16` — documentation. |
| `weights_dir` | yes | Local path to safetensors on shared storage. Must match `weights_dir` in stage_model.sh. Must match regex `^/[A-Za-z0-9._/-]+$`. |

### `[backend]`

| Key | Required | Meaning |
|---|---|---|
| `name` | yes | Which backend launcher to source (`vllm`, `sglang`, `trtllm`). worker.pbs validates against this whitelist. |
| `min_version` | no | Minimum backend version. Documentation only (no runtime check yet). |
| `container` | yes (one of) | Path to the SIF in the **prod** layout (`/usr/local/containers/...`). |
| `container_home` | yes (one of) | Path to the SIF in the **home** layout (`/SHARED_STORAGE/.../applications/containers/...`). worker.pbs picks whichever exists. |

### `[pbs]`

| Key | Required | Meaning |
|---|---|---|
| `project` | yes | PBS project, e.g. `PBS_PROJECT`. |
| `queue` | yes | PBS queue, e.g. `SCHEDULER_QUEUE`. |
| `nodes` | yes | Number of compute nodes (1 for our single-node FP8 deployment). |
| `gpus_per_node` | yes | Usually 8. |
| `ncpus` | yes | CPUs per node (usually 96 on the GPU cluster). |
| `mem` | yes | Memory per node, e.g. `"1000gb"`. Must match regex `^[0-9]+[gmGM][bB]?$`. |
| `walltime` | yes | PBS walltime, `HH:MM:SS`. Must match regex `^[0-9]{1,3}:[0-9]{2}:[0-9]{2}$`. |

`worker_submit.sh` reads this block to derive
`-l select=N:ncpus=X:ngpus=Y:mpiprocs=1:mem=Z -l walltime=W`.

### `[backend_args]`

| Key | Default | Meaning |
|---|---|---|
| `tensor_parallel_size` | required | vLLM `--tensor-parallel-size`, SGLang `--tp`. Usually 8. |
| `pipeline_parallel_size` | required | vLLM `--pipeline-parallel-size`. 1 for single-node. |
| `max_model_len` | required | Max context length the engine advertises. We use 131072 (128K) for GLM-5.2; the model itself supports up to 1M. |
| `trust_remote_code` | required | vLLM `--trust-remote-code`. GLM uses custom modeling files so this is true. |
| `gpu_memory_utilization` | required | vLLM `--gpu-memory-utilization` (0-1). SGLang's equivalent is `--mem-fraction-static`. We use 0.92 for vLLM, 0.85 for SGLang per cookbook. |
| `enforce_eager` | optional | Documented in the TOML; consumed via env `ENFORCE_EAGER` defaulting to 1 (`--enforce-eager` on). Set to 0 to attempt CUDA graphs (currently broken on GLM-5.2 vLLM — see GOTCHAS #16). |
| `enable_auto_tool_choice` | optional | If `true`, vLLM gets `--enable-auto-tool-choice`. Required for tool-calling clients. |
| `tool_call_parser` | optional | vLLM `--tool-call-parser`, SGLang `--tool-call-parser`. `"glm47"` for GLM-5.x. |
| `reasoning_parser` | optional | vLLM `--reasoning-parser`, SGLang `--reasoning-parser`. `"glm45"` for GLM-5.x. |
| `enable_thinking_default` | optional | `true` → server-side `--default-chat-template-kwargs` includes `enable_thinking: true`. Per-request still wins. |
| `reasoning_effort_default` | optional | `"max"` → server-side default. Per-request still wins. Values: `low`, `medium`, `high`, `max`. |
| `temperature_default` | optional | vLLM `--override-generation-config` temperature. |
| `top_p_default` | optional | vLLM `--override-generation-config` top_p. |
| `kv_cache_dtype` | optional | SGLang `--kv-cache-dtype`. Values: `auto`, `bfloat16`, `fp8_e4m3`, `fp8_e5m2`. **`fp8_e4m3` on Hopper auto-routes DSA to the `flashmla_kv` kernel pair, ~halving per-token KV** — see GOTCHAS #32. Production default. |
| `attention_backend` | optional | SGLang `--attention-backend`. Values: `auto`, `dsa`, `flashmla`, `fa3`, `triton`, `flashinfer`. Leave unset for GLM-5.2 (DSA auto-dispatch works correctly with FP8 KV). |
| `enable_hicache` | optional | SGLang `--enable-hierarchical-cache`. Extends radix prefix cache (cross-request) into CPU tier. Does NOT extend per-request KV cap (GOTCHAS #30). Off in production. |
| `hicache_ratio` | optional | If hicache enabled, CPU pool / GPU pool ratio. Size per rank: budget `ranks x ratio x device_pool` against the PBS cgroup mem (see GOTCHAS; ratio 6 over-committed DRAM on a 1 TB cap). Use 2.0 (= SGLang default) on our 2 TB nodes; the 2026-09-12 round-1 A/B ran ratio 2.0 (per rank: 8 x 2 x 60 GB host pool). |
| `hicache_io_backend` | optional | `kernel` (recommended) or `direct`. |

All values pass through `_validate` regex checks before they reach the
shell:
- Names / parsers: `^[A-Za-z0-9_-]+$`
- Floats: `^[0-9]+(\.[0-9]+)?$`
- Booleans: `^(true|false)$`
- Effort: `^(low|medium|high|max)$`
- KV dtype: `^(auto|bfloat16|fp8_e4m3|fp8_e5m2)$`
- Attention backend: `^(auto|dsa|flashmla|fa3|triton|flashinfer)$`
- Hicache IO backend: `^(kernel|direct)$`

### `[gateway]`

| Key | Default | Meaning |
|---|---|---|
| `idle_timeout_minutes` | `20` | After this many minutes with no traffic (per the worker's own metric-based check), the worker self-shuts. |
| `served_model_name` | required | The string clients use in the `"model": "..."` field of OpenAI requests. The gateway's `cfg.models` dict maps this name to the ModelSpec. |
| `cold_start_max_seconds` | gateway-wide | v0.5.14. This model's readiness deadline (60..86400): request-path boot waits, replacement boot waits, submit claim and lease TTLs. |
| `replacement_lead_seconds` | gateway-wide | v0.5.14. This model's pre-walltime renewal lead (60..604800), also used by routing to avoid a worker about to be renewed. A gateway-wide value of 0 still disables renewal everywhere. |
| `verification_timeout_seconds` | `[replacement_verification]` | v0.5.14. This model's verification suite bound (10..600). |
| `verification_approval_seconds` | `[replacement_verification]` | v0.5.14. This model's manual approval window (10..1800). |

The four timing keys never apply to course-101: not for the course-101 group, and not for any model
the course-101 group offers, whatever the model TOML says (`/health` `model_timing` lists both the
applied overrides and any ignored ones). An out-of-range value makes the TOML invalid, and the
gateway keeps the previously loaded version of that model.

If multiple TOMLs share a `served_model_name`, last-loaded wins
(file-system iteration order — `sorted(models_dir.glob("*.toml"))`).

## Example: `models/glm-5.2.toml` (the production default)

```toml
# GLM-5.2 — default route, served via SGLang.

[model]
name           = "glm-5.2"
display_name   = "GLM 5.2 FP8 (default — SGLang backend)"
hf_repo        = "zai-org/GLM-5.2-FP8"
parameters_b   = 753
dtype          = "fp8"
weights_dir    = "/SHARED_STORAGE/llm-models/glm-5.2-fp8"

[backend]
name           = "sglang"
min_version    = "v0.5.14"
container      = "/usr/local/containers/sglang.sif"
container_home = "/SHARED_STORAGE/applications/containers/sglang.sif"

[pbs]
project        = "PBS_PROJECT"
queue          = "SCHEDULER_QUEUE"
nodes          = 1
gpus_per_node  = 8
ncpus          = 96
mem            = "1000gb"
walltime       = "04:00:00"

[backend_args]
tensor_parallel_size   = 8
pipeline_parallel_size = 1
max_model_len          = 524288       # 512K — enabled by FP8 KV cache below
trust_remote_code      = true
gpu_memory_utilization = 0.85
kv_cache_dtype         = "fp8_e4m3"   # auto-routes to flashmla_kv kernel

enable_auto_tool_choice  = true
tool_call_parser         = "glm47"
reasoning_parser         = "glm45"
enable_thinking_default  = true
reasoning_effort_default = "max"

[gateway]
idle_timeout_minutes = 20
served_model_name    = "glm-5.2"
```

## Token store — `~/.config/llm-gateway/tokens.json`

Managed by `gateway-admin`. Schema:

```json
{
  "tokens": [
    {
      "user":       "alice",
      "label":      "alice-laptop",
      "hash":       "<hex sha256 of plaintext>",
      "prefix":     "lgw_abcdef…",
      "created_at": "2026-06-27T15:00:00+00:00",
      "revoked_at": null
    }
  ]
}
```

- File mode is enforced to 0600 on every write.
- Atomic write: `tmp + replace()`. Inode changes on every update so the
  reload fingerprint (mtime_ns, inode, size) always invalidates.
- Plaintext token is shown **only once** at `gateway-admin issue` time. The
  hash is the canonical record.

## TLS material — `~/.config/llm-gateway/tls.{crt,key}`

- `tls.crt` mode 0644, distributed to users.
- `tls.key` mode 0600, stays on the gateway host.
- Self-signed, RSA-4096, SHA-256, 10-year validity.
- SAN list: every IP/DNS where the gateway accepts connections.

Regenerate as needed (see [OPERATIONS.md](OPERATIONS.md) → "Certificate
management").

## OpenCode client config — `~/.config/opencode/opencode.json`

For the default-group provider:

```json
"default-group": {
  "name": "the HPC centre LLM gateway",
  "npm": "@ai-sdk/openai-compatible",
  "options": {
    "baseURL": "https://<gateway-host>:8443/v1",
    "apiKey":  "lgw_…"
  },
  "models": {
    "glm-5.2": {
      "name":  "GLM 5.2 (the HPC centre)",
      "reasoning": true,
      "tool_call": true,
      "temperature": true,
      "limit": { "context": 131072, "output": 32768 },
      "options": {
        "temperature": 1.0,
        "top_p": 0.95,
        "max_tokens": 32768,
        "chat_template_kwargs": {
          "enable_thinking": true,
          "reasoning_effort": "max"
        }
      }
    }
  }
}
```

Plus the shell env must have `NODE_EXTRA_CA_CERTS=$HOME/.config/llm-gateway/tls.crt`
set so Bun's TLS stack trusts the self-signed cert (GOTCHAS #28).
