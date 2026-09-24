# Benchmark archive

Raw outputs from `scripts/bench_backend.py` runs. Filename convention:
`YYYY-MM-DD-<backend>-<config>.json`.

| File | Backend | KV dtype | Context cap | Notes |
|---|---|---|---|---|
| `2026-06-29-vllm-bf16kv-eager.json` | vLLM 0.23.0 | bf16 | 128K | `--enforce-eager` workaround (GOTCHAS #16). Phase-4 baseline. |
| `2026-06-29-sglang-bf16kv-128k.json` | SGLang 0.5.14 | bf16 | 128K | Phase-4 comparison run. |
| `2026-06-29-sglang-fp8kv-512k.json` | SGLang 0.5.14 | **fp8_e4m3** | **512K** | Production after long-context investigation. |

## Headline numbers (single-node 8×H200, TP=8, thinking disabled)

| Metric | vLLM eager | SGLang bf16 | SGLang fp8 (live) |
|---|---:|---:|---:|
| TTFT short prompt (p50) | 0.39 s | 0.095 s | **0.066 s** |
| Decode (single, long) | 5.4 tok/s | 80.9 tok/s | 76.0 tok/s |
| Aggregate (k=4 concurrent) | 22.7 tok/s | 245.6 tok/s | 239.4 tok/s |
| TTFT k=4 concurrent (p50) | 0.96 s | 0.41 s | **0.17 s** |
| `max_total_num_tokens` | n/a | 169K @ 0.85 | **541K @ 0.85** |
| Per-request context cap | 128K | 128K | **512K** |

## How to reproduce

```bash
export LLM_GATEWAY_TOKEN=<bearer>
export SSL_CERT_FILE=~/.config/llm-gateway/tls.crt
<gateway-checkout>/gateway/.venv/bin/python \
  <gateway-checkout>/scripts/bench_backend.py \
  --base-url https://<gateway-host>:8443 \
  --model glm-5.2 \
  --concurrent-k 4 \
  --out /tmp/<label>.json
```

The bench script disables thinking via `chat_template_kwargs.enable_thinking=False`
so decode-rate numbers aren't inflated by reasoning padding. Sets
`stream_options.include_usage=true` because SGLang otherwise omits usage
from streamed responses (GOTCHAS #24).
