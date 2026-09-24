# LLM gateway — user onboarding

Hand this section to each user when you issue them a bearer token.

---

## Reaching the gateway

The endpoint is available on two networks. Use whichever you can reach:

- **Tailscale**:  `https://<gateway-host>:8443/v1`
- **Campus LAN**: `https://<gateway-host>:8443/v1`

Both serve the same gateway. If you don't already use Tailscale, install it
from <https://tailscale.com/download> and ask the operator to invite your
device — you'll then be able to reach `GATEWAY_IP` from anywhere.

## Trust the self-signed certificate

The gateway uses a self-signed TLS cert valid for both IPs above. Save the
attached `tls.crt` (sent separately) somewhere stable, then point your client
at it. One env var, picked up by every standard HTTP client:

```bash
mkdir -p ~/.config/llm-gateway
mv tls.crt ~/.config/llm-gateway/tls.crt

# Python / requests / httpx / OpenAI SDK / curl:
export SSL_CERT_FILE=$HOME/.config/llm-gateway/tls.crt

# Node / OpenCode / Claude Code:
export NODE_EXTRA_CA_CERTS=$HOME/.config/llm-gateway/tls.crt
```

Add those exports to your `~/.bashrc` / `~/.zshrc` so they're set in every shell.

## Use it

The gateway speaks the OpenAI and Anthropic APIs natively.

```bash
# Sanity check (anonymous — health endpoint is unauthenticated)
curl https://<gateway-host>:8443/health

# List models
curl -H "Authorization: Bearer YOUR_TOKEN" \
     https://<gateway-host>:8443/v1/models

# Chat completion (OpenAI surface)
curl -H "Authorization: Bearer YOUR_TOKEN" \
     -H "Content-Type: application/json" \
     -X POST https://<gateway-host>:8443/v1/chat/completions \
     -d '{
       "model": "glm-5.2",
       "messages": [{"role": "user", "content": "Hello, world."}]
     }'

# Anthropic surface (Claude Code / Anthropic SDK)
curl -H "x-api-key: YOUR_TOKEN" \
     -H "Content-Type: application/json" \
     -X POST https://<gateway-host>:8443/v1/messages \
     -d '{
       "model": "glm-5.2",
       "max_tokens": 512,
       "messages": [{"role": "user", "content": "Hello, world."}]
     }'
```

### OpenAI Python SDK

```python
from openai import OpenAI
client = OpenAI(
    base_url="https://<gateway-host>:8443/v1",
    api_key="YOUR_TOKEN",
)
resp = client.chat.completions.create(
    model="glm-5.2",
    messages=[{"role": "user", "content": "Hello, world."}],
)
print(resp.choices[0].message.content)
```

(With `SSL_CERT_FILE` set, no extra config is needed — the SDK picks it up.)

### OpenCode

Add to `~/.config/opencode/opencode.json`:

```json
"default-group": {
  "name": "the HPC centre GLM gateway",
  "npm": "@ai-sdk/openai-compatible",
  "options": {
    "baseURL": "https://<gateway-host>:8443/v1",
    "apiKey":  "YOUR_TOKEN"
  },
  "models": {
    "glm-5.2": {
      "name": "GLM 5.2 (the HPC centre)",
      "limit": { "context": 524288, "output": 32768 }
    }
  }
}
```

Then use `opencode run --model default-group/glm-5.2 "<prompt>"`. The
`NODE_EXTRA_CA_CERTS` env var must be set in the shell that launches OpenCode.

### Claude Code

Claude Code talks to the gateway via the Anthropic-compatible `/v1/messages`
surface. Three patterns, pick whichever fits:

#### Quick try (current shell only)

```bash
ANTHROPIC_BASE_URL=https://<gateway-host>:8443 \
ANTHROPIC_AUTH_TOKEN=YOUR_TOKEN \
API_TIMEOUT_MS=1500000 \
claude --model glm-5.2 -p "say hello"
```

`API_TIMEOUT_MS=1500000` (25 min) covers worst-case cold boot;
`NODE_EXTRA_CA_CERTS` is already exported from earlier in this doc.

#### Coexistence pattern — standalone CLI with isolated state (recommended)

Lets your normal `claude` keep talking to Anthropic via your saved login,
and adds a separate `claude-gateway` command that routes to the gateway with
its OWN chat history (`~/.config/claude-gateway/`). The two profiles cannot
collide because `CLAUDE_CONFIG_DIR` isolates the entire state tree.

```bash
# 1. Alt config dir + (optional) seed with your existing permissions allowlist
mkdir -p ~/.config/claude-gateway && chmod 700 ~/.config/claude-gateway
python3 -c "
import json, pathlib
s = json.loads(pathlib.Path('$HOME/.claude/settings.json').read_text())
s.pop('model', None); s.pop('effortLevel', None)  # no-ops on GLM
pathlib.Path('$HOME/.config/claude-gateway/settings.json').write_text(json.dumps(s, indent=2)+'\n')
"
chmod 600 ~/.config/claude-gateway/settings.json

# 2. Stash the bearer token (mode 600) — wrapper reads this if env unset
printf '%s\n' "YOUR_TOKEN" > ~/.config/llm-gateway/client_token
chmod 600 ~/.config/llm-gateway/client_token

# 3. Wrapper script
cat > ~/.local/bin/claude-gateway <<'EOF'
#!/usr/bin/env bash
set -u
TOKEN_FILE="${HOME}/.config/llm-gateway/client_token"
LLMGW_TOKEN="${LLMGW_TOKEN:-}"
[ -z "${LLMGW_TOKEN}" ] && [ -r "${TOKEN_FILE}" ] && \
    LLMGW_TOKEN="$(tr -d '\r\n' < "${TOKEN_FILE}")"
[ -z "${LLMGW_TOKEN}" ] && { echo "claude-gateway: no token" >&2; exit 1; }
export CLAUDE_CONFIG_DIR="${HOME}/.config/claude-gateway"
export ANTHROPIC_BASE_URL="https://<gateway-host>:8443"
export ANTHROPIC_AUTH_TOKEN="${LLMGW_TOKEN}"
export API_TIMEOUT_MS=1500000
export NODE_EXTRA_CA_CERTS="${NODE_EXTRA_CA_CERTS:-${HOME}/.config/llm-gateway/tls.crt}"
exec "$(command -v claude)" --model glm-5.2 "$@"
EOF
chmod +x ~/.local/bin/claude-gateway
```

Then `claude-gateway` invokes the gateway; bare `claude` keeps using Anthropic.

#### VS Code extension

The extension reads from `internal notes` (default profile). Pointing it at the
gateway would override your normal Anthropic login. If you want both, use the
VS Code "Profiles" feature: create a separate VS Code profile, then in that
profile's `User/settings.json` add `claudeCode.environmentVariables` with the
same three env vars (`ANTHROPIC_BASE_URL`, `ANTHROPIC_AUTH_TOKEN`,
`API_TIMEOUT_MS`). Switching VS Code profiles switches Claude Code's backend.

(The extension does NOT honor `CLAUDE_CONFIG_DIR` for state isolation the way
the standalone CLI does — chat history would still live in `internal notes`.)

#### Limitations when routed at the gateway

Several Claude Code features depend on a `claude.ai` identity, not a bearer
token to a third-party endpoint. While `ANTHROPIC_AUTH_TOKEN` is set:

- **Remote Control, voice dictation, Slack / web / mobile push**: unavailable.
  These pair the live session with your `claude.ai` account on Anthropic's
  servers, which the gateway cannot do.
- **Effort slider** (`effortLevel: xhigh/max/…`): no-op. GLM-5.2 has its own
  server-side `reasoning_effort=max` default set in the model TOML; Claude
  Code's per-request thinking params don't translate.
- **Prompt caching `cache_control` directives**: silently ignored by the
  SGLang `/v1/messages` adapter. The model still runs; you just don't get
  Anthropic's prompt-cache discount.
- **Fable / Opus aliases, opusplan, 1M-context [1m] suffix**: don't apply —
  the gateway only knows `glm-5.2`.
- **`/usage` bars**: misleading. They count against Anthropic plan limits
  that don't govern this gateway.

Things that DO work: ordinary chat, streaming, tool use (Read/Bash/Edit/etc.
through the `glm47` parser), MCP servers, hooks, agents, file references.

## Models available

- `glm-5.2` — GLM 5.2 (753B FP8, served by SGLang on 8× H200; reasoning + tool calling enabled)
- `glm-5.2-vllm` — same weights, vLLM backend (fallback / regression baseline; ~15× slower than the SGLang default)

## What to expect

- **First request after idle**: ~3–10 minutes cold-start while a worker boots
  on the the HPC centre cluster. Streaming clients see `: loading model, Ns elapsed`
  keepalive comments during the wait — that's normal.
- **Warm requests**: low-latency (~100 ms TTFT, ~80 tok/s decode).
- **Idle timeout**: workers self-shut after 20 minutes with no traffic. Next
  request triggers a fresh cold start. Plan accordingly for batch jobs.

## Limits

- Max context: **524,288 tokens (512 K)**. Max output per request: 32,768
  tokens. (Was 128K pre-FP8-KV; see GOTCHAS #32.)
- One worker at a time per model. Multiple concurrent requests share that
  worker (~175–240 tok/s aggregate at k=4 concurrent, single-stream ~66–76
  tok/s decode; see `docs/benchmarks/`).

## Reporting issues

Ping the operator with:
- the bearer token *prefix* (first 12 chars, `lgw_…`) — not the whole token
- the request body
- the response status + body
- the approximate UTC time of the request
