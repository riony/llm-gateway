# llm-gateway — User Guide

You need one thing: **a token from your group administrator**, like
`lgw_AbCdEfGhIjKl...`. That's your API key. No certificates, no VPN, no extra
software.

Anywhere a tool asks for an "OpenAI API key" and a "base URL", use your token
and `https://<gateway-host>:8443`.

---

## 1. Quick start

These are **terminal commands** — run them in a terminal app (Terminal on
macOS, GNOME Terminal / Konsole on Linux, or WSL on Windows). They use bash/zsh
syntax.

```bash
export GW_URL=https://<gateway-host>:8443
export GW_TOKEN=lgw_YOUR_TOKEN

curl -H "Authorization: Bearer $GW_TOKEN" \
     -H "Content-Type: application/json" \
     $GW_URL/v1/chat/completions \
     -d '{"model":"qwen3.6-35b-a3b-fp8",
          "messages":[{"role":"user","content":"Hello!"}],
          "max_tokens":200}'
```

If you get a reply, you're set up.

<details>
<summary>Windows PowerShell (no WSL)</summary>

```powershell
$env:GW_URL  = "https://<gateway-host>:8443"
$env:GW_TOKEN = "lgw_YOUR_TOKEN"

curl.exe -H "Authorization: Bearer $env:GW_TOKEN" `
  -H "Content-Type: application/json" `
  "$env:GW_URL/v1/chat/completions" `
  -d '{\"model\":\"qwen3.6-35b-a3b-fp8\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello!\"}],\"max_tokens\":200}'
```

Use `curl.exe`, not `curl` — PowerShell aliases `curl` to a different command.
</details>

Not working? `curl $GW_URL/health` needs no token and returns `200` if the
gateway is reachable at all — if that fails, it's your network, not your token.

---

## 2. Models

Your token may not have access to every model — list the ones you can actually
use:

```bash
curl -H "Authorization: Bearer $GW_TOKEN" $GW_URL/v1/models
```

Names are case-sensitive. **Larger models use more GPUs and take longer to
start.** Pick the smallest one that does your job — a 1-GPU model answers in
seconds, while a 16-GPU model may take 20+ minutes to boot if it isn't already
running.

### Chat models — 1 GPU

| Model | Context | Use for |
|-------|---------|---------|
| `qwen3.5-0.8b` / `qwen3.5-2b` / `qwen3.5-4b` | 256K | Fastest; simple Q&A, classification |
| `qwen3.5-9b` | 256K | Light general use |
| `qwen3.5-27b` · `qwen3.6-27b` · `qwen3.6-27b-fp8` | 256K | General purpose, good quality/speed balance |
| `qwen3.5-122b-a10b-fp8` | 256K | Strong reasoning on a single GPU (MoE) |
| **`qwen3.6-35b-a3b-fp8`** | 256K | Reasoning, coding, long documents — **sees images** |
| `qwen3-4b` · `qwen3-14b` · `qwen3-30b-a3b` · `qwen3-30b-a3b-fp8` | 32K | Previous-generation Qwen |
| `gemma-3-1b` · `gemma-3-4b` · `gemma-3-12b` · `gemma-3-27b` | 32K | Google Gemma; concise, good at summarising |
| `gemma-3-27b-fp8` | 64K | Gemma 27B with a longer window |
| `gemma-4-31b` | 32K | Newest Gemma |

Models ending `-vllm` (`qwen3-4b-vllm`, `gemma-3-12b-vllm`,
`qwen3.5-9b-vllm`, `qwen3-30b-a3b-fp8-vllm`, `glm-5.2-vllm`) are the same
weights on a different serving engine. Use the plain name unless told
otherwise — the `-vllm` builds sometimes have a shorter context window
(`glm-5.2-vllm` is 128K against `glm-5.2`'s 491K).

### Chat models — multi-GPU

| Model | GPUs | Context | Use for |
|-------|------|---------|---------|
| `qwen3.5-122b-a10b` | 2 | 256K | Full-precision version of the 122B |
| `deepseek-v4-flash-0731` | 4 | 512K | Strong coding and instruction-following |
| `deepseek-v4-flash` | 4 | 512K | Previous DeepSeek Flash release |
| `qwen3.5-397b-a17b-fp8` | 4 | 256K | Frontier Qwen, quantised |
| `glm-5.2` | 8 | 491K | Frontier general-purpose model |
| `qwen3.5-397b-a17b` | 8 | 256K | Frontier Qwen, full precision |
| **`kimi-k3`** | 16 | 790K | Largest model; agentic and long-context work — **sees images** |
| `deepseek-v4-pro` | 16 | 512K | Largest DeepSeek |

### Embeddings

| Model | GPUs | Context | Use for |
|-------|------|---------|---------|
| `qwen3-embedding-0.6b` | 1 | 8K | Vectors for RAG and semantic search (not a chat model) |

### Image and video generation

These use a different API (`/v1/images/generations`, `/v1/video/generations`),
not chat.

| Model | GPUs | Type |
|-------|------|------|
| `sdxl-base` · `flux2-dev` · `qwen-image` · `hidream-i1` | 1 | Text → image |
| `cosmos3-t2i` | 2 | Text → image |
| `hunyuanimage-3` | 8 | Text → image |
| `ltx-video` · `wan2.2` · `hunyuan-video-1.5` | 1 | Text → video |

### About images in chat

> **Most chat models cannot see images**, even though they will happily reply if
> you send one — answering from your text alone. That reads as a confident,
> completely wrong answer rather than an error.
>
> Confirmed working: **`qwen3.6-35b-a3b-fp8`** and **`kimi-k3`**.
> Confirmed *not* working: `gemma-3-12b`, `qwen3-4b`.
> For anything else, assume no and ask your administrator.

---

## 3. Python

```bash
pip install openai
```

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://<gateway-host>:8443/v1",
    api_key="lgw_YOUR_TOKEN",
)

r = client.chat.completions.create(
    model="qwen3.6-35b-a3b-fp8",
    messages=[{"role": "user", "content": "Explain backpropagation."}],
    max_tokens=500,
)
print(r.choices[0].message.content)
```

**Streaming** — add `stream=True`:

```python
for chunk in client.chat.completions.create(
        model="qwen3.6-35b-a3b-fp8",
        messages=[{"role": "user", "content": "Write a sort function."}],
        max_tokens=300, stream=True):
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")
```

**Images** (vision-capable models only — see section 2):

```python
r = client.chat.completions.create(
    model="qwen3.6-35b-a3b-fp8",
    messages=[{"role": "user", "content": [
        {"type": "text", "text": "What's in this image?"},
        {"type": "image_url",
         "image_url": {"url": "data:image/png;base64,<BASE64_HERE>"}},
    ]}],
    max_tokens=300,
)
```

**Embeddings**:

```python
r = client.embeddings.create(
    model="qwen3-embedding-0.6b",
    input="The quick brown fox jumps over the lazy dog.",
)
print(len(r.data[0].embedding))
```

The gateway also speaks the Anthropic API — `pip install anthropic`, then
`anthropic.Anthropic(base_url="https://<gateway-host>:8443",
api_key="lgw_YOUR_TOKEN")` and use `client.messages.create(...)`.

---

## 4. Chat apps

**Open WebUI** (browser, recommended):

```bash
docker run -d -p 3000:8080 \
  -e OPENAI_API_BASE_URLS="https://<gateway-host>:8443/v1" \
  -e OPENAI_API_KEYS="lgw_YOUR_TOKEN" \
  -v an internal client:/app/backend/data \
  --name an internal client ghcr.io/an internal client/an internal client:main
```

Open `http://localhost:3000`, create a local account (first user becomes admin),
and the models appear in the dropdown. Without Docker: `pip install an internal client`,
`an internal client serve`, then set the connection in Admin Panel → Settings →
Connections.

**Jan** (desktop): install from [jan.ai](https://jan.ai) → Settings → Model
Providers → Add OpenAI-compatible provider. Base URL
`https://<gateway-host>:8443/v1`, API key = your token, then add the
model names you want.

**LM Studio** is built for running models locally and its remote-endpoint
support is unreliable. Use Open WebUI or Jan instead.

---

## 5. Coding agents

**Claude Code:**

```bash
export ANTHROPIC_BASE_URL=https://<gateway-host>:8443
export ANTHROPIC_AUTH_TOKEN=lgw_YOUR_TOKEN
export API_TIMEOUT_MS=1500000

claude --model qwen3.6-35b-a3b-fp8 -p "explain this repo"
```

**OpenCode** — add to `~/.config/opencode/opencode.json`:

```json
{ "provider": { "default-group": {
    "npm": "@ai-sdk/openai-compatible",
    "name": "llm-gateway",
    "options": {
      "baseURL": "https://<gateway-host>:8443/v1",
      "apiKey": "lgw_YOUR_TOKEN"
    },
    "models": { "qwen3.6-35b-a3b-fp8": {
      "name": "Qwen3.6 35B (the HPC centre)",
      "limit": { "context": 262144, "output": 32768 }
    } }
} } }
```

Then `opencode run --model default-group/qwen3.6-35b-a3b-fp8 "<prompt>"`.

---

## 6. Check your usage

```bash
curl -H "Authorization: Bearer $GW_TOKEN" $GW_URL/v1/me/usage
```

Returns your token counts and request count for the current month.
`prompt_tokens` is everything you sent (including the whole conversation
history); `completion_tokens` is what the model generated.

Your group may or may not have a token budget — `budget_limit: 0` means
unlimited. Either way your administrator can see per-user usage. To use less:
pick a smaller model, lower `max_tokens`, and start a new conversation when you
change topic, since every earlier message is re-sent as input on each turn.

---

## 7. Troubleshooting

**401 Unauthorized** — wrong or revoked token. Use the full `lgw_...` string, as
`Authorization: Bearer lgw_...` (or `x-api-key: lgw_...` for Anthropic clients).

**403 Forbidden** — that endpoint is admin-only, or your token's group doesn't
have access to that model.

**404 Not Found** — wrong model name. Check `/v1/models`; names are
case-sensitive.

**Connection fails** — run `curl $GW_URL/health` (no token). If that fails it's
your network, not your token.

**The model describes an image wrongly** — you sent it to a model that can't see
images. See section 2.

**Empty reply** — your `max_tokens` was too small. Many of these models think
before answering, and that thinking consumes the budget. Raise `max_tokens`.

**Very slow first request** — the model wasn't running and had to start. Small
models take a minute or two; the largest can take 20+ minutes. Once warm it
stays fast.

**Garbled streaming** — your client isn't parsing SSE. Standard SDKs handle it.

---

## 8. Reference

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/health` | Health check (no token) |
| GET | `/v1/models` | List models you can use |
| POST | `/v1/chat/completions` | Chat (OpenAI) |
| POST | `/v1/completions` | Completions (OpenAI) |
| POST | `/v1/responses` | Responses (OpenAI) |
| POST | `/v1/messages` | Messages (Anthropic) |
| POST | `/v1/messages/count_tokens` | Token counting (Anthropic) |
| POST | `/v1/embeddings` | Embeddings |
| POST | `/v1/images/generations` | Text → image |
| POST | `/v1/video/generations` | Text → video |
| GET | `/v1/me/usage` | Your usage this month |

Base URL `https://<gateway-host>:8443` — append `/v1` for
OpenAI-style clients, use it bare for Anthropic-style ones.

---

[Group Administrator Guide](INSTRUCTOR_GUIDE.md)
