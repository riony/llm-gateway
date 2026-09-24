# Client Applications for the llm-gateway

**Purpose:** Help users pick a local application to connect to the the HPC centre LLM
Gateway (`https://<gateway-host>:8443`) for chat, image generation, and video
generation demos.

The gateway speaks both the OpenAI API (`/v1/chat/completions`,
`/v1/completions`, `/v1/models`) and the Anthropic API (`/v1/messages`), and
uses a **self-signed TLS certificate**. Users receive a bearer token
(`lgw_…`) and a certificate file (`tls.crt`) from their project admin.

> **Quick TLS tip (applies to all tools below):**
> The simplest way to handle the self-signed cert is to set these
> environment variables *before* launching any tool:
> ```bash
> export SSL_CERT_FILE=~/.config/llm-gateway/tls.crt
> export REQUESTS_CA_BUNDLE=~/.config/llm-gateway/tls.crt
> export NODE_EXTRA_CA_CERTS=~/.config/llm-gateway/tls.crt   # Node.js tools
> export NODE_TLS_REJECT_UNAUTHORIZED=0                       # Node.js fallback
> ```
> See the per-tool notes for which variables each app honors.

---

## Quick Comparison Table

| Tool | Category | Custom Base URL | Self-Signed TLS | Image Gen | Video Gen | Install | Setup Difficulty | Maintained |
|------|----------|:-:|:-:|:-:|:-:|----------|:-:|:-:|
| **[Open WebUI](#1-an internal client)** | Chat UI | ✅ | ✅ (CA bundle / env) | ✅ (DALL·E, A1111, ComfyUI) | ❌ | Docker / pip | Beginner | ✅ Very active |
| **[LibreChat](#2-librechat)** | Chat UI | ✅ | ⚠️ (Node env workaround) | ❌ | ❌ | Docker | Intermediate | ✅ Very active |
| **[LobeChat](#3-lobechat)** | Chat UI | ✅ | ⚠️ (Node env workaround) | ✅ (DALL·E via OpenAI) | ❌ | Docker / Vercel | Beginner | ✅ Very active |
| **[NextChat](#4-nextchat-chatgpt-next-web)** | Chat UI | ✅ | ⚠️ (Node env workaround) | ❌ | ❌ | Docker / Vercel | Beginner | ✅ Active |
| **[Jan](#5-jan)** | Desktop Chat | ✅ | ⚠️ (Electron / OS cert store) | ❌ | ❌ | Desktop installer | Beginner | ✅ Active |
| **[big-AGI](#6-big-agi)** | Chat UI | ✅ | ⚠️ (Browser / OS cert store) | ❌ | ❌ | Vercel / self-host | Beginner | ✅ Active |
| **[AnythingLLM](#7-anythingllm)** | Chat + RAG | ✅ | ⚠️ (Docker env workaround) | ❌ | ❌ | Docker / Desktop | Intermediate | ✅ Active |
| **[ComfyUI](#8-comfyui)** | Image/Video Workbench | ✅ (via custom nodes) | ⚠️ (Python env / code patch) | ✅ (native) | ✅ (AnimateDiff, Wan, etc.) | Git / Docker / pip | Advanced | ✅ Very active |
| **[ComfyUI-AI-CustomURL](#9-comfyui-ai-customurl)** | ComfyUI Plugin | ✅ (designed for it) | ⚠️ (Python env) | ✅ | ✅ | ComfyUI Manager | Intermediate | ✅ Active |
| **[AUTOMATIC1111](#10-automatic1111)** | Image Gen UI | ❌ (local inference only) | N/A | ✅ (native) | ⚠️ (Extensions) | Git / Webui script | Intermediate | ⚠️ Maintenance mode |
| **[Fooocus](#11-fooocus)** | Image Gen UI | ❌ (local inference only) | N/A | ✅ (native) | ❌ | Git / standalone | Beginner | ⚠️ Low activity |
| **[Pinokio](#12-pinokio)** | AI App Browser | ✅ (via installed apps) | ⚠️ (depends on app) | ✅ (via apps) | ✅ (via apps) | Desktop installer | Beginner | ✅ Active |
| **[Stability Matrix](#13-stability-matrix)** | AI App Manager | ❌ (manages local apps) | N/A | ✅ (via managed apps) | ✅ (via ComfyUI) | Desktop installer | Beginner | ✅ Active |

**Legend:** ✅ = supported / actively maintained · ⚠️ = partial or requires workaround · ❌ = not supported

---

## Category 1 — Chat UIs

### 1. Open WebUI

| Field | Value |
|-------|-------|
| **GitHub** | https://github.com/an internal client/an internal client |
| **Install** | `docker run -d -p 3000:8080 -v an internal client:/app/backend/data --name an internal client ghcr.io/an internal client/an internal client:main` |
| **Custom Base URL** | ✅ Yes — set via env `OPENAI_API_BASE_URLS` or Admin Panel → Settings → Connections |
| **Self-Signed TLS** | ✅ Yes — mount `tls.crt` into container, set `REQUESTS_CA_BUNDLE` / `SSL_CERT_FILE`; or `REQUESTS_VERIFY=False` for dev |
| **Image Generation** | ✅ Yes — supports OpenAI DALL·E, AUTOMATIC1111, and ComfyUI as image backends |
| **Video Generation** | ❌ No |
| **Maintained** | ✅ Very active (90k+ stars, daily commits) |
| **Setup Difficulty** | Beginner |

**Quick start with the gateway:**
```bash
docker run -d -p 3000:8080 \
  -e OPENAI_API_BASE_URLS="https://<gateway-host>:8443/v1" \
  -e OPENAI_API_KEYS="lgw_your_token_here" \
  -e REQUESTS_CA_BUNDLE=/certs/tls.crt \
  -v ~/.config/llm-gateway/tls.crt:/certs/tls.crt:ro \
  -v an internal client:/app/backend/data \
  --name an internal client \
  ghcr.io/an internal client/an internal client:main
```
Then open `http://localhost:3000`. The gateway models appear in the model
dropdown. Image generation can be configured in Admin Panel → Settings →
Images.

**TLS notes:** Open WebUI is the best-documented tool for self-signed certs.
The official docs have a [Custom CA Store
guide](https://docs.openwebui.com/troubleshooting/custom-ca/). For
quick-and-dirty dev, `REQUESTS_VERIFY=False` disables verification entirely
(not recommended for production).

---

### 2. LibreChat

| Field | Value |
|-------|-------|
| **GitHub** | https://github.com/danny-avila/LibreChat |
| **Install** | Docker Compose (clone repo, `docker compose up -d`) |
| **Custom Base URL** | ✅ Yes — via `librechat.yaml` custom endpoint with `baseURL` field |
| **Self-Signed TLS** | ⚠️ Workaround — set `NODE_TLS_REJECT_UNAUTHORIZED=0` in `.env` or Docker env |
| **Image Generation** | ❌ No (chat-only) |
| **Video Generation** | ❌ No |
| **Maintained** | ✅ Very active (25k+ stars) |
| **Setup Difficulty** | Intermediate |

**Quick start with the gateway:**

Create `librechat.yaml` in the project root:
```yaml
endpoints:
  custom:
    - name: "llm-gateway"
      apiKey: "lgw_your_token_here"
      baseURL: "https://<gateway-host>:8443/v1"
      models:
        default: ["glm-5.2", "qwen3.5-9b", "qwen3.5-27b", "gemma-4-31b"]
      titleConvo: false
```

In `.env`, add:
```
NODE_TLS_REJECT_UNAUTHORIZED=0
```

Then `docker compose up -d` and open `http://localhost:3080`.

**TLS notes:** LibreChat is a Node.js app. It does not have a built-in setting
for custom CA certificates. The standard Node.js workaround
(`NODE_TLS_REJECT_UNAUTHORIZED=0`) works but disables TLS verification
globally. For a safer approach, mount the cert into the container and set
`NODE_EXTRA_CA_CERTS=/path/to/tls.crt`.

---

### 3. LobeChat

| Field | Value |
|-------|-------|
| **GitHub** | https://github.com/lobehub/lobe-chat |
| **Install** | Docker / Vercel one-click deploy |
| **Custom Base URL** | ✅ Yes — env `OPENAI_PROXY_URL` or in-app Settings → Language Model → OpenAI |
| **Self-Signed TLS** | ⚠️ Workaround — `NODE_TLS_REJECT_UNAUTHORIZED=0` (Docker) or browser cert trust |
| **Image Generation** | ✅ Yes — supports DALL·E 3 text-to-image in chat (via OpenAI API) |
| **Video Generation** | ❌ No |
| **Maintained** | ✅ Very active (60k+ stars) |
| **Setup Difficulty** | Beginner |

**Quick start with the gateway:**
```bash
docker run -d -p 3210:3210 \
  -e OPENAI_PROXY_URL="https://<gateway-host>:8443/v1" \
  -e OPENAI_API_KEY="lgw_your_token_here" \
  -e NODE_TLS_REJECT_UNAUTHORIZED=0 \
  -e ACCESS_CODE="demo-access-code" \
  --name lobechat \
  lobehub/lobe-chat
```
Open `http://localhost:3210`. Enter the access code, then select a model from
the dropdown (or type a custom model name in Settings).

**TLS notes:** Same Node.js limitation as LibreChat. The
`NODE_TLS_REJECT_UNAUTHORIZED=0` approach works in Docker. LobeChat also has
a client-side mode (Vercel deploy) where the browser makes the API call
directly — in that case, the user must add `tls.crt` to their OS trust store.

---

### 4. NextChat (ChatGPT-Next-Web)

| Field | Value |
|-------|-------|
| **GitHub** | https://github.com/ChatGPTNextWeb/NextChat |
| **Install** | Docker / Vercel one-click deploy |
| **Custom Base URL** | ✅ Yes — env `BASE_URL` or in-app Settings |
| **Self-Signed TLS** | ⚠️ Workaround — `NODE_TLS_REJECT_UNAUTHORIZED=0` (server mode) or OS cert store (client mode) |
| **Image Generation** | ❌ No |
| **Video Generation** | ❌ No |
| **Maintained** | ✅ Active (80k+ stars) |
| **Setup Difficulty** | Beginner |

**Quick start with the gateway:**
```bash
docker run -d -p 3000:3000 \
  -e BASE_URL="https://<gateway-host>:8443" \
  -e OPENAI_API_KEY="lgw_your_token_here" \
  -e NODE_TLS_REJECT_UNAUTHORIZED=0 \
  -e CUSTOM_MODELS="glm-5.2,qwen3.5-9b,qwen3.5-27b,gemma-4-31b" \
  --name nextchat \
  yidadaa/chatgpt-next-web
```

**Note:** NextChat prepends `/api/openai` to `BASE_URL` in some
configurations. If the gateway URL doesn't work directly, set
`BASE_URL="https://<gateway-host>:8443"` and adjust the path in Settings →
OpenAI Endpoint.

---

### 5. Jan

| Field | Value |
|-------|-------|
| **GitHub** | https://github.com/janhq/jan |
| **Install** | Desktop installer (macOS / Windows / Linux) |
| **Custom Base URL** | ✅ Yes — Settings → Model Providers → OpenAI-compatible → set Base URL |
| **Self-Signed TLS** | ⚠️ Electron app — depends on OS cert store; may need cert added to system trust store |
| **Image Generation** | ❌ No |
| **Video Generation** | ❌ No |
| **Maintained** | ✅ Active (30k+ stars) |
| **Setup Difficulty** | Beginner |

**Quick start with the gateway:**
1. Download and install Jan from https://jan.ai
2. Settings → Model Providers → Add OpenAI-compatible provider
3. Base URL: `https://<gateway-host>:8443/v1`
4. API Key: `lgw_your_token_here`
5. Add `tls.crt` to your OS certificate trust store (Keychain on macOS,
   `update-ca-certificates` on Linux, certmgr on Windows)

**TLS notes:** As a desktop Electron app, Jan uses the OS trust store. There
is no in-app setting to disable TLS verification. Users must install the
gateway's `tls.crt` at the OS level.

---

### 6. big-AGI

| Field | Value |
|-------|-------|
| **GitHub** | https://github.com/enricoros/big-AGI |
| **Install** | Vercel one-click / self-host (Next.js) |
| **Custom Base URL** | ✅ Yes — up to 5 custom OpenAI-compatible endpoints in Settings |
| **Self-Signed TLS** | ⚠️ Browser-based — requires OS cert trust store; or self-host with `NODE_TLS_REJECT_UNAUTHORIZED=0` |
| **Image Generation** | ❌ No |
| **Video Generation** | ❌ No |
| **Maintained** | ✅ Active (8k+ stars) |
| **Setup Difficulty** | Beginner |

**Quick start with the gateway:**
1. Deploy big-AGI on Vercel or run locally (`npm install && npm run dev`)
2. Settings → Models → Add Custom Endpoint
3. Set API Base URL: `https://<gateway-host>:8443/v1`
4. Set API Key: `lgw_your_token_here`
5. Add model names: `glm-5.2`, `qwen3.5-9b`, etc.

**TLS notes:** If using the Vercel-hosted version, the browser makes direct
calls — the user must trust `tls.crt` at the OS level. If self-hosting, set
`NODE_TLS_REJECT_UNAUTHORIZED=0` in the server environment.

---

### 7. AnythingLLM

| Field | Value |
|-------|-------|
| **GitHub** | https://github.com/Mintplex-Labs/anything-llm |
| **Install** | Docker / Desktop app (macOS / Windows / Linux) |
| **Custom Base URL** | ✅ Yes — Settings → AI Providers → Generic OpenAI → Base URL |
| **Self-Signed TLS** | ⚠️ Workaround — Docker: `NODE_TLS_REJECT_UNAUTHORIZED=0`; Desktop: OS cert store |
| **Image Generation** | ❌ No |
| **Video Generation** | ❌ No |
| **Maintained** | ✅ Active (40k+ stars) |
| **Setup Difficulty** | Intermediate |

**Quick start with the gateway:**
1. Settings → AI Providers → LLM Provider: **Generic OpenAI**
2. Base URL: `https://<gateway-host>:8443/v1`
3. API Key: `lgw_your_token_here`
4. Chat Model: `glm-5.2` (or other gateway model name)

**TLS notes:** The Reddit/issue tracker shows self-signed cert issues are a
known pain point. The Docker workaround
(`NODE_TLS_REJECT_UNAUTHORIZED=0`) is the most reliable approach. The Desktop
app uses Electron and requires OS-level cert trust.

---

## Category 2 — Image Generation UIs

### 8. ComfyUI

| Field | Value |
|-------|-------|
| **GitHub** | https://github.com/comfy-org/comfyui |
| **Install** | Git clone + `pip install -r requirements.txt` / Docker / standalone portable |
| **Custom Base URL** | ✅ Via custom nodes (e.g., ComfyUI-AI-CustomURL, comfyui-openai-api) |
| **Self-Signed TLS** | ⚠️ Python-based — set `SSL_CERT_FILE` / `REQUESTS_CA_BUNDLE` env vars, or patch `verify=False` in custom node code |
| **Image Generation** | ✅ Native (Stable Diffusion, Flux, etc.) — local inference |
| **Video Generation** | ✅ Via AnimateDiff, Wan 2.x, HunyuanVideo, Mochi workflows |
| **Maintained** | ✅ Very active (70k+ stars) |
| **Setup Difficulty** | Advanced |

**How it connects to the gateway:**

ComfyUI is primarily a **local inference** engine — it runs diffusion models
on your GPU. To use it as a *client* that calls the gateway's API, you need
custom nodes:

- **[ComfyUI-AI-CustomURL](https://github.com/bowtiedbluefin/ComfyUI-AI-CustomURL)** —
  Text, image, video, and speech generation via any OpenAI-compatible API.
  Set the base URL, API key, and model name in the node.
- **[comfyui-openai-api](https://github.com/hekmon/comfyui-openai-api)** —
  Chat completions and image generation via OpenAI-compatible endpoints.

**For image/video generation demos:**

If the gateway exposes image generation endpoints (e.g., DALL·E-compatible
`/v1/images/generations`), ComfyUI-AI-CustomURL can call them. If the gateway
only provides LLM chat, ComfyUI can still be used for **local** image/video
generation as a companion demo.

**TLS:** Set `SSL_CERT_FILE` and `REQUESTS_CA_BUNDLE` to `tls.crt` before
starting ComfyUI. If a custom node still fails, you may need to patch the
`requests` or `httpx` call in the node code to pass `verify="tls.crt"`.

---

### 9. ComfyUI-AI-CustomURL (Plugin)

| Field | Value |
|-------|-------|
| **GitHub** | https://github.com/bowtiedbluefin/ComfyUI-AI-CustomURL |
| **Install** | ComfyUI Manager → search "AI-CustomURL" → Install; or git clone into `custom_nodes/` |
| **Custom Base URL** | ✅ Designed for it — node has `base_url`, `api_key`, `model` fields |
| **Self-Signed TLS** | ⚠️ Python env vars (`SSL_CERT_FILE` / `REQUESTS_CA_BUNDLE`) |
| **Image Generation** | ✅ Yes — `ImageGeneration_AICustomURL` node |
| **Video Generation** | ✅ Yes — `VideoGeneration_AICustomURL` node |
| **Maintained** | ✅ Active (2025 commits) |
| **Setup Difficulty** | Intermediate |

This is the most direct way to use ComfyUI as a **client** for the gateway's
image and video generation endpoints. Configure the node with:
- **base_url:** `https://<gateway-host>:8443/v1`
- **api_key:** `lgw_your_token_here`
- **model:** (gateway model name)

---

### 10. AUTOMATIC1111 (Stable Diffusion WebUI)

| Field | Value |
|-------|-------|
| **GitHub** | https://github.com/AUTOMATIC1111/stable-diffusion-webui |
| **Install** | Git clone + `webui.sh` / `webui-user.bat` |
| **Custom Base URL** | ❌ No — A1111 is a local inference server, not an API client |
| **Self-Signed TLS** | N/A |
| **Image Generation** | ✅ Native (local GPU inference) |
| **Video Generation** | ⚠️ Via extensions (AnimateDiff, Deforum) |
| **Maintained** | ⚠️ Maintenance mode (community forks like Forge are more active) |
| **Setup Difficulty** | Intermediate |

**Relevance to the gateway:** AUTOMATIC1111 cannot call the gateway's API.
However, **Open WebUI can call A1111 as a backend** — if you run A1111 locally
with `--api`, Open WebUI can use it for image generation while using the
gateway for chat. This is a good combo for demos: gateway LLM + local A1111
images.

---

### 11. Fooocus

| Field | Value |
|-------|-------|
| **GitHub** | https://github.com/lllyasviel/Fooocus |
| **Install** | Git clone + `entry_with_update.bat` / `entry_with_update.sh` |
| **Custom Base URL** | ❌ No — Fooocus is a standalone local inference app |
| **Self-Signed TLS** | N/A |
| **Image Generation** | ✅ Native (local GPU inference, simplified UI) |
| **Video Generation** | ❌ No |
| **Maintained** | ⚠️ Low activity (last major update mid-2024) |
| **Setup Difficulty** | Beginner |

**Relevance to the gateway:** Fooocus cannot connect to the gateway. It is a
self-contained local image generator. Useful only if users want a simple local
image generation tool alongside the gateway for chat.

---

## Category 3 — Video Generation UIs

There is no standalone, general-purpose "video generation UI" that acts as an
API client for remote endpoints. Video generation in the open-source ecosystem
is done through:

| Approach | Tools | Connects to Gateway? |
|----------|-------|:--------------------:|
| **ComfyUI workflows** | AnimateDiff, Wan 2.x, HunyuanVideo, Mochi, CogVideoX | ✅ Via ComfyUI-AI-CustomURL (if gateway provides video API) / ⚠️ Local inference otherwise |
| **AUTOMATIC1111 extensions** | AnimateDiff, Deforum | ❌ Local only |
| **Pinokio-installed apps** | Various (depends on app) | ⚠️ Depends on app |
| **Cloud APIs** | Runway, Pika, etc. | ❌ Not self-hosted |

**Recommendation:** For video generation demos against the gateway, use
**ComfyUI + ComfyUI-AI-CustomURL**. If the gateway does not yet expose a video
generation endpoint, ComfyUI can still do local video generation (requires a
GPU with ≥12GB VRAM) as a companion demo.

---

## Category 4 — All-in-One AI Workbenches

### 12. Pinokio

| Field | Value |
|-------|-------|
| **GitHub** | https://github.com/pinokiocomputer/pinokio |
| **Website** | https://pinokio.computer |
| **Install** | Desktop installer (macOS / Windows / Linux) |
| **Custom Base URL** | ✅ Via installed apps (each app has its own config) |
| **Self-Signed TLS** | ⚠️ Depends on the individual app being used |
| **Image Generation** | ✅ Via installed apps (ComfyUI, Fooocus, A1111, etc.) |
| **Video Generation** | ✅ Via installed apps (ComfyUI workflows, etc.) |
| **Maintained** | ✅ Active |
| **Setup Difficulty** | Beginner |

**What it is:** Pinokio is an "AI browser" — a desktop app that one-click
installs and runs AI applications (ComfyUI, A1111, Fooocus, text-generation
WebUIs, etc.). It handles Python environments, model downloads, and
dependencies automatically.

**Relevance to the gateway:** Pinokio itself is not a chat client — it's an
app installer/runner. But it can install apps like ComfyUI that can then be
configured to call the gateway. It's the easiest way for non-technical users
to get ComfyUI running locally for image/video demos.

---

### 13. Stability Matrix

| Field | Value |
|-------|-------|
| **GitHub** | https://github.com/LykosAI/StabilityMatrix |
| **Website** | https://lykos.ai |
| **Install** | Desktop installer (macOS / Windows / Linux) |
| **Custom Base URL** | ❌ No — it manages local inference apps, not API clients |
| **Self-Signed TLS** | N/A |
| **Image Generation** | ✅ Via managed apps (ComfyUI, A1111, Fooocus, Forge) |
| **Video Generation** | ✅ Via managed ComfyUI |
| **Maintained** | ✅ Active |
| **Setup Difficulty** | Beginner |

**What it is:** Like Pinokio, Stability Matrix is a one-click package manager
for AI art tools. It installs and manages ComfyUI, A1111, Fooocus, and SD
Forge. It includes a built-in inference interface.

**Relevance to the gateway:** Stability Matrix is for local inference only.
It does not connect to the gateway. However, it's the easiest way to get
ComfyUI installed for users who then want to add the ComfyUI-AI-CustomURL
node to call the gateway.

---

## Recommendations by Use Case

### For LLM Chat Demos (quickest setup)

1. **Open WebUI** (Docker) — best overall: supports custom base URL, has
   documented self-signed cert handling, supports image generation backends.
   One `docker run` command to start.
2. **LobeChat** (Docker) — polished UI, supports DALL·E image generation in
   chat. Good if you want a modern look.
3. **NextChat** (Docker) — lightweight and fast. Good for minimal demos.

### For Image Generation Demos

1. **Open WebUI + AUTOMATIC1111** — Open WebUI handles chat via the gateway;
   A1111 handles image generation locally. Configure A1111 as the image
   backend in Open WebUI settings.
2. **ComfyUI + ComfyUI-AI-CustomURL** — if the gateway provides an image
   generation API, this node can call it directly.
3. **LobeChat** — if the gateway provides a DALL·E-compatible
   `/v1/images/generations` endpoint, LobeChat can use it in-chat.

### For Video Generation Demos

1. **ComfyUI** with video workflows (Wan 2.x, AnimateDiff, HunyuanVideo) —
   the only viable option for local video generation. Requires a GPU with
   ≥12GB VRAM. Use ComfyUI-AI-CustomURL if the gateway provides a video API.
2. **Pinokio** — easiest way to install ComfyUI and video workflow models
   for non-technical users.

### For Non-Technical Users (zero command line)

1. **Pinokio** — desktop app, one-click install of AI tools. No Docker or
   Python needed.
2. **Jan** — desktop chat app, simple settings UI for custom OpenAI endpoint.
3. **Stability Matrix** — desktop app for managing image/video generation
   tools.

---

## TLS Certificate Handling Summary

| Tool | Recommended TLS Approach |
|------|--------------------------|
| Open WebUI | Mount `tls.crt` into Docker container, set `REQUESTS_CA_BUNDLE=/certs/tls.crt` |
| LibreChat | `NODE_TLS_REJECT_UNAUTHORIZED=0` in `.env` (dev only); or `NODE_EXTRA_CA_CERTS` |
| LobeChat | `NODE_TLS_REJECT_UNAUTHORIZED=0` in Docker env (dev only) |
| NextChat | `NODE_TLS_REJECT_UNAUTHORIZED=0` in Docker env (dev only) |
| Jan | Add `tls.crt` to OS trust store (Keychain / update-ca-certificates / certmgr) |
| big-AGI | Add `tls.crt` to OS trust store (browser mode); or `NODE_TLS_REJECT_UNAUTHORIZED=0` (self-hosted) |
| AnythingLLM | `NODE_TLS_REJECT_UNAUTHORIZED=0` in Docker env; or OS cert store for Desktop |
| ComfyUI | `export SSL_CERT_FILE=tls.crt` and `export REQUESTS_CA_BUNDLE=tls.crt` before launch |
| Pinokio | Depends on installed app — each app has its own TLS handling |
| Stability Matrix | N/A (local inference only) |

> **Security note:** `NODE_TLS_REJECT_UNAUTHORIZED=0` disables TLS
> verification for *all* HTTPS connections made by the Node.js process, not
> just the gateway. This is acceptable for local demo/testing but should not
> be used in production. The preferred approach is always to install the
> gateway's `tls.crt` into the trust store.

---

## Appendix: Docker Quick-Start Commands

### Open WebUI (recommended for chat + image demos)
```bash
docker run -d -p 3000:8080 \
  -e OPENAI_API_BASE_URLS="https://<gateway-host>:8443/v1" \
  -e OPENAI_API_KEYS="lgw_your_token_here" \
  -e REQUESTS_CA_BUNDLE=/certs/tls.crt \
  -v ~/.config/llm-gateway/tls.crt:/certs/tls.crt:ro \
  -v an internal client:/app/backend/data \
  --name an internal client \
  ghcr.io/an internal client/an internal client:main
```

### LobeChat
```bash
docker run -d -p 3210:3210 \
  -e OPENAI_PROXY_URL="https://<gateway-host>:8443/v1" \
  -e OPENAI_API_KEY="lgw_your_token_here" \
  -e NODE_TLS_REJECT_UNAUTHORIZED=0 \
  -e ACCESS_CODE="demo-access-code" \
  --name lobechat \
  lobehub/lobe-chat
```

### NextChat
```bash
docker run -d -p 3000:3000 \
  -e BASE_URL="https://<gateway-host>:8443" \
  -e OPENAI_API_KEY="lgw_your_token_here" \
  -e NODE_TLS_REJECT_UNAUTHORIZED=0 \
  -e CUSTOM_MODELS="glm-5.2,qwen3.5-9b,qwen3.5-27b,gemma-4-31b" \
  --name nextchat \
  yidadaa/chatgpt-next-web
```

### ComfyUI (for image/video generation)
```bash
git clone https://github.com/comfy-org/comfyui
cd comfyui
pip install -r requirements.txt
export SSL_CERT_FILE=~/.config/llm-gateway/tls.crt
export REQUESTS_CA_BUNDLE=~/.config/llm-gateway/tls.crt
# Install ComfyUI-AI-CustomURL for gateway API access:
cd custom_nodes
git clone https://github.com/bowtiedbluefin/ComfyUI-AI-CustomURL
cd ..
python main.py
```
