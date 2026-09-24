# llm-gateway — Feature List & Testing Guide

## Implemented Features

### 1. OpenAI-Compatible LLM Inference ✅ TESTED
- `POST /v1/chat/completions` — streaming + non-streaming
- `POST /v1/completions` — legacy completions
- `POST /v1/responses` — OpenAI Responses API
- `GET /v1/models` — list available models
- Models: GLM-5.2 (753B FP8), Qwen3.5-9B/27B, Gemma-4-31B
- Backends: SGLang, vLLM
- PBS job lifecycle: cold start → ready → idle timeout

### 2. Anthropic-Compatible API ✅ TESTED
- `POST /v1/messages` — message creation
- `POST /v1/messages/count_tokens` — token counting

### 3. Three-Tier RBAC ✅ TESTED (65 unit tests + live)
- **Super admin** (owner of `gateway-admin` group): full access
- **Project owner** (lecturer): manage group users, issue admin/member tokens
- **Project admin** (TA): manage group members, cannot issue owner tokens
- **Member** (student): inference only
- Endpoints:
  - `POST /v1/admin/tokens` — issue tokens (delegation matrix enforced)
  - `DELETE /v1/admin/tokens/{prefix}` — revoke tokens
  - `GET /v1/admin/groups` — list groups (superadmin only)
  - `POST /v1/admin/groups` — create group (superadmin only)
  - `DELETE /v1/admin/groups/{group}` — delete group (superadmin only)
  - `GET /v1/admin/users` — list users in group
  - `DELETE /v1/admin/users/{prefix}` — remove user from group
- Security: forged tokens → 401, role escalation → 403, cross-group access → 403

### 4. Model Server Parameter Customization ✅ TESTED
- `GET /v1/admin/models` — list models with backend info
- `PUT /v1/admin/models/{model}/overrides` — set custom args (sanitized)
- `DELETE /v1/admin/models/{model}/overrides` — clear overrides
- Comment preservation in TOML files (regex-splice approach)
- Override status returns `applied: false` (worker wiring pending)

### 5. Performance Metrics Dashboard ✅ TESTED
- `GET /v1/admin/metrics` — per-model usage, per-user usage, worker stats, budget tracking
- `GET /v1/me/usage` — user's own usage (current calendar month)

### 6. Image Generation (ComfyUI) ✅ TESTED E2E
- `POST /v1/images/generations` — OpenAI-compatible
- Model: SDXL Base 1.0 (6.6B params, H200 GPU)
- Backend: ComfyUI 0.27.0 in Apptainer SIF (pytorch base)
- API bridge: OpenAI → ComfyUI workflow JSON → submit/poll/retrieve
- Returns base64 PNG images
- First boot: ~5 min (installs ComfyUI to shared storage cache)
- Subsequent boots: ~30s
- Generation: ~3-5s per image

### 7. Video Generation (ComfyUI) ⏳ TESTING
- `POST /v1/video/generations` — async submit, returns task_id
- `GET /v1/video/tasks/{task_id}?model=ltx-video` — poll for result
- Model: LTX-Video (2B params, text-to-video)
- Returns base64 video frames
- Weights downloading (job 32947)

### 8. HF Token System ✅ TESTED
- Gateway-wide token at `<gateway-checkout>/secrets/hf_token` (0600)
- Per-group tokens: `PUT/DELETE/GET /v1/admin/groups/{group}/hf-token`
- Token passed through: workers.py → worker_submit.sh → worker.pbs → backend scripts → Apptainer
- GET endpoint never returns token value (only whether configured)

### 9. Admin Console UI ✅ DEPLOYED
- 6-tab interface: Overview, Groups, Models, Metrics, Tokens, Workers
- Group CRUD modal, override editor, metrics dashboard
- Admin role in dropdown
- Dark theme, accessed at `/admin`

### 10. HA Failover ✅ IMPLEMENTED
- Primary (GATEWAY_HOST) + Standby (STANDBY_HOST)
- `_require_primary()` guard: 409 on standby for all write endpoints
- Failover loop monitors peer health
- SSH ControlMaster for cluster connectivity

### 11. Bug Fixes Applied ✅ VERIFIED
- Metrics crash (row_factory fix in usage.py)
- Stop worker security bypass (unknown jobid → 404 for non-superadmin)
- /v1/me/usage month-start cutoff
- Comment preservation in TOML editing
- Clear-override body group parameter
- HA sync foot-gun (write guard on standby)

---

## Web UI Testing Instructions

### Accessing the Admin Console

The admin console is served at `/admin` on the gateway:

```bash
# Primary (GATEWAY_HOST via Tailscale)
open https://<gateway-host>:8443/admin

# Or via campus network
open https://<gateway-host>:8443/admin

# Local dev (Docker container)
open http://127.0.0.1:8080/admin
```

**Login:** Enter your API token (e.g., `DEV_TOKEN_PLACEHOLDER` for dev).

### Testing Each Tab

#### 1. Overview Tab
- Verify gateway status (ok/degraded), version (0.3.1), SSH master (true)
- Check worker count matches cluster jobs
- Verify group count and model count

#### 2. Groups Tab
- **Superadmin only:** See all groups (gateway-admin, demo-lab)
- Click "Create Group" → enter name, PBS project, queue → submit
- Click "Delete" on a group → confirm (tokens must be revoked first)

#### 3. Models Tab
- See all models with backend info (SGLang/vLLM/ComfyUI)
- Click "Set Override" on a model → enter custom args → save
- Verify "applied: false" status (wiring pending)
- Click "Clear Override" → verify override removed
- Check TOML files preserve comments after edit

#### 4. Metrics Tab
- View per-model usage (requests, tokens, latency)
- View per-user usage
- View worker statistics (running, idle, failed)
- View budget tracking (monthly tokens used vs limit)

#### 5. Tokens Tab
- Issue new tokens with role selection (member/admin/owner)
- Verify delegation matrix: admin can't issue owner tokens (403)
- Revoke tokens by prefix
- View active tokens list

#### 6. Workers Tab
- View running workers (jobid, host, port, state, model)
- Stop workers (superadmin only)
- Verify unknown jobid returns 404 for non-superadmin

---

## API Testing Instructions

### Setup

```bash
# Set these variables
export GATEWAY="http://127.0.0.1:8080"  # or https://<gateway-host>:8443
export TOKEN="DEV_TOKEN_PLACEHOLDER"          # or your issued token
export CERT=""                           # path to TLS cert for prod, empty for dev

# Health check
curl -s $GATEWAY/health | python3 -m json.tool

# List models
curl -s $GATEWAY/v1/models -H "Authorization: Bearer $TOKEN" | python3 -m json.tool
```

### Test LLM Inference

```bash
# Chat completion (GLM-5.2)
curl -s -X POST $GATEWAY/v1/chat/completions \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "glm-5.2",
    "messages": [{"role": "user", "content": "Say hello in 5 languages"}],
    "max_tokens": 200
  }' | python3 -m json.tool

# Streaming
curl -s -X POST $GATEWAY/v1/chat/completions \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "glm-5.2",
    "messages": [{"role": "user", "content": "Write a haiku about HPC"}],
    "stream": true
  }'
```

### Test Image Generation

```bash
# Generate an image (SDXL) — first request cold-starts a ComfyUI worker (~5 min)
curl -s -X POST $GATEWAY/v1/images/generations \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "sdxl-base",
    "prompt": "a serene mountain lake at dawn, highly detailed digital art",
    "size": "1024x1024",
    "n": 1
  }' --max-time 600 | python3 -c "
import sys, json, base64
d = json.loads(sys.stdin.read())
if 'data' in d:
    img = base64.b64decode(d['data'][0]['b64_json'])
    with open('output.png', 'wb') as f:
        f.write(img)
    print(f'Saved {len(img)} bytes to output.png')
else:
    print('Error:', d.get('detail'))
"

# Subsequent requests are fast (~3-5 seconds)
```

### Test Video Generation

```bash
# Step 1: Submit video generation (async)
TASK=$(curl -s -X POST $GATEWAY/v1/video/generations \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ltx-video",
    "prompt": "ocean waves crashing on a beach at sunset",
    "width": 768,
    "height": 512,
    "num_frames": 97,
    "steps": 30
  }' --max-time 120 | python3 -c "import sys,json; print(json.loads(sys.stdin.read()).get('id',''))")

echo "Task ID: $TASK"

# Step 2: Poll for completion (video takes 2-10 minutes)
while true; do
  RESULT=$(curl -s "$GATEWAY/v1/video/tasks/$TASK?model=ltx-video" \
    -H "Authorization: Bearer $TOKEN" --max-time 60)
  STATUS=$(echo "$RESULT" | python3 -c "import sys,json; print(json.loads(sys.stdin.read()).get('status','done'))" 2>/dev/null)
  if [ "$STATUS" != "processing" ]; then
    echo "$RESULT" | python3 -c "
import sys, json, base64
d = json.loads(sys.stdin.read())
if 'data' in d:
    for i, item in enumerate(d['data']):
        data = base64.b64decode(item.get('b64_json', ''))
        with open(f'video_frame_{i}.png', 'wb') as f:
            f.write(data)
        print(f'Saved frame {i}: {len(data)} bytes')
else:
    print('Result:', json.dumps(d)[:200])
"
    break
  fi
  echo "Still processing..."
  sleep 10
done
```

### Test RBAC

```bash
# Issue a member token (as owner)
curl -s -X POST $GATEWAY/v1/admin/tokens \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "user": "student1",
    "group": "gateway-admin",
    "role": "member"
  }' | python3 -m json.tool

# Try admin action as member (should get 403)
curl -s -X POST $GATEWAY/v1/admin/tokens \
  -H "Authorization: Bearer <member_token>" \
  -H "Content-Type: application/json" \
  -d '{"user": "hack", "group": "gateway-admin", "role": "owner"}' \
  | python3 -m json.tool
# Expected: {"detail": "forbidden: role 'owner' not allowed"}
```

### Test Metrics

```bash
# Admin metrics (superadmin/owner only)
curl -s $GATEWAY/v1/admin/metrics \
  -H "Authorization: Bearer $TOKEN" | python3 -m json.tool

# Personal usage
curl -s $GATEWAY/v1/me/usage \
  -H "Authorization: Bearer $TOKEN" | python3 -m json.tool
```

### Test HF Token Management

```bash
# Set per-group HF token
curl -s -X PUT "$GATEWAY/v1/admin/groups/gateway-admin/hf-token" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"token": "hf_your_token_here"}' | python3 -m json.tool

# Check if token is configured (never returns token value)
curl -s "$GATEWAY/v1/admin/groups/gateway-admin/hf-token" \
  -H "Authorization: Bearer $TOKEN" | python3 -m json.tool

# Remove token
curl -s -X DELETE "$GATEWAY/v1/admin/groups/gateway-admin/hf-token" \
  -H "Authorization: Bearer $TOKEN" | python3 -m json.tool
```

---
## Deployment Instructions

### Primary Gateway (GATEWAY_HOST)

```bash
# From the workstation (has Tailscale access to GATEWAY_HOST)
cd <gateway-checkout>
tar czf - --exclude=__pycache__ --exclude='*.pyc' --exclude=.git \
    --exclude=logs --exclude=.venv --exclude=.venv_test --exclude=.pytest_cache --exclude=state \
    gateway/llm_gateway/ gateway/tests/ gateway/pyproject.toml \
    models/ groups/ pbs/ scripts/ docs/ \
    | ssh CLUSTER_USER@GATEWAY_IP "cd <gateway-checkout> && tar xzf -"

# Install dependencies and restart
ssh CLUSTER_USER@GATEWAY_IP 'bash -lc "
cd <gateway-checkout>/gateway
source .venv/bin/activate
pip install -e . -q
systemctl --user restart llm-gateway
systemctl --user status llm-gateway --no-pager
"'
```

### Standby Gateway (STANDBY_HOST)

```bash
# On the workstation directly
cd <gateway-checkout>
git pull  # or tar deploy
cd gateway && source .venv/bin/activate && pip install -e . -q
systemctl --user restart llm-gateway
systemctl --user status llm-gateway --no-pager
```

### Verify Deployment

```bash
# Check health
curl --cacert ~/.config/llm-gateway/tls.crt https://<gateway-host>:8443/health
# Expected: {"status":"ok","ssh_master":true,"version":"0.3.1"}

# Check models
curl --cacert ~/.config/llm-gateway/tls.crt \
  https://<gateway-host>:8443/v1/models \
  -H "Authorization: Bearer DEV_TOKEN_PLACEHOLDER"
# Should include: sdxl-base, ltx-video, glm-5.2, etc.
```

---

## Items Needing Testing

| Feature | Status | Test Method |
|---------|--------|-------------|
| LLM inference (GLM-5.2) | ✅ Verified | `curl POST /v1/chat/completions` |
| LLM inference (Qwen3.5) | ✅ Verified | Same as above with model=qwen3.5-9b |
| Image generation (SDXL) | ✅ Verified | `curl POST /v1/images/generations` |
| Video generation (LTX) | ⏳ Pending weights | Submit + poll via /v1/video/generations |
| RBAC (3-tier) | ✅ 65 tests + live | Issue/revoke tokens, test escalation |
| Metrics dashboard | ✅ Verified | `GET /v1/admin/metrics` |
| Admin console UI | ✅ Deployed | Open /admin in browser |
| HF token system | ✅ Verified | PUT/GET/DELETE /v1/admin/groups/{g}/hf-token |
| Model overrides | ✅ Verified | PUT/DELETE /v1/admin/models/{m}/overrides |
| HA failover | ⚠️ Needs live test | Stop primary, verify standby takes over |
| Comment preservation | ✅ Verified | Set+clear override, check TOML comments |
| Flux.1-schnell | ❌ Blocked | Need HF repo access (request at huggingface.co) |
| Override→worker wiring | ❌ Not implemented | Overrides return applied:false |
| Gradio demo | ✅ Script ready | `python scripts/demo_image_gen.py` |
| an internal agent integration | ⏳ Instructions above | Plugin or custom provider config |
