# llm-gateway — Pre-Production Specification

**Document Status:** Living document — updated as features are designed and implemented.  
**Last Updated:** 2025-07-09  
**Author:** the operator (main application owner/developer)  
**Target:** Test production deployment for the university university classes

---

## Table of Contents

1. [Project Context & Background](#1-project-context--background)
2. [Current System Architecture Summary](#2-current-system-architecture-summary)
3. [Feature 1: Two-Layer Administrative RBAC](#3-feature-1-two-layer-administrative-rbac)
4. [Feature 2: Model Server Parameter Customization](#4-feature-2-model-server-parameter-customization)
5. [Feature 3: Multimedia & Plugin Support](#5-feature-3-multimedia--plugin-support)
6. [Feature 4: Performance Metrics Dashboard](#6-feature-4-performance-metrics-dashboard)
7. [Feature 5: Documentation Guides](#7-feature-5-documentation-guides)
8. [Implementation Roadmap](#8-implementation-roadmap)
9. [Open Questions & Decisions](#9-open-questions--decisions)
10. [Changelog](#10-changelog)

---

## 1. Project Context & Background

### 1.1 What Is This System?

The the HPC centre on-demand LLM Gateway transforms the the HPC centre GPU cluster (25 nodes × 8 NVIDIA H200 GPUs) into an on-demand, OpenAI/Anthropic-compatible inference service. Models are not pinned to GPUs 24/7 — instead, an always-on lightweight gateway submits a PBS batch job the moment a request arrives for a cold model, streams keepalive while it boots, proxies traffic while warm, and lets the job exit after an idle window so GPUs return to the batch pool.

### 1.2 Key Facts

- **Flagship model:** GLM-5.2 (753B FP8 MoE, 39B active, 8×H200, 512K context via FP8 KV cache) on SGLang
- **Other models:** gemma-4-31b (multimodal image-text), qwen3.5-9b/27b
- **Cluster scheduler:** PBS/Torque
- **API surfaces:** OpenAI (`/v1/chat/completions`, etc.) and Anthropic (`/v1/messages`) — both native
- **Repo location:** `<gateway-checkout>/`
- **Codebase size:** ~3,400 lines gateway Python + ~3,000 lines PBS/shell + ~3,400 lines docs

### 1.3 Target Deployment Context

The gateway will serve the university university classes. The user hierarchy is:

- **Super admin (operator):** Main application owner and developer. Manages all project groups, assigns owners, oversees the entire system.
- **Project group owners (lecturers):** Faculty members who pay for GPU time via their PBS project codes. Each lecturer manages their own class or research group — issuing student tokens, configuring models, setting walltimes, monitoring usage.
- **End users (students/researchers):** Connect their own front-end applications (Open WebUI, Claude Code, OpenCode, curl, etc.) to the gateway using tokens issued by their lecturer.

### 1.4 Demo Status

The demo has been well-received. The following features must be added before test production deployment.

---

## 2. Current System Architecture Summary

### 2.1 Request Lifecycle (Abbreviated)

```
client (Claude Code / OpenCode / Open WebUI / curl)
   │  HTTPS + bearer token
   ▼
gateway (FastAPI/uvicorn)  ──────────────────── /admin console, gateway-admin CLI
   │  ① auth → resolve tenant (user/group/role)
   │  ② extract model → ModelSpec; is a worker ready?
   │
   │  ONE multiplexed SSH ControlMaster connection ↓
   ▼
cluster head node (sshd)  ── qsub / qstat / qdel
   │                              │
   │   reads registry via ssh-cat │  submits worker.pbs / worker_multi.pbs
   ▼                              ▼
shared registry on shared storage  ◄── worker writes {host, port, state, group, idle,
 <jobid>[__served].json      walltime}; boots SGLang/vLLM in Apptainer on H200s
   │
   ▼
gateway opens `ssh -O forward -L localport:computenode:vllmport`
   → proxies HTTP/SSE over that one SSH connection, streaming token-by-token
```

### 2.2 Module Map (Verified Against Source)

| Module | Lines | Role |
|---|---|---|
| `main.py` | 316 | FastAPI app; routes for OpenAI + Anthropic APIs, `/v1/models`, `/v1/workers` (+DELETE), `/health`; IP-allowlist middleware; lifespan wiring for SSH master, replacement loop, failover loop; `_handle` request pipeline (auth → model lookup → group resolution → fast-path or cold-boot) |
| `workers.py` | 846 | `WorkerRegistry`: registry read/cache via ssh-cat; `find_ready`; `ensure_ready`/`ensure_ready_iter` (blocking vs streaming boot); `_submit` (runs worker_submit.sh with group project/queue/idle/walltime/placement); dynamic `-L` forward open/cancel with draining; cross-gateway submit markers; pre-walltime replacement loop; stale-registry reaper; `stop_worker` |
| `config.py` | 477 | `ModelSpec`, `GroupSpec`, `GatewayConfig` dataclasses; TOML loaders for models/groups; `allowed_queues` walltime ceilings; `update_group_serving` (rewrites TOML `[serving]` + hot-reload); walltime parsing; failover config |
| `webadmin.py` | 413 | Browser admin console at `/admin` (self-contained HTML/JS) + JSON API: `/v1/admin/overview`, token issue/revoke, `/v1/admin/serving`. RBAC: admin-group owner = superadmin; other owners scoped; members 403 |
| `usage.py` | 256 | `UsageDB` (SQLite WAL): one row per request (user/group/model, prompt/completion/cached tokens, latency, status); `report()` rollups; `monthly_total()`. `UsageScanner`: tees response stream, extracts token counts from OpenAI JSON, OpenAI SSE, or Anthropic typed-event streams (bounded head+tail buffers) |
| `tokens.py` | 248 | `TokenStore`: per-user bearer tokens (`lgw_…`), stored as SHA-256 hash + prefix; group + role + per-token `allowed_models` allow-list (empty = unrestricted) fields; atomic writes; `(mtime,inode,size)` fingerprint for hot-reload. `TokenRecord` dataclass with `is_active()` |
| `admin.py` | 246 | `gateway-admin` CLI: issue/revoke/list/show tokens, usage reports (--since, --group, --user, --by, --merge), purge-revoked |
| `ssh.py` | 192 | `SSHMaster`: async ControlMaster wrapper — start/check/stop, `exec_remote`, `open_forward`/`cancel_forward`; `ensure_alive()` self-heals dropped master; handles OpenSSH-8 daemonize and stale-socket gotchas |
| `proxy.py` | 179 | `proxy_passthrough` (warm fast path) and `proxy_with_coldstart_sse` (keepalive during boot → real stream); httpx streaming end-to-end; feeds `UsageScanner`; never buffers full response |
| `failover.py` | 116 | HA standby loop: polls peer `/health`; self-promotes after peer down N seconds; auto-demotes on return; writes role file; reloads groups while passive |
| `auth.py` | 86 | `verify_request_ctx` → `AuthCtx(user, group, role, token_prefix, label)`; checks hashed store then dev plaintext; accepts `Authorization: *** and `x-api-key` |

### 2.3 Current RBAC Implementation (Verified)

The codebase already has a partial two-layer RBAC:

**`auth.py`** — `AuthCtx` is a frozen dataclass with fields: `user`, `group` (default `"gateway-admin"`), `role` (values: `member`, `owner`, `anonymous`, `dev`), `token_prefix`, `label`.

**`tokens.py`** — `TokenRecord` has `group` (default `"gateway-admin"`) and `role` (values: `member`, `owner`). The `issue()` method accepts `group` and `role` parameters.

**`webadmin.py`** — `_require_admin()` returns `(ctx, is_superadmin)` where `is_superadmin = True` if:
- `ctx.role == "dev"` (inline plaintext token), OR
- `ctx.role == "owner" AND ctx.group == cfg.default_group` (normally `"gateway-admin"`)

Non-superadmin owners are scoped: `overview` filters tokens and groups by `ctx.group`; `issue_token` forces `group = ctx.group` for non-superadmins; `revoke_token` verifies all matching tokens belong to `ctx.group`.

**What's already working:**
- Owner of `gateway-admin` group = superadmin (sees everything)
- Owner of any other group = scoped (sees only their group)
- Token issuance forces group for non-superadmins
- Token revocation checks group ownership
- Serving config edit checks group ownership
- Members get 403 on all admin endpoints

**What's missing (for production):**
- No group management API (create/edit/delete groups via the console)
- No owner/admin self-service user listing endpoint (`GET /v1/admin/users`)
- No end-user self-service usage endpoint (`GET /v1/me/usage`)
- Worker endpoints (`GET /v1/workers`, `DELETE /v1/workers/{jobid}`) use `verify_request()` (v1 log-string wrapper) — **no role check or group scoping** (any authenticated user can see/kill any worker)
- `/v1/models` returns all models, not filtered by group's serving.models
- No `admin` role (project admin/TA) for delegation — currently only `member` and `owner`
- Token issuance only allows `member` and `owner` roles (no `admin` role for TA delegation)

### 2.4 Configuration Model (Verified Schemas)

#### Model TOML (`models/*.toml`)

```toml
[model]
name = "glm-5.2"
display_name = "GLM 5.2 FP8 (default — SGLang backend)"
hf_repo = "zai-org/GLM-5.2-FP8"
parameters_b = 753
dtype = "fp8"
weights_dir = "/MODEL_STORE/llm-models/glm-5.2-fp8"

[backend]
name = "sglang"                    # or "vllm"
min_version = "v0.5.14"
container = "/usr/local/containers/sglang.sif"
container_home = "/SHARED_STORAGE/.../sglang.sif"

[pbs]
project = "PBS_PROJECT"
queue = "SCHEDULER_QUEUE"
nodes = 1
gpus_per_node = 8
ncpus = 96
mem = "1000gb"
walltime = "12:00:00"

[backend_args]
tensor_parallel_size = 8
pipeline_parallel_size = 1
max_model_len = 524288
trust_remote_code = true
gpu_memory_utilization = 0.85
kv_cache_dtype = "fp8_e4m3"
enable_auto_tool_choice = true
tool_call_parser = "glm47"
reasoning_parser = "glm45"
enable_thinking_default = true
reasoning_effort_default = "max"
enable_metrics = true

[gateway]
idle_timeout_minutes = 60
served_model_name = "glm-5.2"
```

#### Group TOML (`groups/*.toml`)

```toml
[group]
name = "gateway-admin"                # must match filename
pbs_project = "PBS_PROJECT"         # required — billing code
queue = "SCHEDULER_QUEUE"                   # SCHEDULER_QUEUE | SCHEDULER_QUEUE_DEDICATED (must be in allowed_queues)
max_monthly_tokens = 0             # 0 = unlimited

[cluster]
ssh_user = "CLUSTER_USER"
ssh_key = ""                       # "" = gateway's default identity

[serving]
models = ["glm-5.2"]              # served names this group offers
perpetual = []                     # subset kept warm 24/7
idle_timeout_minutes = 60          # 0 = never idle out
walltime = ""                      # per-job override; "" = model TOML default
placement = "separate"             # "separate" (one job per model) | "cohost" (one job, shared GPU)
```

#### Gateway Config (`gateway/config.toml`)

```toml
[gateway]
bind_host = "127.0.0.1"
bind_port = 8080
cold_start_max_seconds = 1500
keepalive_interval_seconds = 5
upstream_request_timeout = 600     # httpx timeout per upstream request
# replacement_check_interval_seconds = 60
# replacement_lead_seconds = 900   # 15 min pre-walltime successor

[cluster]
user = "CLUSTER_USER"
host = "HEAD_NODE_IP"
ssh_port = 22
llm_gateway_home = "/home/CLUSTER_USER/llm-gateway"
registry_dir = "/home/CLUSTER_USER/llm-gateway/state/workers"
ssh_master_path = "/tmp/llm-gateway-master.sock"
ssh_persist = "yes"

[models]
dir = "models/"                    # relative to repo root

[groups]
dir = "groups/"
default = "gateway-admin"
# [groups.allowed_queues.SCHEDULER_QUEUE] max_walltime = "336:00:00"
# [groups.allowed_queues.SCHEDULER_QUEUE_DEDICATED] max_walltime = "2160:00:00"

[auth]
tokens = ["DEV_TOKEN_PLACEHOLDER"]      # dev plaintext tokens
tokens_file = "~/.config/llm-gateway/tokens.json"

[tls]
cert_file = "..."
key_file = "..."

[security]
allowlist_cidrs = ["10.0.0.0/8"]

[failover]
peer_health_url = "https://peer:8443/health"
promote_after_seconds = 90
demote_after_seconds = 120
check_interval_seconds = 10
```

### 2.5 Registry JSON Contract (Verified from workers.py)

Files on shared storage at `{registry_dir}/<jobid>[__served].json`:

```json
{
  "jobid": "27324.PBS_SERVER",
  "model": "glm-5.2",
  "served_model_name": "glm-5.2",
  "host": "COMPUTE_NODE_g06",
  "port": 30000,
  "state": "pending | ready | failed | stopped",
  "started_at": "2026-07-09T10:30:00+08:00",
  "last_activity": 1720512000,
  "idle_timeout_minutes": 60,
  "walltime_seconds": 43200,
  "group": "gateway-admin",
  "reg_file": "27324.json"
}
```

- Single-model: `<jobid>.json`
- Co-host: `<jobid>__<served_model_name>.json` (one per model in the allocation)
- Cache key in `WorkerRegistry._cache`: `"{jid_short}__{served_model_name}"`
- Submit marker: `{served_name}.submitting` (JSON with `gateway_id`, `started_at_epoch`, `expires_at_epoch`)

### 2.6 Resilience Mechanisms (Verified)

1. **Submit markers** (`workers.py`): `{served_name}.submitting` on shared shared storage FS prevents two gateways racing to boot the same model. TTL-based expiry (`cold_start_max_seconds + 60s`).
2. **Pre-walltime replacement loop** (`workers.py._maybe_submit_replacements`): polls every 60s; boots successor when remaining walltime < `replacement_lead_seconds` (default 900s = 15 min). Old forward goes to `_draining_forwards`; new traffic routes to successor.
3. **Stale-registry reaper** (`workers.py._reap_stale_registry`): lists alive PBS jobs via qstat; removes registry JSON for jobs PBS no longer knows about. Runs even on passive secondaries.
4. **Self-idle backstop** (in `worker.pbs`): worker monitors backend `/metrics`; exits after idle timeout. A dead gateway can never strand GPUs.
5. **HA failover** (`failover.py`): standby polls primary `/health`; promotes after `promote_after_seconds` (90s default); auto-demotes after `demote_after_seconds` (120s default) when peer returns.
6. **SSH master self-healing** (`ssh.py.ensure_alive`): re-checks and restarts the ControlMaster before every `exec_remote` and `open_forward` call.
7. State lives on shared storage — a restarted gateway re-discovers every running job on its first request.

---

## 3. Feature 1: Two-Layer Administrative RBAC

### 3.1 Context & Motivation

The gateway will serve multiple the university classes simultaneously. Each class is managed by a lecturer who pays for GPU time via their PBS project code. The current system has a working partial RBAC (see §2.3), but needs completion before production.

### 3.2 Requirements

**R1.1** The super admin (operator) must be able to view and manage all project groups and project group owners.

**R1.2** Project group owners (lecturers) must be able to manage their own group's:
- Worker jobs (view, stop)
- Wall time configuration
- Models being served
- Serving configuration (idle timeout, placement, perpetual)
- User management (issue/revoke tokens for their class/research group)

**R1.3** Project group owners must NOT be able to view or access:
- Other project owners' details
- Other groups' users, tokens, workers, or usage data
- Other groups' configuration

**R1.4** End users (students) must be able to:
- Use the API with their token
- View their own usage
- NOT access any admin endpoints

**R1.5** Role hierarchy: superadmin > owner > member. No further delegation (owners cannot create other owners; this may be revisited).

### 3.3 Role Hierarchy

```
Super Admin (role="owner", group="gateway-admin")
  │  The main application owner (operator)
  │  ── sees ALL groups, owners, users, workers, usage, config
  │  ── creates groups, assigns owners, overrides any config
  │  ── manages tokens for any group
  │  ── identified by: role="owner" AND group == cfg.default_group ("gateway-admin")
  │  ── also role="dev" (inline plaintext token) = super admin for convenience
  │
  └── Project Owner (role="owner", group="<their-group>")
       │  Lecturer / project group owner
       │  ── sees ONLY their group: users, workers, usage, serving config
       │  ── issues/revokes tokens for their group (forced group)
       │  ── can issue role=owner (co-owner), role=admin (TA), role=member (student)
       │  ── edits their [serving] block (models, idle, walltime, placement)
       │  ── CANNOT see other groups' users, usage, or config
       │
       └── Project Admin (role="admin", group="<their-group>")
            │  TA / teaching assistant
            │  ── same as owner EXCEPT cannot issue role=owner tokens
            │  ── can issue role=admin and role=member tokens
            │  ── can manage workers, view usage, edit serving config
            │  ── useful for delegating class management to TAs
            │
            └── Member (role="member", group="<their-group>")
                 │  Student / researcher (end user)
                 │  ── uses the API with their token
                 │  ── views their own usage only (GET /v1/me/usage)
                 │  ── no admin console access (or read-only own usage page)
                 │
                 └── (no further delegation)
```

**Role assignment rules:**
- `owner` of `gateway-admin` (default group) = Super Admin. Minted manually via CLI.
- `owner` of any other group = Project Owner. Minted by Super Admin via admin console or CLI.
- `admin` = Project Admin (TA). Minted by Super Admin or Project Owner.
- `member` = Student/end user. Minted by Super Admin, Project Owner, or Project Admin.

**Token issuance matrix:**

| Issuer role | Can issue `owner` | Can issue `admin` | Can issue `member` |
|---|---|---|---|
| Super Admin (owner of gateway-admin) | ✅ Any group | ✅ Any group | ✅ Any group |
| Project Owner (owner of their group) | ✅ Own group only | ✅ Own group only | ✅ Own group only |
| Project Admin (admin of their group) | ❌ | ✅ Own group only | ✅ Own group only |
| Member | ❌ | ❌ | ❌ |

### 3.4 Current Code → Required Changes (Verified Against Source)

#### 3.4.1 `auth.py` (86L → ~120L)

**Current state:** `AuthCtx` has `role` with values `member | owner | anonymous | dev`. No helper properties. `_require_admin()` in webadmin.py checks `role == "dev"` or `role == "owner" of default_group`.

**Changes:**
1. Add `"admin"` as a valid role value
2. Add helper properties to `AuthCtx`:
   ```python
   @property
   def is_superadmin(self) -> bool:
       # owner of default group OR dev token
       return self.role == "dev" or (self.role == "owner" and self.group == "gateway-admin")

   @property
   def is_owner_level(self) -> bool:
       # can manage the group (owner or admin of any group, or superadmin)
       return self.is_superadmin or self.role in ("owner", "admin")

   def can_manage_group(self, group: str, default_group: str = "gateway-admin") -> bool:
       if self.is_superadmin:
           return True
       if self.role in ("owner", "admin") and self.group == group:
           return True
       return False

   def can_issue_role(self, target_role: str) -> bool:
       """Whether this context can issue a token with the given role."""
       if self.is_superadmin:
           return True  # can issue any role
       if self.role == "owner":
           return target_role in ("owner", "admin", "member")  # owner can delegate
       if self.role == "admin":
           return target_role in ("admin", "member")  # admin cannot issue owner
       return False
   ```
3. Add authorization helper functions:
   ```python
   def require_superadmin(ctx: AuthCtx) -> None:
       if not ctx.is_superadmin:
           raise HTTPException(403, "Super admin access required")

   def require_owner(ctx: AuthCtx, group: str | None = None,
                     default_group: str = "gateway-admin") -> str:
       if not ctx.is_owner_level:
           raise HTTPException(403, "Owner or admin access required")
       if ctx.is_superadmin:
           return group or ctx.group
       if group is not None and group != ctx.group:
           raise HTTPException(403, "Not authorized for this group")
       return ctx.group
   ```

#### 3.4.2 `tokens.py` (248L → ~310L)

**Current state:** `TokenRecord` has `group` (default `"gateway-admin"`) and `role` (values `member | owner`). `issue()` accepts `group` and `role`. `list_all()` returns all records. No `list_by_group`, no `get_by_prefix`, no `revoke_scoped`.

**Changes:**
1. Accept `"admin"` as a valid role in `issue()` (alongside `member` and `owner`)
2. Add methods:
   ```python
   def list_by_group(self, group: str) -> list[TokenRecord]:
       """Return all active+revoked tokens for a specific group."""

   def get_by_prefix(self, prefix: str) -> TokenRecord | None:
       """Return token record by prefix (for ownership verification)."""

   def revoke_scoped(self, prefix: str, group: str) -> bool:
       """Revoke only if token belongs to the given group."""
   ```

#### 3.4.3 `config.py` (477L → ~560L)

**Current state:** `GroupSpec` is a frozen dataclass. `GatewayConfig` has `load_groups()` that scans `groups/*.toml`. `update_group_serving()` rewrites the `[serving]` section. No `create_group`, `update_group`, `delete_group`.

**Changes:**
1. Add to `GatewayConfig`:
   ```python
   def list_groups(self) -> list[GroupSpec]: ...
   def get_group(self, name: str) -> GroupSpec | None: ...
   def create_group(self, name, pbs_project, queue, ssh_user, ssh_key, ...) -> GroupSpec: ...
   def update_group(self, name: str, **kwargs) -> GroupSpec: ...
   def delete_group(self, name: str) -> bool: ...
   ```
2. `create_group` writes a new `groups/<name>.toml` with the standard structure
3. `update_group` rewrites `[group]` and `[cluster]` sections (not `[serving]` — that's owner-editable)
4. `delete_group` removes the TOML file (with safety check: no active workers)

#### 3.4.4 `usage.py` (256L → ~330L)

**Current state:** `UsageDB` has `record()`, `report(group=, user=, since_epoch=, by=)`, `monthly_total(group)`. The `report()` method already supports group filtering.

**Changes:** Add scoped query helpers:
```python
def get_group_usage(self, group: str, since_epoch: int = 0) -> dict: ...
def get_group_usage_by_model(self, group: str, since_epoch: int = 0) -> list[dict]: ...
def get_group_usage_by_user(self, group: str, since_epoch: int = 0) -> list[dict]: ...
def get_user_usage(self, user: str, group: str, since_epoch: int = 0) -> dict: ...
def get_all_groups_usage(self, since_epoch: int = 0) -> list[dict]: ...
```

#### 3.4.5 `webadmin.py` (413L → ~650L)

**Current state:** `_require_admin()` returns `(ctx, is_superadmin)` where superadmin = `role=="dev"` or `role=="owner" of default_group`. Endpoints: `GET /v1/admin/overview`, `POST /v1/admin/serving`, `POST /v1/admin/tokens`, `POST /v1/admin/tokens/revoke`. Token issuance allows `role` in `("member", "owner")`. The HTML/JS console has group budgets, serving policy editor, usage table, token table, and live workers.

**Changes:**
1. Update `_require_admin()` to accept `admin` role (project admins can access admin endpoints for their group)
2. Update `issue_token` endpoint:
   - Accept `role` in `("member", "admin", "owner")`
   - Use `ctx.can_issue_role(role)` to validate the issuer can mint that role
   - Continue forcing `group = ctx.group` for non-superadmins
3. Add group management endpoints (superadmin only):
   - `GET /v1/admin/groups` — list all groups with summary stats
   - `POST /v1/admin/groups` — create a new group
   - `GET /v1/admin/groups/{group}` — get group details
   - `PUT /v1/admin/groups/{group}` — update group config
   - `DELETE /v1/admin/groups/{group}` — delete group
4. Add owner/admin self-service endpoints (scoped to own group):
   - `GET /v1/admin/users` — list users/tokens in own group
   - `DELETE /v1/admin/users/{prefix}` — revoke token (verify own group)
5. Add end-user endpoint:
   - `GET /v1/me/usage` — own usage stats
6. Update console HTML/JS:
   - Super admin view: groups table, create/edit group, global token list
   - Owner/admin view: group dashboard, user management (with role dropdown showing owner/admin/member for owners; admin/member for admins), serving config, workers
   - Role detection on login via `viewer.role` and `viewer.superadmin` in overview response

#### 3.4.6 `main.py` (316L → ~380L)

**Current state:** `GET /v1/workers` uses `verify_request()` (v1 log-string, no role check). `DELETE /v1/workers/{jobid}` also uses `verify_request()`. `/v1/models` returns all models.

**Changes:**
1. Add group scoping to `GET /v1/workers` — filter by `ctx.group` for owners, all for superadmin
2. Add group ownership verification to `DELETE /v1/workers/{jobid}` — check worker's group matches caller's group
3. Filter `/v1/models` by group's `serving.models` (only show models the group can serve)
4. Add `GET /v1/me/usage` route
5. Use `verify_request_ctx()` (not `verify_request()`) everywhere for proper role info

#### 3.4.7 `admin.py` (246L → ~290L)

**Changes:**
1. Accept `--role admin` in `issue` subcommand (alongside `member` and `owner`)
2. Add `groups list` subcommand
3. Add `groups create --name --project --queue --ssh-user --ssh-key` subcommand
4. Add `groups delete --name` subcommand
5. Add `users list --group` subcommand

#### 3.4.8 `workers.py` (846L → ~880L)

**Changes:**
1. Add `list_by_group(group)` method to `WorkerRegistry` — filters cache by `group` field
2. Add `get_by_jobid(jobid)` method — for ownership verification before stop
3. No changes to core boot/forward/replace logic

### 3.5 API Endpoint Specification

#### Inference endpoints (unchanged auth)
```
[AUTH]  POST /v1/chat/completions, /v1/completions, /v1/responses
[AUTH]  POST /v1/messages, /v1/messages/count_tokens
[AUTH]  GET  /v1/models                    — filtered by group's serving.models
```

#### Worker management (add scoping)
```
[OWN]   GET    /v1/workers                 — owner: own group; SA: all
[OWN]   DELETE /v1/workers/{jobid}          — verify group ownership
```

#### Existing admin (add scoping, already partially implemented)
```
[OWN]   GET    /v1/admin/overview          — scoped (already works)
[OWN]   POST   /v1/admin/tokens            — scoped (already forces group)
[OWN]   POST   /v1/admin/tokens/revoke     — scoped (already checks group)
[OWN]   POST   /v1/admin/serving           — scoped (already checks group)
```

#### NEW: Group management (superadmin only)
```
[SA]    GET    /v1/admin/groups
[SA]    POST   /v1/admin/groups
[SA]    GET    /v1/admin/groups/{group}
[SA]    PUT    /v1/admin/groups/{group}
[SA]    DELETE /v1/admin/groups/{group}
```

#### NEW: Owner self-service + end user
```
[OWN]   GET    /v1/admin/users             — list tokens in own group
[OWN]   DELETE /v1/admin/users/{prefix}    — revoke (verify own group)
[AUTH]  GET    /v1/me/usage                — own usage stats
```

### 3.6 Migration Path

1. **No role migration needed**: Existing `owner` of `gateway-admin` tokens remain super admin. Existing `owner` of other groups remain project owners. Existing `member` tokens remain members. The new `admin` role is additive — no existing tokens need changing.
2. **Deploy code changes**: Update gateway with `admin` role support, helper properties, and new endpoints. Restart.
3. **Verify**: Super admin (owner of gateway-admin) → `GET /v1/admin/groups` works. Project owner → scoped correctly. Project admin → can manage group but can't issue owner tokens. Member → 403 on admin endpoints.

### 3.7 Status

- [x] Design spec complete
- [x] Verified against actual source code
- [x] Open questions resolved (Q1: keep owner of gateway-admin, Q2: 3-tier with admin role)
- [x] Implementation complete — all 7 modules updated
- [x] No migration needed (admin role is additive)
- [x] Tests written — 39 integration tests, all passing
- [x] Existing features verified intact (health, models, failover wiring, replacement loop, admin console page, overview)
- [ ] Deployed to test production

---

## 4. Feature 2: Model Server Parameter Customization

### 4.1 Context & Motivation

Currently, `models/*.toml` defines `[backend_args]` globally — all groups serving that model get the same parameters. But different classes have different needs:
- A 1st-year class doesn't need 512K context; 128K suffices and saves GPU memory
- A research group might want a different `gpu_memory_utilization`
- Different `max_model_len`, `kv_cache_dtype`, `tp_size` per group

Since each group already boots its own worker (PBS job with the group's project code), per-group customization is natural.

### 4.2 Requirements

**R2.1** Project owners must be able to customize model server parameters for their group.
**R2.2** The system must provide both standardized common options (dropdowns) and a custom arguments field.
**R2.3** Customization must be validated — no invalid TP sizes, no context windows exceeding model maximum, no shell injection.
**R2.4** Each model should declare which parameters are safe to customize.

### 4.3 Design: Per-Group Model Overrides

#### 4.3.1 TOML Schema Extensions

**Model TOML** — add `[customizable]` section:

```toml
# models/glm-5.2.toml — add at end
[customizable]
max_model_len = [32768, 65536, 131072, 262144, 524288]
gpu_memory_utilization = "range:0.5:0.95:0.05"    # min:max:step
kv_cache_dtype = ["auto", "fp8_e4m3", "fp16"]
tensor_parallel_size = [1, 2, 4, 8]
allow_custom_args = true
```

**Group TOML** — add `[serving.model_overrides.<model>]`:

```toml
# groups/cs101.toml — add under [serving]
[serving.model_overrides.glm-5.2]
max_model_len = 131072
gpu_memory_utilization = 0.90
custom_args = "--enable-flashinfer --chunked-prefill-size 8192"
```

#### 4.3.2 Merge Logic

When `workers.py._submit()` builds the PBS command:
1. Read model TOML's `[backend_args]` → base args
2. Read group's `[serving.model_overrides.<model>]` → override args
3. Merge: override matching keys, add new keys
4. Append `custom_args` verbatim (if `allow_custom_args = true`)
5. Pass merged args via a JSON file on shared storage (avoids shell escaping)

#### 4.3.3 How Args Are Currently Passed (Verified)

Currently, `worker_submit.sh` reads the model TOML directly using an awk-based `toml_section_get()` function. The worker PBS script (`worker.pbs`) also reads the TOML. Backend args are NOT passed as CLI flags by the gateway — the worker scripts read them from the TOML file on the cluster.

**This means per-group overrides need a different mechanism:** The gateway must write a merged args JSON to shared storage, and `worker.pbs` / the backend launchers must read it. This is a change to the worker layer, not just the gateway.

#### 4.3.4 Arg Passing Mechanism

```
# Gateway writes: {registry_dir}/args/<jobid>.json
{
  "tensor_parallel_size": 8,
  "max_model_len": 131072,
  "gpu_memory_utilization": 0.90,
  "kv_cache_dtype": "fp8_e4m3",
  "_custom_args": "--enable-flashinfer"
}
```

`worker.pbs` reads this file (path passed via `-v ARGS_FILE=...`) and exports args as env vars. The backend launchers (`sglang.sh` / `vllm.sh`) already read env vars for most settings, so this is a natural fit.

### 4.4 Phased Approach

**Phase 1 (test production)**: Custom args only — simplest to implement. Owners get a free-text field for custom SGLang/vLLM flags. No dropdowns, no `[customizable]` section needed.

**Phase 2 (after feedback)**: Add `[customizable]` section to model TOMLs; generate dropdowns/sliders from it.

### 4.5 Status

- [x] Design spec complete
- [x] Verified current arg-passing mechanism (worker scripts read TOML directly)
- [ ] Merge logic implemented
- [ ] Args JSON passing implemented
- [ ] UI (Phase 1: custom args only)
- [ ] UI (Phase 2: dropdowns)
- [ ] Validation implemented

---

## 5. Feature 3: Multimedia & Plugin Support

### 5.1 Context & Motivation

The gateway will be used by classes that may need to send images, PDFs, or audio to models. We need to determine what multimedia types are supported and whether anything server-side needs to change.

### 5.2 Critical Finding: GLM-5.2 Is Text-Only

**GLM-5.2 is a text-only language model.** This is confirmed by:
- Simon Willison's analysis (June 2026): "GLM-5.2 is a text input only model — Z.ai have a separate vision family most recently represented by GLM-5V-Turbo, but that one isn't open weights."
- Zilliz FAQ: "GLM-5 is text-only as a model input modality"
- The model TOML (`models/glm-5.2.toml`) makes no mention of vision/multimodal capabilities
- The SGLang launcher (`pbs/_backends/sglang.sh`) has no vision-related flags

**However, `gemma-4-31b` IS multimodal** — its TOML says "Multimodal (image-text-to-text), arch=gemma4". And `qwen3.5-9b` is also described as "Multimodal" in its TOML.

### 5.3 Media Type Support Matrix

| Media type | GLM-5.2 | gemma-4-31b | qwen3.5-9b | Server-side work | Client-side work |
|---|---|---|---|---|---|
| **Text** | ✅ | ✅ | ✅ | None | None |
| **Images** (PNG/JPEG) | ❌ Text-only | ✅ Natively | ✅ Natively | None for supported models | Standard OpenAI format |
| **PDFs** | ❌ | ❌ Not directly | ❌ Not directly | None | Client converts → images |
| **Audio** | ❌ | ⚠️ Check model card | ⚠️ Check model card | If supported: may need flags | Client sends base64 audio |
| **Video** | ❌ | ❌ Unlikely | ❌ Unlikely | Frame extraction needed | Client extracts frames |

### 5.4 What Works Without Changes

For multimodal models (gemma-4-31b, qwen3.5-9b), the gateway is a transparent HTTP/SSE proxy. When a client sends an image in OpenAI format:

```json
{
  "model": "gemma-4-31b",
  "messages": [{
    "role": "user",
    "content": [
      {"type": "text", "text": "What's in this image?"},
      {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}
    ]
  }]
}
```

The gateway proxies this to SGLang, which handles image decoding. **No server-side changes needed** for supported models, provided:
1. SGLang auto-detects multimodal from the HF model config (usually automatic)
2. No request body size limit blocks large base64 payloads
3. The httpx timeout accommodates multimodal processing

### 5.5 Gateway-Side Verification (Verified Against Source)

1. **`main.py`**: No explicit body size limit. FastAPI/Starlette doesn't impose a hard JSON limit by default. **OK as-is.**

2. **`proxy.py` (line 55)**: `httpx.AsyncClient(timeout=cfg.upstream_request_timeout)` — timeout is `600` seconds (from config.toml). This is a single integer, which httpx interprets as all timeouts (connect, read, write, pool). 600s should be sufficient for multimodal. **OK as-is.**

3. **`pbs/_backends/sglang.sh`**: No flags that would disable multimodal. SGLang auto-detects from HF model config. The `--trust-remote-code` flag is already set. **OK as-is.**

4. **`usage.py` UsageScanner**: Reads `usage.prompt_tokens` from the response, which includes image tokens. **OK as-is.**

### 5.6 PDF Support Strategy

**Option A: Client-side conversion (recommended for test production)**
- The end user's client (Open WebUI, etc.) converts PDF → images before sending
- Open WebUI has built-in PDF-to-text/image conversion
- No gateway changes needed
- Document this in the end-user guide

**Option B: Gateway-side pre-processing (future)**
- Add middleware that detects PDF content, extracts pages as images using `pymupdf`
- Not recommended for test production

### 5.7 Recommendation for Vision Model Addition

If vision capability is needed with GLM-class quality, consider adding **GLM-5V-Turbo** (Z.AI's vision model) as a separate model TOML when open weights become available. Until then, `gemma-4-31b` and `qwen3.5-9b` provide image input support for classes that need it.

### 5.8 Implementation: Minimal Changes Expected

| File | Changes |
|---|---|
| `proxy.py` | No changes needed (timeout is 600s) |
| `main.py` | No body size limit to adjust |
| `models/glm-5.2.toml` | Add comment: `# text-only model — no vision support` |
| `models/gemma-4-31b.toml` | Already documents multimodal; no changes |
| `docs/` | Document multimedia support in end-user guide |

### 5.9 Status

- [x] Design spec complete
- [x] Verified GLM-5.2 is text-only (web research)
- [x] Verified gemma-4-31b and qwen3.5-9b are multimodal
- [x] Verified proxy timeouts (600s, sufficient)
- [x] Verified no body size limits
- [x] Verified SGLang launch flags (no multimodal blockers)
- [ ] Test image input through gateway with gemma-4-31b
- [ ] Document in end-user guide

---

## 6. Feature 4: Performance Metrics Dashboard

### 6.1 Context & Motivation

**Priority:** Low (nice-to-have). The existing usage DB already captures most needed data.

### 6.2 Available Data Sources

| Metric | Source | Currently Available? |
|---|---|---|
| Throughput (tokens/sec) | `usage.py` — `completion_tokens / latency_ms * 1000` | ✅ Derivable |
| Tokens input/output per model | `usage.py` — `GROUP BY model` | ✅ Yes |
| Number of users | `usage.py` / `tokens.py` — `COUNT(DISTINCT user)` | ✅ Yes |
| Uptime | Worker registry — timestamps | ✅ Derivable |
| Power consumption | HPC RAPL / `nvidia-smi` | ❌ Not collected |

### 6.3 Dashboard Design

New `/admin/metrics` page (super admin sees all, owner sees own group):
- Per-model throughput chart (tokens/sec over time)
- Per-group usage (stacked bar: prompt vs completion tokens)
- Worker uptime timeline
- Active users per day/week
- Power (if implemented): average watts per model session

Charting: inline JS (Chart.js via CDN) or lightweight inline SVG to maintain "no external assets" design principle.

### 6.4 Power Consumption (Future)

GPU power via `nvidia-smi --query-gpu=power.draw` is always available. Implementation: `worker.pbs` periodically reads power and writes to registry JSON or metrics file. Gateway reads and stores.

### 6.5 Status

- [x] Design spec complete
- [ ] Implementation (deferred — low priority)

---

## 7. Feature 5: Documentation Guides

### 7.1 Overview

Three separate guides targeting three audiences:

| Guide | Audience | Location |
|---|---|---|
| Developer & Administrator Guide | the operator, future maintainers | `docs/guides/DEVELOPER_ADMIN.md` |
| Project Owner Guide | Lecturers | `docs/guides/PROJECT_OWNER.md` |
| End User Guide | Students/researchers | `docs/guides/END_USER.md` |

### 7.2 Guide 1: Developer & Administrator Guide

**Audience**: Main application owner (operator), future maintainers, anyone deploying a new instance.

**Outline**:
1. System Overview (architecture, design philosophy, SSH ControlMaster pattern, PBS worker lifecycle)
2. Software Design (module-by-module breakdown, data contracts, request lifecycle, concurrency & resilience, failover state machine, RBAC model)
3. Deployment (prerequisites, installation, TLS, SSH keys, initial config, first superadmin token, HA failover)
4. Administration (group/owner management, model onboarding, backend customization, monitoring, troubleshooting, backup)
5. Modification & Extension (new API endpoint, new backend, new model, hot-reload, testing)
6. Operational Runbooks (cold-start debugging, stale worker cleanup, SSH master recovery, failover testing)

### 7.3 Guide 2: Project Owner Guide

**Audience**: Lecturers who manage a group, configure models, manage students' access.

**Outline**:
1. Getting Started (what is the gateway, your role, receiving your token, logging in)
2. User Management (viewing users, issuing tokens, revoking access, token roles, budgets)
3. Model Configuration (available models, enabling models, idle timeout, walltime, perpetual, placement, customizing parameters)
4. Monitoring (usage, workers, worker states, budget tracking)
5. Billing & Project Codes (how PBS project codes work, GPU-hour billing)
6. Troubleshooting (model won't boot, requests timing out, worker disappeared)

### 7.4 Guide 3: End User Guide

**Audience**: Students connecting their tools to the gateway.

**Outline**:
1. Getting Started (what is the gateway, getting your token, API endpoint URL)
2. Connecting Your Application (Open WebUI, Claude Code, OpenCode, curl, Python SDK, other tools)
3. Using the API (available models, chat completions, messages, streaming, context windows, sending images, cold starts)
4. Managing Your Usage (viewing usage, budgets, reducing consumption, budget limits)
5. Troubleshooting (slow first request, 503 errors, streaming stops, image issues)

### 7.5 Status

- [x] Outlines complete
- [ ] Guide 1 (Developer/Admin) drafted
- [ ] Guide 2 (Project Owner) drafted
- [ ] Guide 3 (End User) drafted

---

## 8. Implementation Roadmap

### Phase 1: Pre-Test-Production (Must Have)

| # | Task | Feature | Effort | Dependencies |
|---|---|---|---|---|
| 1 | RBAC: `auth.py` + `tokens.py` changes | F1 | 2h | None |
| 2 | RBAC: `config.py` group management | F1 | 2h | #1 |
| 3 | RBAC: `usage.py` scoped queries | F1 | 1h | None |
| 4 | RBAC: `webadmin.py` endpoints + UI | F1 | 4-6h | #1, #2, #3 |
| 5 | RBAC: `main.py` routing + scoping | F1 | 1h | #4 |
| 6 | RBAC: `admin.py` CLI additions | F1 | 1h | #1, #2 |
| 7 | RBAC: migration script | F1 | 1h | #1 |
| 8 | RBAC: tests | F1 | 2h | #1-#6 |
| 9 | Multimedia: test image input with gemma-4-31b | F3 | 1h | Running gateway |
| 10 | Docs: Project Owner Guide | F5 | 3h | RBAC design finalized |
| 11 | Docs: End User Guide | F5 | 2h | #9 (multimedia findings) |

**Phase 1 total: ~20-22 hours**

### Phase 2: Post-Test-Production Feedback

| # | Task | Feature | Effort |
|---|---|---|---|
| 12 | Model param customization (custom args only) | F2 | 4h |
| 13 | **Research: universal SGLang/vLLM parameters for dropdown options** | F2 | 3h |
| 14 | Model param customization (dropdowns from research) | F2 | 4h |
| 15 | Docs: Developer/Admin Guide | F5 | 5h |
| 16 | Performance dashboard | F4 | 6h |

---

## 9. Open Questions & Decisions

### RBAC (Feature 1)

| # | Question | Decision | Status |
|---|---|---|---|
| Q1 | Superadmin role: add `"superadmin"` as new role, or keep using `owner` of `gateway-admin`? | **Keep `owner` of `gateway-admin` as superadmin indicator — no new role** | ✅ Resolved |
| Q2 | Can owners delegate? What roles? | **Yes — 3-tier group hierarchy: `owner` (project owner/lecturer) → `admin` (project admin/TA) → `member` (student)** | ✅ Resolved |
| Q3 | Group deletion: auto-revoke tokens or leave orphaned? | Leave orphaned (stop working anyway) | Pending user input |
| Q4 | SSH key management: who creates SSH keys for new groups? | Super admin provides path | Pending user input |
| Q5 | Admin console session timeout? | 8 hours | Pending user input |
| Q6 | `/v1/me/usage` — console UI or API only? | API only (for now) | Pending user input |

### Model Customization (Feature 2)

| # | Question | Decision | Status |
|---|---|---|---|
| Q7 | Phase 1 approach: custom-only or dropdowns from start? | **Custom-only first; research task for dropdown options** | ✅ Resolved |
| Q8 | Args passing: JSON file on shared storage or env vars? | JSON file on shared storage | Pending user input |

### Multimedia (Feature 3)

| # | Question | Default | Status |
|---|---|---|---|
| Q9 | PDF: client-side or gateway-side conversion? | Client-side | ✅ Resolved |
| Q10 | Add a vision model (GLM-5V-Turbo) when open weights available? | Yes, monitor | Pending user input |

---

## 10. Changelog

| Date | Change |
|---|---|
| 2025-07-09 | Initial document created. All five features specified. RBAC design spec verified against actual source code. Multimedia investigation completed — GLM-5.2 confirmed text-only; gemma-4-31b and qwen3.5-9b confirmed multimodal. Gateway proxy/timeout/body-size verified OK for multimodal. Documentation guide outlines complete. |
| 2026-07-09 | Decisions applied: Q1 — keep `owner` of `gateway-admin` as superadmin (no new role). Q2 — 3-tier hierarchy: owner → admin (TA) → member, with delegation matrix. Q7 — custom args first, research task added for dropdown options. Migration simplified (no role migration needed, `admin` role is additive). |
| 2026-07-09 | **RBAC implementation complete.** All 7 modules updated: auth.py (admin role, helper properties, can_issue_role, require_superadmin/require_owner), tokens.py (list_by_group, get_by_prefix, revoke_scoped), config.py (create_group, update_group, delete_group), usage.py (6 new scoped query methods), webadmin.py (group CRUD endpoints, user listing, scoped revocation, admin role in issue_token), main.py (worker scoping, /v1/me/usage), admin.py (--role admin). 39 integration tests written and passing — existing features (health, models, failover, replacement loop, admin console) verified intact. |

---

*This document is the single source of truth for pre-production feature development. Update it as decisions are made, implementations progress, and requirements evolve.*
