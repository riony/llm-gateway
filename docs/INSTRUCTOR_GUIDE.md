# llm-gateway — Group Administrator Guide

For the owner and admins of a group on the llm-gateway — issuing user
tokens, watching usage, and keeping your group's models running.

**Gateway:** `https://<gateway-host>:8443` — no certificate setup
needed, the endpoint uses a public CA certificate.

**Roles:**
- **Owner** — issue any token, change serving policy, stop workers.
- **Admin** — issue member/admin tokens, view usage, stop workers. Cannot issue
  owner tokens or delete the group.
- **Member** — ordinary user. See the [User Guide](STUDENT_GUIDE.md).

Send your token as `Authorization: Bearer lgw_...`. Keep it secret — anyone
holding it acts as you. If it leaks, ask the
[super admin](SUPERADMIN_GUIDE.md) to revoke it.

Everything below is also available in a browser at
**`https://<gateway-host>:8443/admin`** — paste your token and you get
the same functions with a UI. The curl commands below are shell commands
(bash/zsh, or WSL on Windows), useful for scripting and bulk work.

---

## 1. User tokens

### Issue

```bash
curl -X POST https://<gateway-host>:8443/v1/admin/tokens \
  -H "Authorization: Bearer lgw_YOUR_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"user":"alice","role":"member","label":"alice-laptop"}'
```

**The token is shown once — copy it immediately** and send it to the user
privately. Fields:

- `user` — unique per person, 1–64 chars of `[A-Za-z0-9._-]`. Pick a consistent
  scheme; it's what appears in usage reports.
- `role` — `member` for ordinary users, `admin` for delegates (owners only).
- `label` — optional, e.g. `alice-laptop`. Useful when someone has two tokens.

All tokens you issue are automatically scoped to your group.

### List

```bash
curl -H "Authorization: Bearer lgw_YOUR_TOKEN" \
  https://<gateway-host>:8443/v1/admin/users | python3 -m json.tool
```

### Revoke

```bash
# All of one user's tokens
curl -X POST https://<gateway-host>:8443/v1/admin/tokens/revoke \
  -H "Authorization: Bearer lgw_YOUR_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"user":"alice"}'

# A single token, by its 12-char prefix
curl -X DELETE https://<gateway-host>:8443/v1/admin/users/lgw_AbCdEf12 \
  -H "Authorization: Bearer lgw_YOUR_TOKEN"
```

Takes effect on the next request; in-flight requests finish.

Issue one token per person, revoke promptly when someone leaves, and never
share your own token.

---

## 2. Usage monitoring

```bash
# Group totals, budget, and all tokens
curl -H "Authorization: Bearer lgw_YOUR_TOKEN" \
  https://<gateway-host>:8443/v1/admin/overview | python3 -m json.tool

# Per-model and per-user breakdown, latency, worker stats
curl -H "Authorization: Bearer lgw_YOUR_TOKEN" \
  https://<gateway-host>:8443/v1/admin/metrics | python3 -m json.tool
```

`prompt_tokens` is input (including the whole conversation history each turn),
`completion_tokens` is what the model generated, `cached_tokens` is prompt text
served from cache and is free.

`max_monthly_tokens = 0` means no budget. If the super admin sets one,
`budget_used_pct` appears in the overview and resets on the 1st. Going over does
**not** block requests — it notifies the super admin.

Users can see their own numbers via `/v1/me/usage`; you see everyone's.

---

## 3. Workers

```bash
curl -H "Authorization: Bearer lgw_YOUR_TOKEN" \
  https://<gateway-host>:8443/v1/workers | python3 -m json.tool
```

Shows your group's running models with job ID, state and host. `pending` means
a boot is in progress.

How your models are placed depends on your group's serving policy:

- **`cohost`** — several small models share one PBS job on one GPU. They start
  and stop *together*, so restarting affects all of them.
- **separate jobs** — each model gets its own allocation.
- **`perpetual`** models are kept running and their job is replaced shortly
  before walltime expires, so users don't hit cold starts.
- **`idle_timeout_minutes`** — a non-perpetual model exits after this long with
  no traffic and cold-boots on the next request. `0` disables idle-out.

### Restarting

```bash
curl -X DELETE https://<gateway-host>:8443/v1/workers/<jobid> \
  -H "Authorization: Bearer lgw_YOUR_TOKEN"
```

> On a cohosted job **this stops every model in it** and they cold-boot
> together. Don't do it while people are working.

### Diagnosing

```bash
# Last 200 lines of the model's server log
curl -H "Authorization: Bearer lgw_YOUR_TOKEN" \
  "https://<gateway-host>:8443/v1/admin/workers/<jobid>/logs?lines=200"

# PBS view: state, walltime used, memory, exec host, exit status
curl -H "Authorization: Bearer lgw_YOUR_TOKEN" \
  "https://<gateway-host>:8443/v1/admin/workers/<jobid>/pbs-stats"

# Job history — look for end_reason other than walltime_replacement
curl -H "Authorization: Bearer lgw_YOUR_TOKEN" \
  "https://<gateway-host>:8443/v1/admin/jobs?limit=50"
```

---

## 4. Models

The full catalogue, with GPU counts and context windows, is in the
[User Guide](STUDENT_GUIDE.md#2-models). Your group is served a subset —
see `/v1/admin/models` for what's assigned to you and any overrides in effect.

GPU cost is the thing to manage: 1-GPU models start in a minute or two, while
16-GPU models (`kimi-k3`, `deepseek-v4-pro`) tie up two whole nodes and take
20+ minutes to boot. Assign the smallest models that meet your users' needs, and
reserve the frontier ones for work that genuinely requires them.

> **Vision is off by default.** Most chat models are served without their image
> encoder, and they will still answer questions about an image without having
> seen it — a confident wrong answer rather than an error. Confirmed working:
> `qwen3.6-35b-a3b-fp8`, `kimi-k3`. Confirmed not: `gemma-3-12b`, `qwen3-4b`.
> Enabling it for another model needs a config change and a worker restart —
> ask the super admin.

### Changing what's served

```bash
curl -X POST https://<gateway-host>:8443/v1/admin/serving \
  -H "Authorization: Bearer lgw_YOUR_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"models":["qwen3.6-35b-a3b-fp8","gemma-3-12b","qwen3-embedding-0.6b"],
       "perpetual":["qwen3.6-35b-a3b-fp8"],
       "idle_timeout_minutes":0,
       "walltime":"336:00:00",
       "placement":"cohost"}'
```

Takes effect on the **next** worker boot; running jobs keep their current
settings.

Per-model overrides (`max_model_len`, `gpu_memory_utilization`,
`tensor_parallel_size`, `kv_cache_dtype`, `custom_args`) can be set via
`PUT /v1/admin/models/{model}/overrides`.

> **Overrides are recorded but not yet applied at launch** — the API returns
> `"applied": false`. Ask the super admin if you need one to take effect.

---

## 5. Common tasks

**Before a busy session** — confirm your models show `ready` in `/v1/workers`,
issue tokens for anyone new, and have someone run `curl <gateway>/health` from
the machines they'll use.

**Afterwards** — check `/v1/admin/overview` for who was active, and
`/v1/admin/jobs?state=stopped` for anything that ended unexpectedly.

**A model stops responding** — check `/v1/workers` first. If `pending`, wait. If
`ready` but hanging, read the worker log. If it's genuinely wedged, stop the job
and let the next request reboot it. If it recurs, contact the super admin.

**Wrapping up** — revoke user tokens, stop workers to free GPUs, export usage
from `/v1/admin/overview`, then ask the super admin to archive the group.

---

## 6. Admin console (browser UI)

The gateway ships a built-in single-page console at
[`https://<gateway-host>:8443/admin`](https://<gateway-host>:8443/admin).
Everything from the curl sections above is available here — paste your token
once and the UI calls the same endpoints on your behalf.

| Tab | What it lets you do |
|-----|---------------------|
| **Overview** | Group budgets (per-group tokens used / budget), serving policy (idle-timeout, walltime, placement cohost/separate, perpetual models), usage breakdown with time window + group-by |
| **Groups** *(superadmin only)* | Create group, list all groups with models/members/budget used, delete group |
| **Models** | Backend config table (model, backend, dtype, params, context, GPUs, TP, container), per-group overrides editor (max_model_len, gpu_memory_utilization, custom_args) |
| **Metrics** | Worker summary (total/warm/cold, by group), usage by model, usage by user, group budgets with % used |
| **Tokens** | Issue-token form (user, label, role dropdown member/admin/owner, groups dropdown), tokens table with status + revoke button on each row |
| **Workers** | Live worker list (job, model, state, node, group), stop button per worker |

The console is HTML + JavaScript in the gateway itself — the token is stored in
`localStorage` on first Connect and never leaves your browser.

### Overview

*(screenshot omitted in the public release)*

**Shown:** `example-lab`, `internal-ops`, `research-team`, and `gateway-admin` group
budgets, serving-policy fields (group, idle-timeout, walltime, placement, perpetual
models), and synthetic usage-by-user breakdowns for the last 7 days.

### Groups

*(screenshot omitted in the public release)*

**Shown:** Group management (superadmin only) — all groups with PBS projects,
assigned models, member count, budget used, and a delete button per row.

### Models

*(screenshot omitted in the public release)*

**Shown:** Every configured model with backend (sglang/vllm/comfyui/vllm_omni),
dtype, parameters, context window, GPU count, tensor-parallel factor, and
container. Below this is the per-group overrides editor.

### Metrics

*(screenshot omitted in the public release)*

**Shown:** Worker summary (7 total, 5 warm, 2 cold) and usage-by-model and
usage-by-user table breakdowns.

### Tokens

*(screenshot omitted in the public release)*

**Shown:** Issue-token form (user, label, role dropdown, group dropdown,
Issue token button) and the tokens table — rows with synthetic users
(`analyst-u1`, `research.gpt`, `demo-alice`), token prefixes, groups (example-lab,
demo-group, qa-playground), roles, created dates, status (active/revoked),
and a revoke button on active rows.

### Workers

*(screenshot omitted in the public release)*

**Shown:** Live workers on our cluster summit (sorted by job ID) — a mix of
pending and ready workers: `gateway-admin` jobs plus `example-lab` cohost (shared
GPU). Each row shows job ID, the specific model served, state, node, group, and
a stop button.

---

## 7. Endpoint reference

**Owner / admin only**

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/v1/admin/overview` | Budget, usage, tokens |
| GET | `/v1/admin/metrics` | Per-model / per-user detail |
| GET | `/v1/admin/users` | List tokens |
| POST | `/v1/admin/tokens` | Issue a token |
| POST | `/v1/admin/tokens/revoke` | Revoke by user or prefix |
| DELETE | `/v1/admin/users/{prefix}` | Revoke by prefix |
| POST | `/v1/admin/serving` | Update serving config |
| GET | `/v1/admin/models` | Models + overrides |
| PUT/DELETE | `/v1/admin/models/{model}/overrides` | Set / clear overrides |
| GET | `/v1/admin/policies` | Worker policies |
| GET | `/v1/admin/jobs` | Job history |
| GET | `/v1/admin/workers/{jobid}/logs` | Worker logs |
| GET | `/v1/admin/workers/{jobid}/pbs-stats` | PBS stats |
| GET | `/v1/workers` | Workers in your group |
| DELETE | `/v1/workers/{jobid}` | Stop a worker |

**Everyone** — see the [User Guide](STUDENT_GUIDE.md) for chat,
embeddings, image/video generation and `/v1/me/usage`.

---

- [User Guide](STUDENT_GUIDE.md) — share this with your users
- [Super Admin Guide](SUPERADMIN_GUIDE.md) — HPC centre staff
