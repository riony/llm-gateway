# Feature Design: Worker Policy Registry, Job History & Observability

**Status:** Approved — decisions recorded  
**Author:** the operator (with an internal agent)  
**Date:** July 21, 2026  
**Scope:** Gateway v0.4 feature set

---

## Problem Statement

The LLM Gateway currently has three gaps in worker management and observability:

1. **No policy visibility** — Configured worker policies (group TOMLs) are invisible in the UI. Users can see *running* workers but not *configured* policies, making it unclear what will launch when a model is requested.

2. **No job history** — When a worker stops (idle timeout, walltime expiry, crash, manual cancel), its lifecycle data is lost. There's no record of what ran, for how long, how many tokens it served, or why it ended.

3. **No error surfacing** — SGLang/vLLM errors live in PBS output files on compute nodes, inaccessible from the gateway. Failed boots are silent in the UI.

---

## Current Architecture (for context)

| Component | File | Role |
|-----------|------|------|
| `workers.py` | `WorkerRegistry` | Manages live workers via registry JSON files on shared shared storage storage |
| `usage.py` | `UsageDB` (SQLite) | Per-request token usage tracking (user, group, model, tokens, latency) |
| `webadmin.py` | Admin routes | UI endpoints: overview, serving config, groups, models, metrics |
| `config.py` | `GatewayConfig`, `GroupSpec`, `ModelSpec` | Parses `groups/*.toml` and `models/*.toml` into config objects |
| `failover.py` | HA loop | Active/passive promotion, periodic TOML reload |

**Current routing:** `find_ready()` returns the **newest** ready worker for a model. No load balancing. Pre-walltime replacement submits a successor before expiry, traffic swaps to the new worker, old worker drains.

**Current data flow:**
```
Request → proxy.py → WorkerRegistry.find_ready(served_name) → newest worker
         ↓
    UsageDB.record(user, group, model, tokens, latency)
```

No job lifecycle events are recorded. No PBS stats are queried. No error logs are surfaced.

---

## Feature A: Worker Policy Registry

### Goal
Show all configured worker policies (from group TOMLs) in the UI, with their current state (active worker / idle / never started).

### API

```
GET /v1/admin/policies
```

Returns a unified view of all group × model combinations:

```json
{
  "policies": [
    {
      "group": "course-101",
      "pbs_project": "PBS_PROJECT_COURSE",
      "model": "qwen3.6-35b-a3b-fp8",
      "perpetual": true,
      "idle_timeout_minutes": 0,
      "walltime": "336:00:00",
      "placement": "cohost",
      "gpu_memory_utilization": 0.40,
      "max_model_len": 262144,
      "has_active_worker": true,
      "active_worker": {
        "jobid": "34820.PBS_SERVER",
        "host": "COMPUTE_NODE_g06",
        "started_at": "2026-07-19T18:00:00",
        "state": "ready"
      }
    },
    {
      "group": "gateway-admin",
      "pbs_project": "PBS_PROJECT",
      "model": "deepseek-v4-flash",
      "perpetual": false,
      "idle_timeout_minutes": 0,
      "walltime": "04:00:00",
      "placement": "separate",
      "has_active_worker": false,
      "active_worker": null
    }
  ]
}
```

### Implementation

1. **Backend:** New endpoint in `webadmin.py` that:
   - Iterates `cfg.groups` → for each group, iterate `group.models`
   - Cross-references with `WorkerRegistry.refresh()` to find active workers
   - Returns merged policy + active worker status

2. **Frontend:** New "Policies" tab in the admin UI showing a table of all policies with:
   - Group, model, project code
   - Perpetual/on-demand badge
   - Idle timeout, walltime
   - Active worker status (job ID, host, uptime)
   - Edit button → opens serving config dialog (reuses existing `POST /v1/admin/serving`)

3. **No new database needed** — policies are derived from TOMLs at runtime (already parsed by `config.py`).

### Clarification needed

> **Q1 (RESOLVED):** Non-superadmins see only policies for groups they administer. Consistent with `/v1/workers` scoping.

> **Q2 (RESOLVED):** Link to existing serving config page. Reuse the `POST /v1/admin/serving` endpoint — no inline TOML editing in the policy table.

> **Q3 (RESOLVED):** Add `jobid` column to `usage` table for per-worker token attribution? → **Yes.** Add `jobid` as a non-prominent column (not surfaced in default views, available in detailed queries). The reasoning is clear: accurate per-worker token attribution requires knowing which worker served each request.

> **Q4 (RESOLVED):** Async — low overhead, not critical, emergency debugging only.

> **Q5 (RESOLVED):** Job history retention period? → **Keep forever.** SQLite grows ~1MB/month, feasible indefinitely.

> **Q6/Q7 (RESOLVED):** Is load balancing desired? → **No.** Proceed with **group-scoped routing** — each group's requests route to that group's workers only. This prevents cross-group billing issues and is simpler than load balancing. "Newest wins" remains within a group (for pre-walltime replacement).

> **Q8 (RESOLVED):** Start with Phase 1 (on-demand log fetch). Phase 2 (automatic health monitoring) deferred.

> **Q9 (RESOLVED):** Copy PBS output files to shared storage on exit? → **Yes.** Structured directory hierarchy, not a database. See Log Storage Design below.

> **Q10 (RESOLVED):** On-demand — fetch only when user clicks worker. No continuous polling.

---

## Feature B: Job History Database

### Goal
Record every worker lifecycle event with PBS stats and token counts, queryable from the UI.

### Schema (new SQLite table in existing `usage.db`)

```sql
CREATE TABLE IF NOT EXISTS job_history (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    jobid           TEXT NOT NULL,           -- "34820.PBS_SERVER"
    jobid_short     TEXT NOT NULL,           -- "34820"
    group_name      TEXT NOT NULL,           -- "course-101"
    pbs_project     TEXT NOT NULL,           -- "PBS_PROJECT_COURSE"
    model           TEXT NOT NULL,           -- "qwen3.6-35b-a3b-fp8"
    served_name     TEXT NOT NULL,           -- "qwen3.6-35b-a3b-fp8"
    host            TEXT,                    -- "COMPUTE_NODE_g06"
    state           TEXT NOT NULL,           -- "submitted|ready|stopped|failed|crashed"
    started_at      TEXT,                    -- ISO timestamp
    ended_at        TEXT,                    -- ISO timestamp (NULL while running)
    end_reason      TEXT,                    -- "idle_timeout|walltime|manual_cancel|crash|preempted"
    walltime_used   TEXT,                    -- "36:15:29" (from PBS resources_used)
    tokens_served   INTEGER DEFAULT 0,       -- total tokens during this job's lifetime
    prompt_tokens   INTEGER DEFAULT 0,       -- breakdown
    completion_tokens INTEGER DEFAULT 0,     -- breakdown
    request_count   INTEGER DEFAULT 0,       -- number of requests served
    gpu_count       INTEGER,                 -- from TOML
    gpu_memory_util REAL,                    -- from TOML
    error_summary   TEXT,                    -- last error line if state=failed/crashed
    pbs_exit_code   INTEGER,                -- PBS exit code
    raw_pbs_stats   TEXT                     -- JSON of full qstat -f resources_used
);
CREATE INDEX IF NOT EXISTS idx_jobhist_jobid  ON job_history(jobid_short);
CREATE INDEX IF NOT EXISTS idx_jobhist_group  ON job_history(group_name, started_at);
CREATE INDEX IF NOT EXISTS idx_jobhist_model  ON job_history(model, started_at);
CREATE INDEX IF NOT EXISTS idx_jobhist_state  ON job_history(state, started_at);
```

### Event Recording

Lifecycle hooks in `workers.py`:

| Event | Trigger | Action |
|-------|---------|--------|
| `submitted` | `_submit()` completes | INSERT row with state="submitted", started_at=now |
| `ready` | `refresh()` detects state="ready" for first time | UPDATE state="ready" |
| `idle_timeout` | Worker exits, registry JSON removed | UPDATE state="stopped", end_reason="idle_timeout", ended_at=now |
| `walltime` | PBS kills job at walltime limit | UPDATE state="stopped", end_reason="walltime" |
| `manual_cancel` | `stop_worker()` called | UPDATE state="stopped", end_reason="manual_cancel" |
| `crash` | `_reap_stale_registry()` removes dead worker | UPDATE state="crashed", end_reason="crash" |

### PBS Stats Collection

On worker exit, run `qstat -f <jobid>` (or `tracejob` for completed jobs) to collect:
- `resources_used.walltime`
- `resources_used.mem`
- `resources_used.ncpus`
- `resources_used.ngpus`
- `exit_code`

Store as JSON in `raw_pbs_stats`, with key fields extracted to columns.

### Token Attribution

On worker exit, query `UsageDB` for token counts where:
- `model = served_name`
- `ts BETWEEN job_started_at AND job_ended_at`
- `grp = group_name`

This gives per-job token totals. **Limitation:** if two workers serve the same model concurrently, tokens can't be attributed to a specific worker (the gateway routes to "newest" but doesn't record which worker served each request).

### Clarification needed

> **Q3 (RESOLVED):** Add `jobid` column to `usage` table for per-worker token attribution? → **Yes.** Add `jobid` as a non-prominent column. See Q3 in Feature A.

> **Q4 (RESOLVED):** Async — low overhead, not critical, emergency debugging only. Must not block replacement loop or gateway throughput.

> **Q5 (RESOLVED):** Keep forever.

---

## Feature C: Load Balancing Across Concurrent Workers

### Goal
When multiple workers serve the same model (e.g., course-101 and gateway-admin both serve `qwen3.6-35b-a3b-fp8`), distribute requests across them instead of sending all to the newest.

### Clarification needed — RESOLVED

> **Q6/Q7 (RESOLVED):** Is load balancing desired? → **No.** Proceed with **group-scoped routing**.

**Group-Scoped Routing Design:**

Modify `find_ready()` in `workers.py` to accept a `group` parameter:

```python
async def find_ready(self, served: str, group: str | None = None) -> WorkerInfo | None:
    cache = await self.refresh()
    candidates = [
        w for w in cache.values()
        if w.served_model_name == served and w.state == "ready"
        and w.host and w.host != "pending"
        and (group is None or w.group == group)  # ← NEW: filter by group
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda w: w.started_at, reverse=True)
    return candidates[0]
```

Callers in `proxy.py` pass the requesting user's group. This ensures:
- course-101 student requests → course-101 workers (billed to `PBS_PROJECT_COURSE`)
- gateway-admin requests → gateway-admin workers (billed to `PBS_PROJECT`)
- Pre-walltime replacement still works (newest within group)
- No cross-group traffic leakage

**Fallback:** If no ready worker exists for the user's group but another group has one, the gateway still cold-starts a new worker for the user's group (rather than borrowing another group's worker). This maintains billing isolation.

---

## Feature D: Error Surfacing

### Goal
Surface SGLang/vLLM errors from compute nodes in the admin UI.

### Implementation

**Phase 1: On-demand error fetch (simpler)**
- New endpoint: `GET /v1/admin/workers/{jobid}/logs?lines=50`
- SSH to compute node, `tail -n 50 ~/LLM_*.o{jobid}` or `~/T_*.o{jobid}`
- Return as text
- Display in a "Logs" modal when clicking a worker in the UI

**Phase 2: Automatic error capture (more complex)**
- Background task: every 60s, check if any worker's `/health` endpoint returns non-200
- If unhealthy, fetch last 20 lines of SGLang log via SSH
- Store error summary in `job_history.error_summary`
- Display error badge in worker list

### Clarification needed

> **Q8 (RESOLVED):** Start with Phase 1 (on-demand). Phase 2 deferred.

> **Q9 (RESOLVED):** Copy PBS output files to shared storage on exit? → **Yes.** Structured directory hierarchy, not a database. See Log Storage Design below.

### Log Storage Design

**Decision: Filesystem hierarchy on shared storage, not a database.**

SGLang/vLLM logs are plain text (10-50 MB per job). A database (SQLite full-text search, Elasticsearch) would be overkill:
- Logs are append-only, never updated
- Retrieval is always "give me the last N lines of job X" — sequential read, not search
- Volume is low (~20 jobs/day × 30 MB = 600 MB/day)
- A filesystem with `find` + `tail` is simpler, faster, and doesn't need maintenance

**Directory structure:**

```
/MODEL_STORE/llm-gateway/logs/
├── course-101/
│   └── qwen3.6-35b-a3b-fp8/
│       └── 34820/
│           ├── stdout.o34820      # PBS output (SGLang logs)
│           ├── stderr.e34820      # PBS error output
│           └── meta.json          # {jobid, group, model, started_at, ended_at, end_reason}
├── gateway-admin/
│   ├── glm-5.2/
│   │   └── 35195/
│   │       ├── stdout.o35195
│   │       └── meta.json
│   └── deepseek-v4-flash/
│       └── 35163/
│           ├── stdout.o35163
│           └── meta.json
```

**Retrieval path:** `GET /v1/admin/jobs/{jobid}/logs?lines=50` → look up jobid in `job_history` table → get group + model → construct path → `tail -n 50` via SSH to shared storage mount.

**Why this doesn't get slower over time:**
- Each job has its own directory — no single file grows unboundedly
- `find` with a known path (group/model/jobid) is O(1) directory lookup
- Old logs are compressed with `gzip` after 30 days (reduces storage 10×)
- The `job_history` SQLite table indexes jobid → path mapping for instant lookup

**Storage estimate:** ~600 MB/day uncompressed, ~60 MB/day after gzip. 1 year = ~22 GB. shared storage has 50+ TB.

**Why not a database for logs:**
- SQLite full-text search adds 2-3× storage overhead and complex queries
- The use case is "show me the last 50 lines of this job's log" — not "search all logs for 'OOM'"
- If full-text search is needed later, a periodic index job can build it from the files
- Keeping it simple: files + `tail` + SQLite metadata

---

## Feature E: PBS Stats Integration

### Goal
Show real-time PBS resource usage for running workers and historical stats for completed jobs.

### Running Workers

New endpoint: `GET /v1/admin/workers/{jobid}/pbs-stats`

```json
{
  "jobid": "34820",
  "resources_used": {
    "walltime": "36:15:29",
    "mem": "245gb",
    "ncpus": 12,
    "ngpus": 1
  },
  "resources_requested": {
    "walltime": "336:00:00",
    "mem": "250gb",
    "ncpus": 12
  },
  "remaining_walltime": "299:44:31",
  "exec_host": "COMPUTE_NODE_g06/4*12"
}
```

Implementation: SSH `qstat -f <jobid>` → parse `resources_used` and `resources_requested` fields.

### Completed Jobs

Already covered by Feature B (job history) — PBS stats are collected on exit and stored in `raw_pbs_stats`.

### Clarification needed

> **Q10 (RESOLVED):** On-demand — fetch only when user clicks worker. No continuous polling.

---

## Proposed UI Changes

### New "Policies" Tab

| Group | Model | Project | Type | Idle | Walltime | Worker Status | Actions |
|-------|-------|---------|------|------|----------|---------------|---------|
| course-101 | qwen3.6-35b-a3b-fp8 | PBS_PROJECT_COURSE | Perpetual | — | 336h | ✅ Running (34820, 36h) | Edit |
| course-101 | gemma-3-12b | PBS_PROJECT_COURSE | Cohost | — | 336h | ✅ Running (34820) | Edit |
| gateway-admin | deepseek-v4-flash | PBS_PROJECT | On-demand | 0min | 4h | ⏸ Idle | Edit |
| gateway-admin | glm-5.2 | PBS_PROJECT | On-demand | 0min | 12h | ✅ Running (35195, 4h) | Edit |

### New "Job History" Tab

| Job ID | Group | Model | Started | Duration | Tokens | End Reason | PBS Exit |
|--------|-------|-------|---------|----------|--------|------------|----------|
| 34820 | course-101 | qwen3.6-35b-a3b-fp8 | Jul 19 18:00 | 36h15m | 1.2M | — (running) | — |
| 34906 | gateway-admin | qwen3.5-397b-a17b-fp8 | Jul 20 16:30 | 2m | 0 | crash | 1 |
| 34890 | gateway-admin | qwen3.5-122b-a10b-fp8 | Jul 20 10:57 | 3m | 850 | idle_timeout | 0 |

Clicking a row expands to show: PBS stats, error log (if any), token breakdown.

### Worker Detail Modal (enhanced)

Clicking a running worker shows:
- Current: jobid, host, state, model, started_at
- **New:** PBS resources used (walltime, mem, GPU), remaining walltime
- **New:** Token count for this job session
- **New:** Last 50 lines of SGLang log (fetch on demand)
- **New:** Error badge if health check is failing

---

## Implementation Priority

| Feature | Effort | Priority | Dependencies | Status |
|---------|--------|----------|-------------|--------|
| A: Policy Registry | Low (1-2 days) | High | None | Design ready |
| B: Job History DB + `jobid` in usage table | Medium (3-4 days) | High | None | Design ready |
| C: Group-Scoped Routing | Low (1 day) | High | None | Design ready — simple `find_ready()` filter |
| E: PBS Stats (on-demand) | Low (1 day) | Medium | None | Design ready |
| D: Error Surfacing (Phase 1) | Low (1 day) | Medium | shared storage log storage | Design ready |
| D: Error Surfacing (Phase 2) | Medium (2-3 days) | Low | Feature B | Deferred |
| Log Storage (shared storage hierarchy) | Low (0.5 day) | Medium | None | Design ready |

**Recommended implementation order:** C → A → B → Log Storage → E → D(Phase 1)

- **C first** (group-scoped routing) — smallest change, immediate billing isolation benefit
- **A second** (policy registry) — UI visibility, no new infrastructure
- **B third** (job history) — new SQLite table + lifecycle hooks, foundation for everything else
- **Log storage** — shared storage directory structure + copy-on-exit hook
- **E + D** — build on top of B and log storage

---

## Open Questions Summary

### Resolved

| # | Question | Decision |
|---|----------|----------|
| Q1 | Policy visibility scope for non-superadmins? | **Own group only** — non-superadmins see only policies for groups they administer |
| Q2 | Inline TOML editing in policy view? | **Link to existing serving config page** — reuse, don't duplicate |
| Q3 | Add `jobid` to `usage` table? | **Yes** — non-prominent column for per-worker token attribution |
| Q4 | PBS stats on exit — sync or async? | **Async** — low overhead, not critical, emergency debugging only. Must not block replacement loop or gateway throughput. |
| Q5 | Job history retention? | **Keep forever** (~1 MB/month SQLite growth) |
| Q6/Q7 | Load balancing? | **No** — group-scoped routing instead. Each group's requests → that group's workers |
| Q8 | Error surfacing phase? | **Phase 1 first** (on-demand log fetch). Phase 2 (automatic) deferred. |
| Q9 | Copy PBS logs to shared storage? | **Yes** — structured filesystem hierarchy, not a database |
| Q10 | PBS stats polling? | **On-demand** — fetch only when user clicks worker. No continuous polling. |

### Design Principle

**Gateway performance and stability are the top priority.** All observability features must be:
- **Low overhead** — no continuous polling, no blocking operations on the request path
- **Non-critical** — observability failures must never crash the gateway or degrade throughput
- **Async where possible** — PBS stats collection, log copying, and error detection run in background tasks
- **On-demand by default** — logs and PBS stats are fetched only when explicitly requested

---

## Non-Goals (explicitly out of scope)

- **Load balancing across workers** — group-scoped routing only; no round-robin or least-connections
- **Multi-tenant load balancing with quotas** — not needed for current single-org deployment
- **Real-time GPU utilization monitoring** — nvidia-smi polling is too heavy; use PBS stats instead
- **Automated scaling** — no auto-scaling based on queue depth or latency
- **Log aggregation pipeline** — no ELK/Loki/Grafana; SQLite + filesystem + SSH is sufficient for this scale
- **Database for log storage** — filesystem hierarchy on shared storage; SQLite for metadata only
