# Plan: User and Admin Token Usage Analytics Dashboards

## Acceptance status: complete, 2026-10-22

Released as v0.5.16 (`f26d214`); live acceptance completed on both gateways at
v0.6.3 (`578447b`), fingerprint `84dfb66e2eeec02f`.

- All six member/group-admin/superadmin by gateway combinations passed, with 198
  assertions: role restrictions, own/group portal-bearer parity, CSV, secure cookie
  attributes, CSRF, Chrome rendering and session invalidation/data clearing at logout.
- The non-superadmin admin was denied foreign-group and all-groups queries. The
  gateway-admin owner was tested separately as a superadmin.
- Both gateways returned `completeness=unknown`, as expected with peer coverage.
  This does not certify complete cross-host totals or a billing audit.
- Earlier isolated run: 36 tests passed including Chrome; 14 anonymous live checks
  passed. Live browser sessions were bootstrapped through the actual login API;
  the browser login form is covered by the isolated suite, not a live form test.
- API tokens stayed on their source hosts; no credentials or usage rows were saved
  in the evidence. Test sessions were signed out and temporary browser profiles
  removed. No inference, worker changes, configuration changes or deployment.
- Both gateways remained healthy; standby and its role file remained passive.

Evidence: sanitized acceptance summary.
Own/group usage analytics and Phase A authenticated validation are complete.
Current/historical worker load, queue depth and saturation remain a separate
monitoring slice; this acceptance does not close that work.

## 1. Objective and Scope

This document specifies the design, API contract, permission matrix, UI components, and validation gates for the **User ("My usage") and Admin ("Group analytics" / Superadmin) Token Usage Statistics Dashboards** on `feature/usage-analytics-dashboard`.

### Goals
- Provide authenticated users with a self-service **"My usage"** dashboard and API (`/portal/api/usage`, `/v1/me/usage`, and CSV export) showing input (`prompt_tokens`), output (`completion_tokens`), and cached (`cached_tokens`) token totals, request counts, hourly and SGT-daily trends, breakdown by model/tier (`by_model`) and by token prefix + label (`by_token`), error counts across recorded requests (`errors_by_class`), latency and streaming TTFT p50/p95 (`n` sample counts), a 7x24 SGT usage-pattern heatmap, and own-data CSV export.
- Provide group owners/admins and superadmins with a **"Group analytics"** dashboard and API (`/portal/api/group-usage`, `/v1/admin/usage`, and CSV export) showing group-level or all-groups totals, active-user counts (`active_users`), trends, breakdown by `(group, user)` (with scheme `display_name` resolved where available, never merging matching usernames across groups), breakdown by model/tier (`by_model`), breakdown by SGT calendar day (`by_day`), superadmin all-groups comparison (`by_group`), error counts, latency and TTFT p50/p95, 7x24 SGT heatmap, and group-scoped CSV export.
- Fix `/v1/admin/metrics` in `gateway/llm_gateway/webadmin.py` so that its 7-day window passes `since_epoch` to queries, reconciles against the Postgres mirror when enabled, and reads the cached registry instead of forcing a live worker refresh (`refresh(force=True)`).
- Surface explicit coverage, freshness, and timezone labels in every view: selected time range (`1h`, `24h`, `7d`, `30d`, or bounded custom `since`/`until` up to 90 days), `as_of` timestamp, `timezone: "Asia/Singapore"`, sample counts (`n`), usage-quality coverage (`reported`, `unreported`, `unknown`), and partial/stale/truncated notices.

### Explicit Non-Goals
- Server-load monitoring (live running requests, queue depth, saturation, telemetry collector) remains in a later slice.
- No quota, rate-limit, or billing changes. `cached_tokens` remain a subset of `prompt_tokens` (never added on top of `prompt_tokens` or subtracted from `total_tokens`), and priority estimates/scores are never reported as actual token consumption.
- No changes to worker lifecycle, replacement/verification, launchers, worker auth, admission/priority enforcement, account enrolment, or production config.

---

## 2. Permission Matrix

| Caller Role | `/portal/api/usage(.csv)` & `/v1/me/usage(.csv)` | `/portal/api/group-usage(.csv)` & `/v1/admin/usage(.csv)` | `/v1/admin/metrics` |
| :--- | :--- | :--- | :--- |
| **`member`** (`ctx.role == "member"` and not superadmin) | Allowed: scoped strictly to `(ctx.group, ctx.user)` | `403 Forbidden` | `403 Forbidden` |
| **`owner` / `admin`** (`ctx.is_group_admin` and not superadmin) | Allowed: scoped to `(ctx.group, ctx.user)` | Allowed for `group=ctx.group` (default when `group` is omitted). Passing `?group=<other>` or `?group=*` returns `403 Forbidden`. | Allowed: scoped to `ctx.group` |
| **`superadmin`** (`ctx.is_superadmin`) | Allowed: scoped to `(ctx.group, ctx.user)` | Allowed for any single configured/recorded group (`?group=<name>`, defaults to `ctx.group`) or all groups (`?group=*`, includes `by_group` breakdown). | Allowed: all groups |

---

## 3. Time Window and Timezone Contract

1. **Preset Ranges:**
   - `1h` (`3600` seconds, retained for backward compatibility)
   - `24h` (`86400` seconds)
   - `7d` (`604800` seconds)
   - `30d` (`2592000` seconds)
2. **Custom Bounded Ranges (`since` and `until`):**
   - Accepted on all JSON and CSV usage endpoints via query parameters `since` and `until`.
   - Values may be Unix epoch seconds (integer) or `YYYY-MM-DD` / ISO-8601 strings. Date-only strings (`YYYY-MM-DD`) are interpreted in `Asia/Singapore` (`+08:00`); if `until` is a date-only string `YYYY-MM-DD`, it resolves to the end of that SGT day (`YYYY-MM-DDT23:59:59+08:00`, i.e. next SGT midnight) so an inclusive date range works naturally.
   - Validation: `0 < since < until` and `until - since <= 90 * 86400` (90 days max). Invalid or inverted ranges or ranges exceeding 90 days return `400 Bad Request`.
   - When custom `since` and `until` are supplied, `range` in the response payload is `"custom"`.
3. **SGT (`Asia/Singapore`, UTC+8) Day Bucketing & Heatmap:**
   - `SGT_OFFSET = 8 * 3600` (`28800` seconds).
   - For `bucket="hour"`: `bucket_start = ts - (ts % 3600)`.
   - For `bucket="day"`: `bucket_start = ts - ((ts + SGT_OFFSET) % 86400)` (SGT midnight in UTC epoch seconds), accompanied by `"date_sgt": "YYYY-MM-DD"`.
   - **7x24 SGT Heatmap (`heatmap`):**
     ```json
     {
       "timezone": "Asia/Singapore",
       "days": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
       "requests": [[0, ...], ...],
       "tokens": [[0, ...], ...]
     }
     ```
     Indexed by SGT weekday (`0 = Mon` .. `6 = Sun`) and SGT hour (`0` .. `23`).

---

## 4. Data Source Reconciliation, Caching, and Event-Loop Protection

1. **Postgres Mirror + Local SQLite Reconciliation:**
   - Extend `gateway/llm_gateway/usage.py` with `GROUP_WINDOW_COLS`, `group_rows(group, since, until, limit)`, and `all_groups_rows(since, until, limit)`, plus `scheme: bool | None = None` namespace filtering (by `lgu_` token prefix before `ORDER BY ts DESC LIMIT`) on `get_user_usage`, `user_rows`, and `get_user_recent`.
   - Extend `gateway/llm_gateway/db/usage_read.py` with `read_group_rows(...)`, `read_all_groups_rows(...)`, and `scheme: bool | None = None` filtering before `ORDER BY ts DESC LIMIT` on `read_user_rows(...)`, and reconcile in `main.py` (`_reconcile_window_rows`) using the same policy across personal and group windows:
     - Query Postgres mirror up to `limit` rows (`ROW_LIMIT = 200_000`) when `pg` is enabled; fall back to local SQLite with `partial=True` on mirror error.
     - Reconcile local SQLite rows against mirror rows in a worker thread (`asyncio.to_thread(_dedup_window_rows, ...)`), deduplicating by `(src_gateway, src_id)` so recently written local rows not yet replicated to the mirror are included with `source="mirror+local"`.
     - Detect truncation (`len(rows) >= ROW_LIMIT`) and surface `truncated=True`, `partial=True`, and a clear note in `notes`.
2. **Bounded TTL Cache, Single-Flight Coalescing, and Worker-Thread Offload:**
   - `PORTAL_CACHE_TTL = 60.0` seconds and `PORTAL_CACHE_MAX = 512` entries (`_portal_cache_get` / `_portal_cache_put` sweep expired entries and evict oldest entries when full).
   - Caller window cache (`app.state.portal_cache`), keyed by `("user", group, ns, user, range_key, bucket, since, until, names_key, token_labels_key)` where `ns` is `"scheme"` or `"legacy"` (`is_scheme_ctx(ctx)`), preventing cross-namespace cache collisions when a legacy username matches a scheme account UUID in the same group.
   - Group window cache (`app.state.portal_cache`), keyed by `("group", target_group, range_key, bucket, since, until, names_key, sc_rev, scheme_group)`.
   - Per-key single-flight coalescing (`app.state.portal_inflight` via `_portal_singleflight`) and rebuild concurrency bounding (`app.state.portal_rebuild_sem = asyncio.Semaphore(4)`) prevent concurrent identical requests or cache misses from stampeding SQLite/Postgres.
   - CPU-bound window aggregation and CSV serialization (`portal_api.usage_window`, `portal_api.group_usage_window`, `portal_api.usage_csv`, `portal_api.group_usage_csv`) as well as synchronous SQLite queries (`db.get_user_usage`, `db.get_user_recent`, `db.monthly_total`) execute off the asyncio event loop via `asyncio.to_thread` / `_off_loop`.

---

## 5. Step-by-Step Implementation Plan

### Step 1: Analytics Contract & Aggregators (`portal_api.py`)
- Implement `parse_window_bounds(range_key, bucket, *, since=None, until=None, now=None)`, `is_scheme_ctx(ctx)`, and `scheme_group_name(scheme_cache, cfg=None)`.
- Update `usage_window(...)` to preserve exact backward-compatible signature and keys while adding:
  - `timezone: "Asia/Singapore"`
  - SGT midnight alignment and `date_sgt` on `day` buckets
  - `heatmap` (7x24 SGT matrix of `requests` and `tokens`)
  - Optional `token_labels: dict[str, str]` parameter to enrich `by_token` rows with `label` (resolved from `cfg.token_store` only for legacy callers and `ctx` for scheme callers, never crossing namespaces or exposing raw tokens) and optional `scheme: bool | None = None` filter.
- Implement `group_usage_window(...)` returning:
  - `scope` (`"group"` or `"all"`), `group`, `range`, `bucket`, `since`, `until`, `as_of`, `timezone`
  - `source`, `partial`, `truncated`, `row_limit`, `notes`
  - `active_users` (distinct `(group, user, is_scheme)` principals with recorded requests in the window, where `is_scheme = token_prefix.startswith("lgu_")`)
  - `total` (`requests`, `prompt_tokens`, `completion_tokens`, `cached_tokens`, `total_tokens`, `errors`, `latency_ms`, `ttft_ms`)
  - `usage_quality`, `errors_by_class`
  - `by_user` (keyed by `(group, user, is_scheme)` so legacy `lgw_...` users and scheme `lgu_...` accounts with colliding usernames never merge or share `display_name`; enriched with `display_name` only when `is_scheme` is true and the group matches `scheme_group`; sorted by `total_tokens` desc, `requests` desc, `group` asc, `user` asc)
  - `by_model`, `by_day` (SGT calendar days), `by_group` (per-group summary with distinct `(user, is_scheme)` active user counts), `buckets`, and `heatmap`.
- Implement RFC 4180 + spreadsheet-formula-safe CSV serializers `usage_csv(win)` and `group_usage_csv(win)` (prefixing string cells starting with `=`, `+`, `-`, `@`, `\t`, or `\r` with `'`).

### Step 2: Storage Readers & API Endpoints (`usage.py`, `db/usage_read.py`, `main.py`, `webadmin.py`, `portal.py`)
- Add `group_rows` and `all_groups_rows` in `usage.py` and `read_group_rows` / `read_all_groups_rows` in `db/usage_read.py`, and add `scheme: bool | None = None` filtering before `LIMIT` to `get_user_usage`, `user_rows`, `get_user_recent`, and `read_user_rows`.
- Add optional `until_epoch` parameter to `get_group_usage_by_model`, `get_group_usage_by_user`, `get_all_models_usage`, and `get_all_users_usage` in `usage.py`.
- Wire `/v1/me/usage`, `/v1/me/usage.csv`, `/v1/admin/usage`, `/v1/admin/usage.csv` in `main.py` and `/portal/api/usage`, `/portal/api/usage.csv`, `/portal/api/group-usage`, `/portal/api/group-usage.csv` in `portal.py`, passing `scheme=is_scheme` for personal usage windows, monthly totals, recent requests, and CSV exports.
- Always compute `names = portal_api.caller_model_names(cfg, ctx)` in `_group_usage_window_for` (including when `ctx.allowed_models` is empty for an alias-only group) and include `names_key` in the cache key so canonical backend model names are never exposed to group admins who only have alias access.
- Update `/portal/api/me` in `portal.py` to include `can_view_group_usage`, `is_superadmin`, and `available_groups` (for superadmin group selector).
- Fix `/v1/admin/metrics` in `webadmin.py` to pass `since_epoch`, reconcile with the Postgres mirror via `_group_usage_window_for`, offload `db.monthly_total` to a worker thread, and read `registry._cache` without `refresh(force=True)`.

### Step 3: User Portal View ("My usage" in `portal.html`)
- Add custom date range inputs (`From` / `To` SGT dates + Apply button) alongside `1h`, `24h`, `7d`, `30d`, and `hour` / `day (SGT)` bucket toggles.
- Add "Export CSV" button downloading `/portal/api/usage.csv` for the active window.
- Display token label alongside `token_prefix` in the "By token" table.
- Render the 7x24 SGT activity heatmap (`Requests` / `Total tokens` toggle) with tooltips and explicit `Asia/Singapore, UTC+8` caption.
- Explicitly label error counts as covering recorded requests (`errors_by_class`) and `cached_tokens` as a subset of `prompt_tokens`.

### Step 4: Admin & Superadmin Portal View ("Group analytics" in `portal.html`) and Request Sequencing
- Show a top-level `Group analytics` tab when `me.can_view_group_usage` is true; hide it completely for `member` sessions.
- For superadmin sessions, render a group selector (`All groups (*)` plus individual groups) and a `By group` comparison table when viewing all groups or multiple groups.
- Render Group KPI cards (`Active users`, `Requests`, `Prompt tokens`, `of which cached`, `Completion tokens`, `Total tokens`, `Errors`, `Latency p50 / p95 ms`, `TTFT p50 / p95 ms`).
- Render Group time-series chart, `By user` table (showing `group`, `user`, `display_name`, requests, prompt/cached/completion/total tokens, errors, latency p50/p95, TTFT p50/p95), `By model / tier` table, `By day (Asia/Singapore)` table, 7x24 SGT heatmap, coverage/error breakdown, and Group CSV export button.
- Guard `status`, `usage`, `group-usage`, and `account` fetches with per-channel sequence numbers (`REQ_SEQ`) and `AbortController` instances (`REQ_CTL`) via `runChannel`, cancelling in-flight requests when switching to custom dates or signing out (`clearPage()`) so late or reordered responses never overwrite newer state.

### Step 5: Validation and Acceptance Gates
- Run existing test suites (`test_v042_portal.py`, `test_v042_browser.py`, `test_model_customization.py`) and the comprehensive test suite (`test_usage_analytics_dashboard.py`) covering unit, API, Postgres mirror reconciliation, responsiveness/coalescing, and real-browser race and isolation checks.
