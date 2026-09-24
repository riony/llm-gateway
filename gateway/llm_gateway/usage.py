"""Per-request usage accounting (v2 multi-tenancy).

Two pieces:

  UsageDB      — SQLite (WAL) at ~/.config/llm-gateway/usage.db. One row per
                 completed request: who (user/group/token prefix), what
                 (model), how much (prompt/completion tokens), how it went
                 (HTTP status, latency). Inserts are ~50 µs; the DB lives
                 beside the gateway so each gateway records what IT proxied
                 (merge at reporting time if both were active).

  UsageScanner — accumulates the response bytes the proxy streams to the
                 client and, on finish, extracts the token counts from
                 whichever wire format the request used:
                   * plain JSON body       -> body["usage"]
                   * OpenAI SSE stream     -> last data: chunk with "usage"
                   * Anthropic /v1/messages stream -> message_start
                     (input_tokens) + last message_delta (output_tokens)
                 Only the TAIL of large streams is kept (usage frames come
                 last), so memory stays bounded on long generations.

Failure stance: accounting must never break serving. Every public method
swallows its own exceptions and logs instead.
"""
from __future__ import annotations

import json
import logging
import re
import asyncio
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("llm_gateway.usage")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS usage (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    ts           INTEGER NOT NULL,          -- epoch seconds
    user         TEXT NOT NULL,
    grp          TEXT NOT NULL,
    token_prefix TEXT NOT NULL DEFAULT '',
    model        TEXT NOT NULL,
    prompt_tokens     INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    cached_tokens     INTEGER NOT NULL DEFAULT 0,
    latency_ms   INTEGER NOT NULL DEFAULT 0,
    status       INTEGER NOT NULL DEFAULT 0,
    jobid        TEXT NOT NULL DEFAULT '',   -- PBS job that served this request (non-prominent)
    requested_model TEXT                      -- v4: alias the client sent (null for direct calls)
);
CREATE INDEX IF NOT EXISTS idx_usage_ts    ON usage(ts);
CREATE INDEX IF NOT EXISTS idx_usage_grp   ON usage(grp, ts);
CREATE INDEX IF NOT EXISTS idx_usage_user  ON usage(user, ts);
CREATE INDEX IF NOT EXISTS idx_usage_jobid ON usage(jobid, ts);

CREATE TABLE IF NOT EXISTS job_history (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    jobid           TEXT NOT NULL,
    jobid_short     TEXT NOT NULL,
    group_name      TEXT NOT NULL,
    pbs_project     TEXT NOT NULL,
    model           TEXT NOT NULL,
    served_name     TEXT NOT NULL,
    host            TEXT,
    state           TEXT NOT NULL,
    started_at      TEXT,
    ended_at        TEXT,
    end_reason      TEXT,
    walltime_used   TEXT,
    tokens_served   INTEGER DEFAULT 0,
    prompt_tokens   INTEGER DEFAULT 0,
    completion_tokens INTEGER DEFAULT 0,
    request_count   INTEGER DEFAULT 0,
    gpu_count       INTEGER,
    gpu_memory_util REAL,
    error_summary   TEXT,
    pbs_exit_code   INTEGER,
    raw_pbs_stats   TEXT
);
CREATE INDEX IF NOT EXISTS idx_jobhist_jobid  ON job_history(jobid_short);
CREATE INDEX IF NOT EXISTS idx_jobhist_group  ON job_history(group_name, started_at);
CREATE INDEX IF NOT EXISTS idx_jobhist_model  ON job_history(model, started_at);
CREATE INDEX IF NOT EXISTS idx_jobhist_state  ON job_history(state, started_at);
"""


class UsageDB:
    def __init__(self, path: Path | str):
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        # v0.3.28: records in flight on the default executor. A draining
        # instance (blue-green hand-over) must not stop its Postgres writer
        # while a record() is still running in a thread — the SQLite insert
        # lands, the mirror put arrives after the writer's sentinel, and the
        # row is lost silently (parity -2 on 2026-09-12 after five hand-overs).
        self._pending = 0
        self._pending_lock = threading.Lock()
        con = self._connect()
        try:
            # Migration MUST run before _SCHEMA: the schema creates
            # idx_usage_jobid ON usage(jobid, ts), and on a pre-existing DB the
            # CREATE TABLE IF NOT EXISTS is a no-op, so that index would be
            # built against a column that doesn't exist yet -> executescript
            # raises "no such column: jobid" and the whole gateway fails to
            # start. (Bit the STANDBY_HOST standby on 2026-07-21.)
            cols = [r[1] for r in con.execute("PRAGMA table_info(usage)")]
            if cols and "jobid" not in cols:
                con.execute("ALTER TABLE usage ADD COLUMN jobid TEXT NOT NULL DEFAULT ''")
            if cols and "requested_model" not in cols:
                # v4: the alias the client actually sent (null for direct calls).
                # Independent of `model` (the resolved name) so a swap is auditable.
                con.execute("ALTER TABLE usage ADD COLUMN requested_model TEXT")
            con.executescript(_SCHEMA)
            con.commit()
        finally:
            con.close()
        try:
            self.path.chmod(0o600)
        except OSError:
            pass

    def _pending_inc(self) -> None:
        with self._pending_lock:
            self._pending += 1

    def _pending_dec(self) -> None:
        with self._pending_lock:
            self._pending = max(0, self._pending - 1)

    @property
    def pending(self) -> int:
        with self._pending_lock:
            return self._pending

    async def wait_idle(self, timeout: float = 10.0) -> int:
        """Wait until no record() is running on the executor; returns the count
        still pending when the timeout expires (0 = clean)."""
        deadline = asyncio.get_running_loop().time() + timeout
        while self.pending and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.05)
        return self.pending

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path, timeout=5.0)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=NORMAL")
        return con

    def record(self, *, user: str, group: str, token_prefix: str, model: str,
               prompt_tokens: int, completion_tokens: int, cached_tokens: int,
               latency_ms: int, status: int, jobid: str = "",
               requested_model: str | None = None) -> None:
        ts = int(time.time()); rowid = None
        try:
            with self._lock:
                con = self._connect()
                try:
                    cur = con.execute(
                        "INSERT INTO usage (ts, user, grp, token_prefix, model, "
                        "prompt_tokens, completion_tokens, cached_tokens, "
                        "latency_ms, status, jobid, requested_model) "
                        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                        (ts, user, group, token_prefix, model,
                         prompt_tokens, completion_tokens, cached_tokens,
                         latency_ms, status, jobid, requested_model),
                    )
                    rowid = cur.lastrowid
                    con.commit()
                finally:
                    con.close()
        except Exception as e:
            log.warning("usage record failed (non-fatal): %s", e)
            return
        # Phase 1 dual-write: mirror to Postgres keyed by the SQLite rowid so a
        # backfill or a replay can never double-count (unique on src_id).
        pg = getattr(self, "pg", None)
        if pg is not None:
            pg.record_usage(ts=ts, user=user, group=group, token_prefix=token_prefix,
                            model=model, prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens, cached_tokens=cached_tokens,
                            latency_ms=latency_ms, status=status, jobid=jobid,
                            requested_model=requested_model, src_id=rowid)

    def report(self, *, group: str | None = None, user: str | None = None,
               since_epoch: int = 0, by: str = "user") -> list[dict]:
        """Aggregate rollup. `by` in {user, model, day, user_model}."""
        group_col = {"user": "user", "model": "model",
                     "day": "date(ts, 'unixepoch')",
                     "user_model": "user || ' / ' || model"}.get(by, "user")
        where, args = ["ts >= ?"], [since_epoch]
        if group:
            where.append("grp = ?"); args.append(group)
        if user:
            where.append("user = ?"); args.append(user)
        q = (f"SELECT {group_col} AS k, COUNT(*) AS requests, "
             f"SUM(prompt_tokens) AS prompt, SUM(completion_tokens) AS completion, "
             f"SUM(cached_tokens) AS cached "
             f"FROM usage WHERE {' AND '.join(where)} "
             f"GROUP BY {group_col} ORDER BY completion DESC")
        con = self._connect()
        try:
            cur = con.execute(q, args)
            cols = [c[0] for c in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]
        finally:
            con.close()

    def get_all_models_usage(self, since_epoch: int = 0) -> list[dict]:
        """Per-model usage across all groups (for super admin)."""
        con = self._connect()
        try:
            cur = con.execute(
                "SELECT model, grp as group_name, "
                "  COUNT(*) as requests, "
                "  SUM(prompt_tokens) as prompt, "
                "  SUM(completion_tokens) as completion, "
                "  AVG(latency_ms) as avg_latency "
                "FROM usage WHERE ts >= ? "
                "GROUP BY model, grp "
                "ORDER BY model, grp",
                (since_epoch,),
            )
            return [dict(r) for r in cur.fetchall()]
        finally:
            con.close()

    def get_all_users_usage(self, since_epoch: int = 0) -> list[dict]:
        """Per-user usage across all groups (for super admin)."""
        con = self._connect()
        try:
            cur = con.execute(
                "SELECT user as user, grp as group_name, "
                "  COUNT(*) as requests, "
                "  SUM(prompt_tokens) as prompt, "
                "  SUM(completion_tokens) as completion, "
                "  AVG(latency_ms) as avg_latency "
                "FROM usage WHERE ts >= ? "
                "GROUP BY user, grp "
                "ORDER BY grp, user",
                (since_epoch,),
            )
            return [dict(r) for r in cur.fetchall()]
        finally:
            con.close()

    def monthly_total(self, group: str) -> int:
        """Prompt+completion tokens this calendar month for budget checks."""
        con = self._connect()
        try:
            cur = con.execute(
                "SELECT COALESCE(SUM(prompt_tokens + completion_tokens), 0) "
                "FROM usage WHERE grp = ? "
                "AND ts >= strftime('%s', date('now', 'start of month'))",
                (group,),
            )
            return int(cur.fetchone()[0])
        finally:
            con.close()

    # ---- scoped queries (v3 — per-group / per-user / per-model) -----------

    def get_group_usage(self, group: str, since_epoch: int = 0) -> dict:
        """Usage summary for a specific group."""
        con = self._connect()
        try:
            cur = con.execute(
                "SELECT COUNT(*) AS requests, "
                "COALESCE(SUM(prompt_tokens), 0) AS prompt, "
                "COALESCE(SUM(completion_tokens), 0) AS completion, "
                "COALESCE(SUM(cached_tokens), 0) AS cached "
                "FROM usage WHERE grp = ? AND ts >= ?",
                (group, since_epoch),
            )
            row = cur.fetchone()
            return {"requests": row[0], "prompt": row[1],
                    "completion": row[2], "cached": row[3]}
        finally:
            con.close()

    def get_group_usage_by_model(self, group: str,
                                  since_epoch: int = 0) -> list[dict]:
        """Per-model breakdown for a group."""
        con = self._connect()
        try:
            cur = con.execute(
                "SELECT model AS k, COUNT(*) AS requests, "
                "SUM(prompt_tokens) AS prompt, "
                "SUM(completion_tokens) AS completion, "
                "SUM(cached_tokens) AS cached "
                "FROM usage WHERE grp = ? AND ts >= ? "
                "GROUP BY model ORDER BY completion DESC",
                (group, since_epoch),
            )
            cols = [c[0] for c in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]
        finally:
            con.close()

    def get_group_usage_by_user(self, group: str,
                                 since_epoch: int = 0) -> list[dict]:
        """Per-user breakdown for a group."""
        con = self._connect()
        try:
            cur = con.execute(
                "SELECT user AS k, COUNT(*) AS requests, "
                "SUM(prompt_tokens) AS prompt, "
                "SUM(completion_tokens) AS completion, "
                "SUM(cached_tokens) AS cached "
                "FROM usage WHERE grp = ? AND ts >= ? "
                "GROUP BY user ORDER BY completion DESC",
                (group, since_epoch),
            )
            cols = [c[0] for c in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]
        finally:
            con.close()

    def get_user_usage(self, user: str, group: str,
                        since_epoch: int = 0) -> dict:
        """Usage for a specific user within a group (for /v1/me/usage)."""
        con = self._connect()
        try:
            cur = con.execute(
                "SELECT COUNT(*) AS requests, "
                "COALESCE(SUM(prompt_tokens), 0) AS prompt, "
                "COALESCE(SUM(completion_tokens), 0) AS completion, "
                "COALESCE(SUM(cached_tokens), 0) AS cached "
                "FROM usage WHERE user = ? AND grp = ? AND ts >= ?",
                (user, group, since_epoch),
            )
            row = cur.fetchone()
            return {"requests": row[0], "prompt": row[1],
                    "completion": row[2], "cached": row[3]}
        finally:
            con.close()

    def get_user_recent(self, user: str, group: str, limit: int = 20) -> list[dict]:
        """Recent requests for a user (for /v1/me/usage detail)."""
        con = self._connect()
        try:
            cur = con.execute(
                "SELECT model, prompt_tokens, completion_tokens, "
                "latency_ms, status, ts "
                "FROM usage WHERE user = ? AND grp = ? "
                "ORDER BY ts DESC LIMIT ?",
                (user, group, limit),
            )
            cols = [c[0] for c in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]
        finally:
            con.close()

    def get_all_groups_usage(self, since_epoch: int = 0) -> list[dict]:
        """Usage summary for ALL groups (super admin overview)."""
        con = self._connect()
        try:
            cur = con.execute(
                "SELECT grp AS group_name, COUNT(*) AS requests, "
                "SUM(prompt_tokens) AS prompt, "
                "SUM(completion_tokens) AS completion, "
                "SUM(cached_tokens) AS cached "
                "FROM usage WHERE ts >= ? "
                "GROUP BY grp ORDER BY completion DESC",
                (since_epoch,),
            )
            cols = [c[0] for c in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]
        finally:
            con.close()

    # -------- job history -------------------------------------------------

    def _mirror_job(self, con, jobid_short: str) -> None:
        """Phase 1: mirror the latest job_history row for this job to Postgres
        (insert or full update keyed by (src_gateway, sqlite rowid)). Never raises."""
        pg = getattr(self, "pg", None)
        if pg is None:
            return
        try:
            cur = con.execute("SELECT * FROM job_history WHERE jobid_short = ? ORDER BY id DESC LIMIT 1", (jobid_short,))
            r = cur.fetchone()
            if r is None:
                return
            cols = [d[0] for d in cur.description]
            row = dict(zip(cols, r))
            pg.upsert_job_history(row, int(row["id"]))
        except Exception as e:
            log.warning("job_history mirror failed (non-fatal): %s", e)

    def record_job_event(self, *, jobid: str, jobid_short: str, group_name: str,
                         pbs_project: str, model: str, served_name: str,
                         state: str, host: str = "", started_at: str = "",
                         ended_at: str = "", end_reason: str = "",
                         walltime_used: str = "", gpu_count: int = 0,
                         gpu_memory_util: float = 0.0, error_summary: str = "",
                         pbs_exit_code: int = 0, raw_pbs_stats: str = "") -> None:
        """Insert or update a job_history row. Uses jobid_short + state as
        the natural key — if a row exists for this jobid_short with the same
        state, it's updated; otherwise a new row is inserted.

        For state transitions (submitted→ready→stopped), call with the new
        state and any new fields. The method upserts on jobid_short.
        """
        try:
            with self._lock:
                con = self._connect()
                try:
                    # Check if a row exists for this jobid_short
                    cur = con.execute(
                        "SELECT id FROM job_history WHERE jobid_short = ? ORDER BY id DESC LIMIT 1",
                        (jobid_short,),
                    )
                    row = cur.fetchone()
                    if row:
                        # Update existing row
                        updates = []
                        args = []
                        for col, val in [("state", state), ("host", host),
                                         ("ended_at", ended_at), ("end_reason", end_reason),
                                         ("walltime_used", walltime_used),
                                         ("error_summary", error_summary),
                                         ("pbs_exit_code", pbs_exit_code),
                                         ("raw_pbs_stats", raw_pbs_stats)]:
                            if val:
                                updates.append(f"{col} = ?")
                                args.append(val)
                        if updates:
                            args.append(row[0])
                            con.execute(
                                f"UPDATE job_history SET {', '.join(updates)} WHERE id = ?",
                                args,
                            )
                    else:
                        # Insert new row
                        con.execute(
                            "INSERT INTO job_history (jobid, jobid_short, group_name, "
                            "pbs_project, model, served_name, host, state, started_at, "
                            "gpu_count, gpu_memory_util) "
                            "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                            (jobid, jobid_short, group_name, pbs_project, model,
                             served_name, host, state, started_at, gpu_count,
                             gpu_memory_util),
                        )
                    con.commit()
                    self._mirror_job(con, jobid_short)
                finally:
                    con.close()
        except Exception as e:
            log.warning("job_history record failed (non-fatal): %s", e)

    def finalize_job(self, *, jobid_short: str, end_reason: str,
                     walltime_used: str = "", pbs_exit_code: int = 0,
                     error_summary: str = "", raw_pbs_stats: str = "") -> None:
        """Mark a job as ended and compute token totals from the usage table."""
        try:
            with self._lock:
                con = self._connect()
                try:
                    # Get the job's started_at to compute token totals
                    cur = con.execute(
                        "SELECT started_at, group_name, served_name FROM job_history "
                        "WHERE jobid_short = ? ORDER BY id DESC LIMIT 1",
                        (jobid_short,),
                    )
                    job = cur.fetchone()
                    if not job:
                        return
                    started_at_str, group_name, served_name = job

                    # Sum tokens from usage table for this job
                    token_cur = con.execute(
                        "SELECT COUNT(*), COALESCE(SUM(prompt_tokens), 0), "
                        "COALESCE(SUM(completion_tokens), 0) "
                        "FROM usage WHERE jobid = ?",
                        (jobid_short,),
                    )
                    req_count, prompt_tok, completion_tok = token_cur.fetchone()

                    from datetime import datetime, timezone
                    now_str = datetime.now(timezone.utc).isoformat()

                    con.execute(
                        "UPDATE job_history SET state = 'stopped', ended_at = ?, "
                        "end_reason = ?, walltime_used = ?, pbs_exit_code = ?, "
                        "error_summary = ?, raw_pbs_stats = ?, "
                        "tokens_served = ?, prompt_tokens = ?, completion_tokens = ?, "
                        "request_count = ? "
                        "WHERE jobid_short = ? AND id = "
                        "(SELECT MAX(id) FROM job_history WHERE jobid_short = ?)",
                        (now_str, end_reason, walltime_used, pbs_exit_code,
                         error_summary, raw_pbs_stats,
                         prompt_tok + completion_tok, prompt_tok, completion_tok,
                         req_count, jobid_short, jobid_short),
                    )
                    con.commit()
                    self._mirror_job(con, jobid_short)
                finally:
                    con.close()
        except Exception as e:
            log.warning("job_history finalize failed (non-fatal): %s", e)

    def job_group(self, jobid_short: str) -> str | None:
        """Owning group of a worker job from job_history (latest row), or None.
        v0.3.44: ownership of FINISHED jobs for the per-worker admin routes."""
        con = self._connect()
        try:
            row = con.execute("SELECT group_name FROM job_history WHERE jobid_short = ? "
                              "ORDER BY id DESC LIMIT 1", (str(jobid_short),)).fetchone()
            return row[0] if row else None
        finally:
            con.close()

    def get_job_history(self, *, group: str | None = None,
                        model: str | None = None, state: str | None = None,
                        limit: int = 100) -> list[dict]:
        """Query job history with optional filters."""
        where, args = [], []
        if group:
            where.append("group_name = ?"); args.append(group)
        if model:
            where.append("model = ?"); args.append(model)
        if state:
            where.append("state = ?"); args.append(state)
        where_sql = f"WHERE {' AND '.join(where)}" if where else ""
        con = self._connect()
        try:
            cur = con.execute(
                f"SELECT * FROM job_history {where_sql} "
                f"ORDER BY started_at DESC LIMIT ?",
                args + [limit],
            )
            cols = [c[0] for c in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]
        finally:
            con.close()


# ---------------------------------------------------------------------------

_TAIL_KEEP = 128 * 1024   # keep this much of the stream tail for usage frames
_HEAD_KEEP = 64 * 1024    # and this much head (Anthropic message_start)


@dataclass
class UsageCounts:
    prompt: int = 0
    completion: int = 0
    cached: int = 0
    found: bool = False


class UsageScanner:
    """Feed it the raw response bytes; call finish() when the stream ends."""

    def __init__(self, db: UsageDB, *, user: str, group: str,
                 token_prefix: str, model: str, jobid: str = "",
                 requested_model: str | None = None):
        self.db = db
        self.user = user
        self.group = group
        self.token_prefix = token_prefix
        self.model = model
        self.jobid = jobid
        self.requested_model = requested_model
        self._head = bytearray()
        self._tail = bytearray()
        self._started = time.monotonic()
        self._done = False

    def feed(self, chunk: bytes) -> None:
        if len(self._head) < _HEAD_KEEP:
            self._head.extend(chunk[: _HEAD_KEEP - len(self._head)])
        self._tail.extend(chunk)
        if len(self._tail) > _TAIL_KEEP:
            del self._tail[: len(self._tail) - _TAIL_KEEP]

    def finish(self, status: int) -> None:
        if self._done:
            return
        self._done = True
        try:
            c = self._extract()          # pure CPU on <=~64 KB, stays inline
        except Exception as e:
            log.warning("usage scan failed (non-fatal): %s", e)
            return
        kw = dict(
            user=self.user, group=self.group,
            token_prefix=self.token_prefix, model=self.model,
            prompt_tokens=c.prompt, completion_tokens=c.completion,
            cached_tokens=c.cached,
            latency_ms=int((time.monotonic() - self._started) * 1000),
            status=status,
            jobid=self.jobid,
            requested_model=self.requested_model,
        )
        # Phase 0 (2026-09-06): the SQLite INSERT+COMMIT is synchronous and
        # lock-guarded. Called from the async proxy path it stalled the whole
        # event loop — every concurrent stream — on every request completion.
        # Invisible at 4 users, fatal at 100+. Off-load to the default executor
        # when a loop is running; fall back to inline (tests, CLI) otherwise.
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is None:
            try:
                self.db.record(**kw)
            except Exception as e:
                log.warning("usage record failed (non-fatal): %s", e)
            return
        inc = getattr(self.db, "_pending_inc", None)
        dec = getattr(self.db, "_pending_dec", None)
        if inc:
            inc()
        fut = loop.run_in_executor(None, lambda: self.db.record(**kw))
        def _done(f):
            if dec:
                dec()
            exc = f.exception()
            if exc is not None:
                log.warning("usage record failed (non-fatal): %s", exc)
        fut.add_done_callback(_done)

    # -------- extraction ---------------------------------------------------

    def _extract(self) -> UsageCounts:
        text = (bytes(self._head) + b"\n" + bytes(self._tail)).decode("utf-8", "replace")
        stripped = text.lstrip()
        # Plain JSON body (non-streaming)
        if stripped.startswith("{"):
            try:
                body = json.loads(bytes(self._tail).decode("utf-8", "replace")
                                  if len(self._tail) < _TAIL_KEEP else stripped)
                return self._from_usage_obj(body.get("usage") or {})
            except json.JSONDecodeError:
                pass
        # SSE: walk data: lines, keep the LAST counts seen for each field.
        counts = UsageCounts()
        for m in re.finditer(r"^data:\s*(\{.*)$", text, re.MULTILINE):
            try:
                obj = json.loads(m.group(1))
            except json.JSONDecodeError:
                continue
            # Anthropic typed events FIRST — they carry partial usage
            # (message_start: input side; message_delta: output side) and
            # must MERGE, not replace each other.
            typ = obj.get("type")
            if typ == "message_start":
                mu = (obj.get("message") or {}).get("usage") or {}
                if "input_tokens" in mu:
                    counts.prompt = int(mu.get("input_tokens") or 0)
                    counts.cached = int(mu.get("cache_read_input_tokens") or 0)
                    counts.found = True
                continue
            if typ == "message_delta":
                du = obj.get("usage") or {}
                if "output_tokens" in du:
                    counts.completion = int(du.get("output_tokens") or 0)
                    counts.found = True
                continue
            # Generic (OpenAI) usage chunk: complete object, replace wholesale.
            u = obj.get("usage")
            if isinstance(u, dict):
                got = self._from_usage_obj(u)
                if got.found:
                    counts = got
        return counts

    @staticmethod
    def _from_usage_obj(u: dict) -> UsageCounts:
        c = UsageCounts()
        if not isinstance(u, dict) or not u:
            return c
        # OpenAI naming
        if "prompt_tokens" in u or "completion_tokens" in u:
            c.prompt = int(u.get("prompt_tokens") or 0)
            c.completion = int(u.get("completion_tokens") or 0)
            details = u.get("prompt_tokens_details") or {}
            c.cached = int((details or {}).get("cached_tokens") or 0)
            c.found = True
        # Anthropic naming
        elif "input_tokens" in u or "output_tokens" in u:
            c.prompt = int(u.get("input_tokens") or 0)
            c.completion = int(u.get("output_tokens") or 0)
            c.cached = int(u.get("cache_read_input_tokens") or 0)
            c.found = True
        return c
