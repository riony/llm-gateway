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
import contextlib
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
    requested_model TEXT,                     -- v4: alias the client sent (null for direct calls)
    -- v0.4.2 portal foundation (the internal user-platform plan). NULL on rows written
    -- before it = unknown, never recovered. Timings are ms after t_received (the request
    -- body fully read), each an event, so every interval has one origin.
    request_id      TEXT,                     -- the x-request-id the client got
    usage_quality   TEXT,                     -- reported | unreported (no usage block in the response)
    stream          INTEGER,                  -- 1 = SSE stream, 0 = one body
    finish_reason   TEXT,                     -- OpenAI finish_reason / Anthropic stop_reason, last seen
    error_class     TEXT,                     -- ok | client_closed | upstream | unavailable | client_error | server_error
    t_boot_ready_ms   INTEGER,                -- a ready worker existed (0 when one already did)
    t_dispatched_ms   INTEGER,                -- request written to the worker
    t_first_byte_ms   INTEGER,                -- first upstream response byte (may be a heartbeat)
    t_first_output_ms INTEGER,                -- first chunk with generated content (streams only; an estimate from chunk timing)
    t_last_output_ms  INTEGER,                -- last response byte
    t_closed_ms       INTEGER                 -- the request was accounted (the row's latency_ms)
);
CREATE INDEX IF NOT EXISTS idx_usage_ts    ON usage(ts);
CREATE INDEX IF NOT EXISTS idx_usage_reqid ON usage(request_id);
CREATE INDEX IF NOT EXISTS idx_usage_grp   ON usage(grp, ts);
CREATE INDEX IF NOT EXISTS idx_usage_user  ON usage(user, ts);
CREATE INDEX IF NOT EXISTS idx_usage_jobid ON usage(jobid, ts);

-- v0.3.64 request priority: estimated cost of requests whose response reported no
-- usage (a stream without include_usage, a disconnect). Kept apart from measured
-- usage so reports and billing never see estimates; the priority tracker reads it
-- record by record, so a hand-over keeps them.
CREATE TABLE IF NOT EXISTS priority_estimates (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    ts      INTEGER NOT NULL,
    grp     TEXT NOT NULL,
    user    TEXT NOT NULL,
    model   TEXT NOT NULL,
    tokens  INTEGER NOT NULL,           -- weighted tokens, as the tracker scores them
    request_id TEXT                     -- the request (usage.request_id); one record per request counts
);
CREATE INDEX IF NOT EXISTS idx_prio_est_ts ON priority_estimates(ts);

-- v0.4.0 per-group submit identity: the account/key/claim a PBS job was submitted as
-- (jobs of groups with submit_mode = "identity" only). First write wins.
CREATE TABLE IF NOT EXISTS job_identities (
    jobid_short  TEXT PRIMARY KEY,
    grp          TEXT NOT NULL,
    account      TEXT NOT NULL,
    key_id       TEXT NOT NULL,
    claim_id     TEXT NOT NULL,
    gateway_id   TEXT NOT NULL DEFAULT '',
    submitted_at INTEGER NOT NULL
);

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


# v0.4.2: columns added by the portal foundation, in insert order (migration + record()).
_V042_COLUMNS = (("request_id", "TEXT"), ("usage_quality", "TEXT"), ("stream", "INTEGER"),
                 ("finish_reason", "TEXT"), ("error_class", "TEXT"),
                 ("t_boot_ready_ms", "INTEGER"), ("t_dispatched_ms", "INTEGER"), ("t_first_byte_ms", "INTEGER"),
                 ("t_first_output_ms", "INTEGER"), ("t_last_output_ms", "INTEGER"), ("t_closed_ms", "INTEGER"))
_TIMING_EVENTS = ("boot_ready", "dispatched", "first_byte", "first_output", "last_output", "closed")


def error_class_for(status: int) -> str:
    """The user-facing class of a recorded status (the internal user-platform plan)."""
    s = int(status or 0)
    if s == 499:
        return "client_closed"
    if s in (502, 504):
        return "upstream"
    if s == 503:
        return "unavailable"
    if 200 <= s < 400:
        return "ok"
    if 400 <= s < 500:
        return "client_error"
    return "server_error"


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
        self._wcon: sqlite3.Connection | None = None      # the write connection, opened at the first write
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
            if cols:
                for name, typ in _V042_COLUMNS:
                    if name not in cols:
                        con.execute(f"ALTER TABLE usage ADD COLUMN {name} {typ}")
            # B4 follow-up: an estimate names its request, so a scorer counts one record per request
            ecols = [r[1] for r in con.execute("PRAGMA table_info(priority_estimates)")]
            if ecols and "request_id" not in ecols:
                con.execute("ALTER TABLE priority_estimates ADD COLUMN request_id TEXT")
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
        """A short connection: readers, and the job-history and job-identity writes. v0.8.1:
        synchronous=FULL, so those writes are on disk at their commit too, not only at the next
        usage commit or checkpoint (no effect on readers)."""
        con = sqlite3.connect(self.path, timeout=5.0)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=FULL")
        return con

    def _writer(self) -> sqlite3.Connection:
        """The one write connection, kept open (the caller holds self._lock). A connection per
        write made each close, when it was the only one open, checkpoint the WAL and delete it:
        4 fsync and 2 unlink per write, which capped writes near 90/s and queued the readiness
        read behind the backlog in the default executor (B4, AD-20261103-02). synchronous=FULL
        syncs the WAL at every commit, so a row is on disk when record() returns, as it was after
        the old close."""
        if self._wcon is None:
            con = sqlite3.connect(self.path, timeout=5.0, check_same_thread=False)
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("PRAGMA synchronous=FULL")
            self._wcon = con
        return self._wcon

    def _write(self, sql: str, params: tuple) -> int:
        """One INSERT and COMMIT on the write connection; returns the rowid. A failed write
        drops the connection, so no open transaction is carried into the next write."""
        with self._lock:
            con = self._writer()
            try:
                cur = con.execute(sql, params)
                try:
                    rowid = cur.lastrowid
                finally:
                    cur.close()     # v0.8.1: inside the lock, not at dealloc after release
                con.commit()
                return rowid
            except BaseException:
                self._wcon = None
                with contextlib.suppress(Exception):
                    con.rollback()
                with contextlib.suppress(Exception):
                    con.close()
                raise

    def close(self) -> None:
        """Close the write connection (tests and tools; the gateway leaves it to process exit,
        v0.8.1). A later write reopens it."""
        with self._lock:
            con, self._wcon = self._wcon, None
        if con is not None:
            with contextlib.suppress(Exception):
                con.close()

    def record(self, *, user: str, group: str, token_prefix: str, model: str,
               prompt_tokens: int, completion_tokens: int, cached_tokens: int,
               latency_ms: int, status: int, jobid: str = "",
               requested_model: str | None = None,
               request_id: str | None = None, usage_quality: str | None = None,
               stream: bool | None = None, finish_reason: str | None = None,
               error_class: str | None = None, timings: dict | None = None) -> None:
        ts = int(time.time()); rowid = None
        t = timings or {}
        extra = (request_id, usage_quality, (None if stream is None else int(bool(stream))), finish_reason,
                 error_class, *(t.get(ev) for ev in _TIMING_EVENTS))
        try:
            rowid = self._write(
                "INSERT INTO usage (ts, user, grp, token_prefix, model, "
                "prompt_tokens, completion_tokens, cached_tokens, "
                "latency_ms, status, jobid, requested_model, "
                + ", ".join(n for n, _ in _V042_COLUMNS) + ") "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?" + ",?" * len(_V042_COLUMNS) + ")",
                (ts, user, group, token_prefix, model,
                 prompt_tokens, completion_tokens, cached_tokens,
                 latency_ms, status, jobid, requested_model, *extra))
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
                            requested_model=requested_model, src_id=rowid,
                            request_id=request_id, usage_quality=usage_quality,
                            stream=(None if stream is None else bool(stream)), finish_reason=finish_reason,
                            error_class=error_class, timings=t)

    def rows_after(self, after_id: int, since_epoch: int, limit: int = 20000) -> list[tuple]:
        """(id, ts, user, group, model, prompt, completion, cached, request_id, usage_quality)
        with id > after_id and
        ts >= since_epoch, ascending id: the priority tracker reads the ledger record by
        record (v0.3.64). The first read (after_id 0) starts at the window's first row."""
        con = self._connect()
        try:
            if after_id <= 0:
                r = con.execute("SELECT min(id) FROM usage WHERE ts >= ?", (int(since_epoch),)).fetchone()
                if not r or r[0] is None:
                    return []
                after_id = int(r[0]) - 1
            return [tuple(r) for r in con.execute(
                "SELECT id, ts, user, grp, model, prompt_tokens, completion_tokens, cached_tokens, "
                "request_id, usage_quality FROM usage WHERE id > ? AND ts >= ? ORDER BY id LIMIT ?",
                (int(after_id), int(since_epoch), int(limit))).fetchall()]
        finally:
            con.close()

    def record_estimate(self, *, group: str, user: str, model: str, tokens: int,
                        request_id: str | None = None) -> None:
        """One priority estimate (v0.3.64), never in usage reports. v0.3.66: mirrored to
        Postgres keyed by its rowid, like usage, so the other gateway counts it too."""
        ts = int(time.time())
        rowid = self._write("INSERT INTO priority_estimates (ts, grp, user, model, tokens, request_id) "
                            "VALUES (?,?,?,?,?,?)", (ts, group, user, model, int(tokens), request_id))
        pg = getattr(self, "pg", None)
        if pg is not None:
            pg.record_estimate(ts=ts, group=group, user=user, model=model, tokens=int(tokens), src_id=rowid,
                               request_id=request_id)

    def mirror_digest(self, since_epoch: int, cut_epoch: int) -> dict:
        """History readiness: (count, sum of rowids) of the usage and estimate rows with
        since <= ts <= cut -- what this host's Postgres mirror must hold (src_id = rowid)."""
        con = self._connect()
        try:
            return {key: tuple(int(v) for v in con.execute(
                        f"SELECT count(*), coalesce(sum(id), 0) FROM {table} WHERE ts >= ? AND ts <= ?",
                        (int(since_epoch), int(cut_epoch))).fetchone())
                    for key, table in (("usage", "usage"), ("estimates", "priority_estimates"))}
        finally:
            con.close()

    def estimates_count(self, since_epoch: int) -> int:
        """Local estimates in the window (the reconcile's denominator, v0.3.66)."""
        con = self._connect()
        try:
            return int(con.execute("SELECT count(*) FROM priority_estimates WHERE ts >= ?",
                                   (int(since_epoch),)).fetchone()[0])
        finally:
            con.close()

    def estimates_after(self, after_id: int, since_epoch: int, limit: int = 20000) -> list[tuple]:
        """(id, ts, group, user, model, tokens, request_id) with id > after_id and ts >= since_epoch."""
        con = self._connect()
        try:
            if after_id <= 0:
                r = con.execute("SELECT min(id) FROM priority_estimates WHERE ts >= ?",
                                (int(since_epoch),)).fetchone()
                if not r or r[0] is None:
                    return []
                after_id = int(r[0]) - 1
            return [tuple(r) for r in con.execute(
                "SELECT id, ts, grp, user, model, tokens, request_id FROM priority_estimates "
                "WHERE id > ? AND ts >= ? ORDER BY id LIMIT ?",
                (int(after_id), int(since_epoch), int(limit))).fetchall()]
        finally:
            con.close()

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

    def get_all_models_usage(self, since_epoch: int = 0,
                             until_epoch: int | None = None) -> list[dict]:
        """Per-model usage across all groups (for super admin)."""
        con = self._connect()
        try:
            if until_epoch is not None:
                cur = con.execute(
                    "SELECT model, grp as group_name, "
                    "  COUNT(*) as requests, "
                    "  SUM(prompt_tokens) as prompt, "
                    "  SUM(completion_tokens) as completion, "
                    "  AVG(latency_ms) as avg_latency "
                    "FROM usage WHERE ts >= ? AND ts < ? "
                    "GROUP BY model, grp "
                    "ORDER BY model, grp",
                    (since_epoch, until_epoch),
                )
            else:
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

    def get_all_users_usage(self, since_epoch: int = 0,
                            until_epoch: int | None = None) -> list[dict]:
        """Per-user usage across all groups (for super admin)."""
        con = self._connect()
        try:
            if until_epoch is not None:
                cur = con.execute(
                    "SELECT user as user, grp as group_name, "
                    "  COUNT(*) as requests, "
                    "  SUM(prompt_tokens) as prompt, "
                    "  SUM(completion_tokens) as completion, "
                    "  AVG(latency_ms) as avg_latency "
                    "FROM usage WHERE ts >= ? AND ts < ? "
                    "GROUP BY user, grp "
                    "ORDER BY grp, user",
                    (since_epoch, until_epoch),
                )
            else:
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

    # ---- scoped queries (v3: per-group / per-user / per-model) -----------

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
                                  since_epoch: int = 0,
                                  until_epoch: int | None = None) -> list[dict]:
        """Per-model breakdown for a group."""
        con = self._connect()
        try:
            if until_epoch is not None:
                cur = con.execute(
                    "SELECT model AS k, COUNT(*) AS requests, "
                    "SUM(prompt_tokens) AS prompt, "
                    "SUM(completion_tokens) AS completion, "
                    "SUM(cached_tokens) AS cached "
                    "FROM usage WHERE grp = ? AND ts >= ? AND ts < ? "
                    "GROUP BY model ORDER BY completion DESC",
                    (group, since_epoch, until_epoch),
                )
            else:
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
                                 since_epoch: int = 0,
                                 until_epoch: int | None = None) -> list[dict]:
        """Per-user breakdown for a group."""
        con = self._connect()
        try:
            if until_epoch is not None:
                cur = con.execute(
                    "SELECT user AS k, COUNT(*) AS requests, "
                    "SUM(prompt_tokens) AS prompt, "
                    "SUM(completion_tokens) AS completion, "
                    "SUM(cached_tokens) AS cached "
                    "FROM usage WHERE grp = ? AND ts >= ? AND ts < ? "
                    "GROUP BY user ORDER BY completion DESC",
                    (group, since_epoch, until_epoch),
                )
            else:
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

    @staticmethod
    def _scheme_where(scheme: bool | None) -> str:
        if scheme is True:
            return " AND substr(coalesce(token_prefix, ''), 1, 4) = 'lgu_'"
        if scheme is False:
            return " AND substr(coalesce(token_prefix, ''), 1, 4) <> 'lgu_'"
        return ""

    def get_user_usage(self, user: str, group: str,
                        since_epoch: int = 0,
                        scheme: bool | None = None) -> dict:
        """Usage for a specific user within a group (for /v1/me/usage)."""
        con = self._connect()
        try:
            cur = con.execute(
                "SELECT COUNT(*) AS requests, "
                "COALESCE(SUM(prompt_tokens), 0) AS prompt, "
                "COALESCE(SUM(completion_tokens), 0) AS completion, "
                "COALESCE(SUM(cached_tokens), 0) AS cached "
                "FROM usage WHERE user = ? AND grp = ? AND ts >= ?" + self._scheme_where(scheme),
                (user, group, since_epoch),
            )
            row = cur.fetchone()
            return {"requests": row[0], "prompt": row[1],
                    "completion": row[2], "cached": row[3]}
        finally:
            con.close()

    # v0.4.2 portal foundation: the columns the usage window aggregates, in one order for
    # the local ledger and the Postgres mirror (db.usage_read.read_user_rows).
    WINDOW_COLS = ("ts", "model", "requested_model", "token_prefix", "prompt_tokens", "completion_tokens",
                   "cached_tokens", "latency_ms", "status", "usage_quality", "error_class",
                   "t_dispatched_ms", "t_first_output_ms", "stream")

    GROUP_WINDOW_COLS = ("ts", "grp", "user", "model", "requested_model", "token_prefix", "prompt_tokens",
                         "completion_tokens", "cached_tokens", "latency_ms", "status", "usage_quality",
                         "error_class", "t_dispatched_ms", "t_first_output_ms", "stream")

    def user_rows(self, user: str, group: str, since: int, until: int,
                  limit: int = 200_000, scheme: bool | None = None) -> list[tuple]:
        """This host's rows of one (group, user) in [since, until), newest first, bounded."""
        con = self._connect()
        try:
            cur = con.execute(
                "SELECT " + ", ".join(self.WINDOW_COLS) + ", id FROM usage WHERE user = ? AND grp = ? "
                "AND ts >= ? AND ts < ?" + self._scheme_where(scheme) + " ORDER BY ts DESC LIMIT ?",
                (user, group, since, until, limit))
            return [tuple(r) for r in cur.fetchall()]      # WINDOW_COLS + (id,)
        finally:
            con.close()

    def group_rows(self, group: str, since: int, until: int, limit: int = 200_000) -> list[tuple]:
        """This host's rows of one group in [since, until), newest first, bounded."""
        con = self._connect()
        try:
            cur = con.execute(
                "SELECT " + ", ".join(self.GROUP_WINDOW_COLS) + ", id FROM usage WHERE grp = ? "
                "AND ts >= ? AND ts < ? ORDER BY ts DESC LIMIT ?", (group, since, until, limit))
            return [tuple(r) for r in cur.fetchall()]      # GROUP_WINDOW_COLS + (id,)
        finally:
            con.close()

    def all_groups_rows(self, since: int, until: int, limit: int = 200_000) -> list[tuple]:
        """This host's rows across all groups in [since, until), newest first, bounded."""
        con = self._connect()
        try:
            cur = con.execute(
                "SELECT " + ", ".join(self.GROUP_WINDOW_COLS) + ", id FROM usage "
                "WHERE ts >= ? AND ts < ? ORDER BY ts DESC LIMIT ?", (since, until, limit))
            return [tuple(r) for r in cur.fetchall()]      # GROUP_WINDOW_COLS + (id,)
        finally:
            con.close()

    def get_user_recent(self, user: str, group: str, limit: int = 20,
                        scheme: bool | None = None) -> list[dict]:
        """Recent requests for a user (for /v1/me/usage detail)."""
        con = self._connect()
        try:
            cur = con.execute(
                "SELECT model, prompt_tokens, completion_tokens, "
                "latency_ms, status, ts, requested_model, request_id "
                "FROM usage WHERE user = ? AND grp = ?" + self._scheme_where(scheme) + " "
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

    def record_job_identity(self, *, jobid_short: str, group: str, account: str, key_id: str,
                            claim_id: str, gateway_id: str) -> None:
        """v0.4.0: persist the identity a job was submitted as (first write wins) and
        mirror it to Postgres (schema v7) for the other gateway. Raises on a local write
        failure: the caller treats an unrecorded identity job as a failed submit."""
        with self._lock:
            con = self._connect()
            try:
                con.execute("INSERT OR IGNORE INTO job_identities (jobid_short, grp, account, key_id, claim_id, "
                            "gateway_id, submitted_at) VALUES (?,?,?,?,?,?,?)",
                            (jobid_short, group, account, key_id, claim_id, gateway_id, int(time.time())))
                con.commit()
            finally:
                con.close()
        pg = getattr(self, "pg", None)
        if pg is not None:
            try:
                pg.record_job_identity(jobid_short=jobid_short, group=group, account=account,
                                            key_id=key_id, claim_id=claim_id, gateway_id=gateway_id)
            except Exception as e:
                log.warning("pg mirror of job identity %s failed (non-fatal; SQLite has it): %s", jobid_short, e)

    def get_job_identity(self, jobid_short: str) -> dict | None:
        with self._lock:
            con = self._connect()
            try:
                cur = con.execute("SELECT jobid_short, grp, account, key_id, claim_id, gateway_id "
                                  "FROM job_identities WHERE jobid_short = ?", (jobid_short,))
                row = cur.fetchone()
            finally:
                con.close()
        if row is None:
            return None
        return dict(zip(("jobid_short", "grp", "account", "key_id", "claim_id", "gateway_id"), row))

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


# v0.4.2: a chunk that carries generated content (OpenAI delta.content / text, reasoning
# content, Anthropic content_block_delta). Heuristic on the raw bytes: TTFT is an estimate.
_OUTPUT_RE = re.compile(rb'"(content|text|reasoning_content|reasoning|arguments)"\s*:\s*"[^"]'
                        rb'|content_block_delta|"tool_calls"\s*:\s*\[\s*\{')
_EVENT_KEEP = 256 * 1024     # the largest partial SSE event kept for reassembly
_SSE_END = re.compile(rb"\r?\n\r?\n")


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
                 requested_model: str | None = None,
                 request_id: str = "", stream: bool | None = None):
        self.db = db
        # v0.4.2: the request's id and shape, plus event timings (ms after creation, which
        # is right after the body was read): mark() by the proxy, feed() for the bytes.
        self.request_id = request_id
        self.stream = stream
        self.timings: dict[str, int] = {}
        self.finish_reason: str | None = None
        self._evbuf: bytearray | None = None        # partial SSE event awaiting its blank line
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
        # v0.3.64: called once with (UsageCounts, status) when the request ends, on every
        # path that finishes it (the priority tracker releases its in-flight count here).
        # events / bytes_out let it estimate a response that reported no usage.
        self.on_finish = None
        self.forwarded = False          # set by the proxy when the request is handed to a worker
        self.events = 0
        self.done_events = 0
        self.bytes_out = 0

    def _saw_output(self, chunk: bytes) -> bool:
        """Generated content in this chunk, judged on COMPLETE SSE events (a field split
        across two network chunks is reassembled first; review of a5881e8, finding 5),
        or on the body so far for a non-SSE response. Bounded buffer."""
        if self._evbuf is None:
            self._evbuf = bytearray()
        self._evbuf.extend(chunk)
        if b"data:" not in self._evbuf and not self._evbuf.lstrip().startswith(b"data:"):
            # not (yet) SSE: a plain body -- decide on what we have, keep it bounded
            found = bool(_OUTPUT_RE.search(self._evbuf))
            if len(self._evbuf) > _EVENT_KEEP:
                del self._evbuf[:-_EVENT_KEEP]
            return found
        found = False
        while True:
            m = _SSE_END.search(self._evbuf)         # \n\n or \r\n\r\n (a delimiter may arrive in pieces)
            if m is None:
                break
            event = bytes(self._evbuf[:m.start()])
            del self._evbuf[:m.end()]
            if _OUTPUT_RE.search(event):
                found = True
        if len(self._evbuf) > _EVENT_KEEP:          # an endless event without a blank line
            found = found or bool(_OUTPUT_RE.search(self._evbuf))
            del self._evbuf[:-_EVENT_KEEP]
        return found

    def plain_body(self) -> bytes | None:
        """The whole response when it was one plain body (no SSE event) kept in full, else
        None: what an engine's error answer is checked against (rejections.py)."""
        if self.events or self.bytes_out > len(self._head):
            return None
        return bytes(self._head)

    def mark(self, event: str) -> None:
        """Record an event's time once (the first mark wins), ms after the scanner was made."""
        if event in _TIMING_EVENTS and event not in self.timings:
            self.timings[event] = int((time.monotonic() - self._started) * 1000)

    def feed(self, chunk: bytes) -> None:
        now_ms = int((time.monotonic() - self._started) * 1000)
        self.timings.setdefault("first_byte", now_ms)
        if "first_output" not in self.timings and self._saw_output(chunk):
            self.timings["first_output"] = now_ms
        self.timings["last_output"] = now_ms
        self.bytes_out += len(chunk)
        self.events += chunk.count(b"data:")
        self.done_events += chunk.count(b"[DONE]")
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
            self._notify(UsageCounts(), status)
            return
        self._notify(c, status)
        closed = int((time.monotonic() - self._started) * 1000)
        self.timings["closed"] = closed
        if self.stream is False:
            # one body: its first byte is its only output event; TTFT is not measured
            self.timings.pop("first_output", None)
        kw = dict(
            user=self.user, group=self.group,
            token_prefix=self.token_prefix, model=self.model,
            prompt_tokens=c.prompt, completion_tokens=c.completion,
            cached_tokens=c.cached,
            latency_ms=closed,
            status=status,
            jobid=self.jobid,
            requested_model=self.requested_model,
            request_id=self.request_id or None,
            usage_quality="reported" if c.found else "unreported",
            stream=self.stream,
            finish_reason=self.finish_reason,
            error_class=error_class_for(status),
            timings=dict(self.timings),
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

    def _notify(self, counts: "UsageCounts", status: int) -> None:
        cb = self.on_finish
        if cb is None:
            return
        try:
            cb(counts, status)
        except Exception as e:
            log.warning("usage on_finish hook failed (non-fatal): %s", e)

    # -------- extraction ---------------------------------------------------

    def _extract(self) -> UsageCounts:
        text = (bytes(self._head) + b"\n" + bytes(self._tail)).decode("utf-8", "replace")
        stripped = text.lstrip()
        # Plain JSON body (non-streaming)
        if stripped.startswith("{"):
            try:
                body = json.loads(bytes(self._tail).decode("utf-8", "replace")
                                  if len(self._tail) < _TAIL_KEEP else stripped)
                self._note_finish(body)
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
            self._note_finish(obj)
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

    def _note_finish(self, obj) -> None:
        """Keep the LAST finish/stop reason seen (OpenAI choices[].finish_reason, Anthropic
        stop_reason, including message_delta.delta.stop_reason)."""
        if not isinstance(obj, dict):
            return
        for ch in obj.get("choices") or []:
            fr = ch.get("finish_reason") if isinstance(ch, dict) else None
            if fr:
                self.finish_reason = str(fr)[:32]
        sr = obj.get("stop_reason") or (obj.get("delta") or {}).get("stop_reason") \
            if isinstance(obj.get("delta"), dict) else obj.get("stop_reason")
        if sr:
            self.finish_reason = str(sr)[:32]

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
