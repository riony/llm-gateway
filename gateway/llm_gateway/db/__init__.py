"""Phase 1 durable state layer — Postgres mirror behind a non-blocking writer.

Design rules (plan §12a invariants, §9 "DB is the new SPOF"):
  * DISABLED unless [postgres].dsn is set. Every public method is a no-op then.
  * NEVER on the request path. Writes are enqueued; one background task drains
    the queue with its own connection. DB slowness or outage cannot stall the
    event loop or a stream. Queue full -> the write is DROPPED and counted
    (dual-write means the file store still has it), never blocked.
  * "DB unreachable" and "DB says nothing" are different states. The writer
    exposes `connected` + drop/error counters for /health and /metrics.
  * Schema is applied idempotently by migrate() (sync, psycopg) — used by the
    CLI and at gateway startup.
"""
from __future__ import annotations
import asyncio, json, logging, threading, time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

log = logging.getLogger("llm_gateway.db")
SCHEMA = Path(__file__).with_name("schema.sql")


def audit_hash(entry: dict) -> str:
    """Stable identity of one audit line: sha256 of its canonical JSON. The same
    function serves the live mirror and the backfill, so they dedupe against each other."""
    import hashlib
    return hashlib.sha256(json.dumps(entry, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def audit_row(entry: dict) -> tuple:
    """(sql, params) for one token_audit insert; idempotent on src_hash."""
    h = audit_hash(entry); e = dict(entry)
    return ("""insert into token_audit (ts, action, actor, username, prefix, details, src_hash)
               values (%s,%s,%s,%s,%s,%s::jsonb,%s) on conflict (src_hash) where src_hash is not null do nothing""",
            (e.pop("ts", None) or time.strftime("%Y-%m-%dT%H:%M:%S%z"), e.pop("action", "?"),
             e.pop("actor", "?"), e.pop("user", None), e.pop("prefix", None), json.dumps(e), h))


def migrate(dsn: str) -> int:
    """Apply schema.sql idempotently; returns the schema version. Sync — run
    from the CLI or startup, never from a request handler."""
    import psycopg
    with psycopg.connect(dsn, autocommit=True) as con:
        con.execute(SCHEMA.read_text())
        return con.execute("select max(version) from schema_version").fetchone()[0]


@dataclass
class PgWriter:
    dsn: str
    queue_max: int = 10_000
    gateway_id: str = ""
    # Idle liveness: an open socket says nothing about a dead server. Found by
    # the primary-loss drill (2026-09-06): the standby reported connected=True
    # for the whole outage because it had nothing to write. Ping when idle.
    ping_seconds: float = 15.0
    noop: int = 0          # executes that affected 0 rows (ON CONFLICT DO NOTHING hits)
    # v0.3.21 per-table enqueue accounting (2026-09-09: 203 contiguous usage rows
    # vanished between record() and the DB with every counter at 0 — nothing here
    # could say whether they were ever handed to the writer). Every silent return
    # in _put is now counted and logged; enqueued[table] lets parity be reconciled
    # against what the writer actually received.
    enqueued: dict = field(default_factory=dict)
    skipped_not_ready: int = 0

    @property
    def src_gateway(self) -> str:
        """Stable writer identity for src ids: the host part of gateway_id
        (gateway_id itself is host.pid and changes every restart)."""
        import socket
        return (self.gateway_id.rsplit(".", 1)[0] if self.gateway_id else socket.gethostname()) or socket.gethostname()
    connected: bool = False
    dropped: int = 0
    errors: int = 0
    written: int = 0
    _q: "asyncio.Queue | None" = field(default=None, repr=False)
    _task: "asyncio.Task | None" = field(default=None, repr=False)
    _loop: "asyncio.AbstractEventLoop | None" = field(default=None, repr=False)
    _loop_thread: int = 0
    _stop: bool = False

    @property
    def enabled(self) -> bool:
        return bool(self.dsn)

    # ---- lifecycle ---------------------------------------------------------
    async def start(self) -> None:
        if not self.enabled:
            log.info("postgres mirror disabled (no [postgres].dsn)")
            return
        self._q = asyncio.Queue(maxsize=self.queue_max)
        self._loop = asyncio.get_running_loop(); self._loop_thread = threading.get_ident()
        self._task = asyncio.create_task(self._drain(), name="pg_writer")

    async def stop(self, timeout: float = 15.0) -> None:
        """Never blocks: a full queue with a dead consumer must not hang
        shutdown (found by test_queue_full… — put() on a full queue waits forever)."""
        if self._task is None:
            return
        self._stop = True
        try:
            self._q.put_nowait(None)                 # sentinel, if there is room
        except asyncio.QueueFull:
            pass                                     # consumer is not draining; cancel below
        try:
            await asyncio.wait_for(self._task, timeout=timeout)
        except (asyncio.TimeoutError, asyncio.CancelledError, Exception):
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
        self.connected = False

    def status(self) -> dict:
        return {"enabled": self.enabled, "connected": self.connected,
                "queued": (self._q.qsize() if self._q else 0),
                "written": self.written, "noop": self.noop, "dropped": self.dropped, "errors": self.errors,
                "skipped_not_ready": self.skipped_not_ready, "enqueued": dict(self.enqueued)}

    # ---- enqueue (request path: O(1), never awaits the DB) ----------------
    def _put(self, sql: str, params: tuple, _table: str = "?") -> None:
        if self._stop:
            # v0.3.28: a put after stop() would sit in a queue nobody drains —
            # a silent loss. Count it like any other skipped write and say so.
            self.skipped_not_ready += 1
            log.warning("pg mirror: %s write arrived after the writer stopped — LOST (parity will show it)", _table)
            return
        if not self.enabled or self._q is None:
            # SILENT-SKIP RULE: a write that never reaches the queue must be visible.
            self.skipped_not_ready += 1
            if self.skipped_not_ready in (1, 10, 100) or self.skipped_not_ready % 1000 == 0:
                log.warning("pg mirror: write skipped — writer not started/disabled "
                            "(enabled=%s queue=%s) — %d so far", self.enabled, self._q is not None, self.skipped_not_ready)
            return
        # asyncio.Queue is NOT thread-safe. UsageDB.record runs in the default
        # executor (Phase 0), so hop to the loop thread when called from elsewhere.
        if self._loop is not None and threading.get_ident() != self._loop_thread:
            self._loop.call_soon_threadsafe(self._put, sql, params, _table)
            return
        try:
            self._q.put_nowait((sql, params))
            self.enqueued[_table] = self.enqueued.get(_table, 0) + 1
        except asyncio.QueueFull:
            self.dropped += 1
            if self.dropped in (1, 10, 100, 1000) or self.dropped % 10_000 == 0:
                log.warning("pg mirror queue full — dropped %d writes so far (file store still authoritative)", self.dropped)

    def record_usage(self, *, ts: int, user: str, group: str, token_prefix: str, model: str,
                     prompt_tokens: int, completion_tokens: int, cached_tokens: int,
                     latency_ms: int, status: int, jobid: str, requested_model: Optional[str],
                     src_id: Optional[int] = None) -> None:
        self._put("""insert into usage (ts, username, grp, token_prefix, model, prompt_tokens,
                     completion_tokens, cached_tokens, latency_ms, status, jobid, requested_model, src_gateway, src_id)
                     values (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                     on conflict (src_gateway, src_id) where src_id is not null do nothing""",
                  (ts, user, group, token_prefix, model, prompt_tokens, completion_tokens,
                   cached_tokens, latency_ms, status, jobid, requested_model, self.src_gateway, src_id),
                  _table="usage")

    JOB_HISTORY_COLS = ("jobid","jobid_short","group_name","pbs_project","model","served_name","host","state",
                        "started_at","ended_at","end_reason","walltime_used","tokens_served","prompt_tokens",
                        "completion_tokens","request_count","gpu_count","gpu_memory_util","error_summary",
                        "pbs_exit_code","raw_pbs_stats")

    def upsert_job_history(self, row: dict, src_id: int) -> None:
        """Mirror one job_history row (insert or full update) keyed by (src_gateway, src_id).
        Called after every SQLite write in record_job_event / finalize_job."""
        cols = self.JOB_HISTORY_COLS
        sets = ", ".join(f"{c}=excluded.{c}" for c in cols)
        self._put(f"""insert into job_history ({', '.join(cols)}, src_gateway, src_id)
                      values ({', '.join(['%s']*len(cols))}, %s, %s)
                      on conflict (src_gateway, src_id) where src_id is not null do update set {sets}""",
                  tuple(row.get(c) for c in cols) + (self.src_gateway, src_id))

    def upsert_token(self, rec: Any) -> None:
        self._put("""insert into tokens (prefix, hash, username, grp, role, label, allowed_models, created_at, revoked_at, updated_at)
                     values (%s,%s,%s,%s,%s,%s,%s::jsonb,%s,%s,now())
                     on conflict (prefix) do update set hash=excluded.hash, username=excluded.username, grp=excluded.grp,
                       role=excluded.role, label=excluded.label, allowed_models=excluded.allowed_models,
                       revoked_at=excluded.revoked_at, updated_at=now()""",
                  (rec.prefix, rec.hash, rec.user, rec.group, rec.role, rec.label,
                   json.dumps(list(getattr(rec, "allowed_models", []) or [])), rec.created_at, rec.revoked_at))

    def audit(self, entry: dict) -> None:
        self._put(*audit_row(entry))

    def upsert_worker(self, w: Any, *, source: str = "mirror") -> None:
        """source='mirror': copied from the shared storage registry by refresh() — must NOT
        overwrite a row the worker registered itself. source='self': the worker's
        own POST — authoritative, refreshes heartbeat_at."""
        guard = "" if source == "self" else " where workers.source = 'mirror'"
        self._put(f"""insert into workers (reg_file, jobid, model, served_model_name, host, port, state, started_at,
                     last_activity, idle_timeout_minutes, walltime_seconds, grp, source, heartbeat_at, updated_at)
                     values (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,now(),now())
                     on conflict (reg_file) do update set state=excluded.state, host=excluded.host, port=excluded.port,
                       last_activity=excluded.last_activity, grp=excluded.grp, source=excluded.source,
                       heartbeat_at=now(), updated_at=now(){guard}""",
                  (w.reg_file or f"{w.jobid.split('.')[0]}.json", w.jobid, w.model, w.served_model_name,
                   w.host, int(w.port or 0), w.state, w.started_at, w.last_activity,
                   int(w.idle_timeout_minutes), int(w.walltime_seconds or 0), w.group, source))

    def delete_worker(self, reg_file: str) -> None:
        self._put("delete from workers where reg_file = %s", (reg_file,))

    # ---- drain task --------------------------------------------------------
    async def _drain(self) -> None:
        import psycopg
        backoff = 1.0
        while not self._stop:
            try:
                async with await psycopg.AsyncConnection.connect(
                        self.dsn, autocommit=True, application_name=f"llm-gateway:{self.gateway_id}",
                        connect_timeout=10, keepalives=1, keepalives_idle=30,
                        keepalives_interval=10, keepalives_count=3) as con:
                    self.connected = True; backoff = 1.0
                    log.info("pg mirror connected")
                    while True:
                        try:
                            item = await asyncio.wait_for(self._q.get(), timeout=self.ping_seconds)
                        except asyncio.TimeoutError:
                            await con.execute("select 1")       # idle ping; raises if the server is gone
                            continue
                        if item is None:
                            return
                        sql, params = item
                        try:
                            cur = await con.execute(sql, params)
                            if cur.rowcount == 0:
                                self.noop += 1          # conflict clause swallowed it — not a write
                            else:
                                self.written += 1
                        except psycopg.errors.Error as e:      # bad row: log, drop, keep going
                            self.errors += 1
                            log.warning("pg mirror write failed (dropped): %s", str(e).splitlines()[0])
                            if con.closed:
                                raise
            except asyncio.CancelledError:
                return
            except Exception as e:
                self.connected = False
                self.errors += 1
                log.warning("pg mirror disconnected (%s) — retrying in %.0fs; writes keep queueing", e, backoff)
                await asyncio.sleep(backoff); backoff = min(backoff * 2, 30)
        self.connected = False
