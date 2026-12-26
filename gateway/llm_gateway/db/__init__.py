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


# Token-sync repair (2026-11): the ONE token upsert, shared by the live mirror, the token
# reconciler and pg-backfill. A prefix's identity (its hash) is never rewritten: a different
# hash updates nothing (I9, reported by the reconciler as a conflict). A revocation already in
# Postgres is never cleared (I3, monotone): coalesce keeps it.
TOKEN_UPSERT_SQL = """insert into tokens (prefix, hash, username, grp, role, label, allowed_models, created_at, revoked_at, updated_at)
    values (%s,%s,%s,%s,%s,%s,%s::jsonb,%s,%s,now())
    on conflict (prefix) do update set username=excluded.username, grp=excluded.grp, role=excluded.role,
      label=excluded.label, allowed_models=excluded.allowed_models, created_at=excluded.created_at,
      revoked_at=coalesce(tokens.revoked_at, excluded.revoked_at), updated_at=now()
    where tokens.hash = excluded.hash"""
# The reconciler's variant also skips a row the live path changed after its snapshot time T0.
TOKEN_UPSERT_SQL_AT = TOKEN_UPSERT_SQL + " and tokens.updated_at <= %s"


def token_params(rec: Any) -> tuple:
    """Parameters for TOKEN_UPSERT_SQL from a TokenRecord (or anything with its fields)."""
    return (rec.prefix, rec.hash, rec.user, rec.group, rec.role, rec.label,
            json.dumps(list(getattr(rec, "allowed_models", []) or [])), rec.created_at, rec.revoked_at)


_MIGRATE_LOCK = "llmgw:migrate"
MIGRATE_WAIT_SECONDS = 60
# Lock-wait limit for each statement of a schema run (not a deadline for the run or for
# start-up). Statements such as ALTER TABLE ... ADD COLUMN IF NOT EXISTS take their table
# lock at every run, even when nothing changes; behind a long transaction they would wait
# without end (start-up awaits migrate(), so the gateway would never listen) and, while
# queued, block other sessions' use of that table (AD follow-up item 1).
SCHEMA_LOCK_WAIT_SECONDS = 5


def _schema_sql() -> str:
    """schema.sql as one implicit transaction whose lock waits are bounded. SET LOCAL ends
    with that transaction, applied or rolled back, so the connection's own settings are
    back in force for whatever runs on it next."""
    return f"SET LOCAL lock_timeout = '{int(SCHEMA_LOCK_WAIT_SECONDS)}s';\n" + SCHEMA.read_text()


def migrate(dsn: str) -> int:
    """Apply schema.sql idempotently; returns the schema version. Sync — run
    from the CLI or startup, never from a request handler.

    One run of the file at a time across processes (a session advisory lock, waited for at
    most MIGRATE_WAIT_SECONDS here; PgWriter's apply on connect skips while another run holds
    it): two concurrent runs of the file deadlock on lock upgrades, and one of them failed
    every time (CREATE INDEX IF NOT EXISTS keeps a ShareLock to the end of the run, a later
    ALTER TABLE wants AccessExclusive; found by the AD C3 tests,
    test_two_concurrent_migrations_are_idempotent). A table lock the run cannot get within
    SCHEMA_LOCK_WAIT_SECONDS fails it, all or nothing (start-up logs it and goes on; the
    scheme guard keeps the scheme off while v15 is missing)."""
    import psycopg
    with psycopg.connect(dsn, autocommit=True) as con:
        con.execute(f"set lock_timeout = '{int(MIGRATE_WAIT_SECONDS)}s'")
        con.execute("select pg_advisory_lock(hashtextextended(%s, 0))", (_MIGRATE_LOCK,))
        con.execute("reset lock_timeout")
        try:
            con.execute(_schema_sql())
            return con.execute("select max(version) from schema_version").fetchone()[0]
        finally:
            try:
                con.execute("select pg_advisory_unlock(hashtextextended(%s, 0))", (_MIGRATE_LOCK,))
            except Exception:
                pass                                    # closing the connection releases it too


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
                     src_id: Optional[int] = None, request_id: Optional[str] = None,
                     usage_quality: Optional[str] = None, stream: Optional[bool] = None,
                     finish_reason: Optional[str] = None, error_class: Optional[str] = None,
                     timings: Optional[dict] = None) -> None:
        t = timings or {}
        self._put("""insert into usage (ts, username, grp, token_prefix, model, prompt_tokens,
                     completion_tokens, cached_tokens, latency_ms, status, jobid, requested_model, src_gateway, src_id,
                     request_id, usage_quality, stream, finish_reason, error_class,
                     t_boot_ready_ms, t_dispatched_ms, t_first_byte_ms, t_first_output_ms, t_last_output_ms, t_closed_ms)
                     values (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                     on conflict (src_gateway, src_id) where src_id is not null do nothing""",
                  (ts, user, group, token_prefix, model, prompt_tokens, completion_tokens,
                   cached_tokens, latency_ms, status, jobid, requested_model, self.src_gateway, src_id,
                   request_id, usage_quality, stream, finish_reason, error_class,
                   t.get("boot_ready"), t.get("dispatched"), t.get("first_byte"), t.get("first_output"),
                   t.get("last_output"), t.get("closed")),
                  _table="usage")

    def record_estimate(self, *, ts: int, group: str, user: str, model: str, tokens: int,
                        src_id: Optional[int], request_id: Optional[str] = None) -> None:
        """v0.3.66: mirror one request-priority estimate (SQLite priority_estimates rowid
        = src_id), so another gateway's shared read counts it once."""
        self._put("""insert into priority_estimates (ts, grp, username, model, tokens, src_gateway, src_id, request_id)
                     values (%s,%s,%s,%s,%s,%s,%s,%s)
                     on conflict (src_gateway, src_id) where src_id is not null do nothing""",
                  (ts, group, user, model, int(tokens), self.src_gateway, src_id, request_id),
                  _table="priority_estimates")

    def record_job_identity(self, *, jobid_short: str, group: str, account: str, key_id: str,
                            claim_id: str, gateway_id: str) -> None:
        """v0.4.0 (schema v7): the identity a job was submitted as. First write wins: a
        row is never rewritten, so no later config can change which account owns a job."""
        self._put("""insert into job_identities (jobid_short, grp, account, key_id, claim_id, gateway_id)
                     values (%s,%s,%s,%s,%s,%s) on conflict (jobid_short) do nothing""",
                  (jobid_short, group, account, key_id, claim_id, gateway_id), _table="job_identities")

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
        self._put(TOKEN_UPSERT_SQL, token_params(rec), _table="tokens")

    def audit(self, entry: dict) -> None:
        self._put(*audit_row(entry))

    def upsert_worker(self, w: Any, *, source: str = "mirror") -> None:
        """source='mirror': copied from the shared storage registry by refresh() — must NOT
        overwrite a row the worker registered itself. source='self': the worker's
        own POST — authoritative, refreshes heartbeat_at.

        v0.3.63 (2026-10-07): started_at / walltime_seconds are refreshed too.
        They were insert-only, so a REQUEUED job (worker_multi re-runs, new
        STARTED_AT) kept the pre-requeue values in the DB forever — job 68707
        restarted 2026-09-30, the DB still said 2026-09-19, and in enforce mode
        the replacement loop read the stale row and submitted successors against
        an expiry that had already passed: 80 duplicates queued 10-03..10-07.
        Empty/zero incoming values never clobber (an old-schema worker without
        them keeps whatever is known)."""
        guard = "" if source == "self" else " where workers.source = 'mirror'"
        # v0.3.64: priority_scheduling (schema v5) -- the worker says it was launched with
        # --enable-priority-scheduling; the gateway sends levels only to such workers.
        # B2a: worker_key (schema v10) -- the worker enforces its per-job key.
        self._put(f"""insert into workers (reg_file, jobid, model, served_model_name, host, port, state, started_at,
                     last_activity, idle_timeout_minutes, walltime_seconds, grp, source, priority_scheduling,
                     worker_key, heartbeat_at, updated_at)
                     values (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,now(),now())
                     on conflict (reg_file) do update set state=excluded.state, host=excluded.host, port=excluded.port,
                       started_at=case when excluded.started_at is not null and excluded.started_at <> ''
                                       then excluded.started_at else workers.started_at end,
                       walltime_seconds=case when excluded.walltime_seconds > 0
                                             then excluded.walltime_seconds else workers.walltime_seconds end,
                       last_activity=excluded.last_activity, grp=excluded.grp, source=excluded.source,
                       priority_scheduling=excluded.priority_scheduling,
                       worker_key=excluded.worker_key,
                       heartbeat_at=now(), updated_at=now(){guard}""",
                  (w.reg_file or f"{w.jobid.split('.')[0]}.json", w.jobid, w.model, w.served_model_name,
                   w.host, int(w.port or 0), w.state, w.started_at, w.last_activity,
                   int(w.idle_timeout_minutes), int(w.walltime_seconds or 0), w.group, source,
                   getattr(w, "priority_scheduling", False) is True,
                   getattr(w, "worker_key", False) is True))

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
                    # v0.3.64: apply the (idempotent) schema on every connect, so a column
                    # added while the server was unreachable at start-up exists before
                    # the first write that names it (else every such write is dropped).
                    # Bounded lock waits, scoped to the schema run (_schema_sql): the writes
                    # below run with this connection's own settings.
                    try:
                        cur = await con.execute("select pg_try_advisory_lock(hashtextextended(%s, 0))",
                                                (_MIGRATE_LOCK,))
                        if (await cur.fetchone())[0]:       # else another run is applying the same file
                            try:
                                await con.execute(_schema_sql())
                            finally:
                                await con.execute("select pg_advisory_unlock(hashtextextended(%s, 0))",
                                                  (_MIGRATE_LOCK,))
                        else:
                            log.info("pg mirror: schema apply on connect skipped: another run holds the lock")
                    except Exception as e:                  # read-only server, permissions
                        log.warning("pg mirror: schema apply on connect failed: %s", type(e).__name__)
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
