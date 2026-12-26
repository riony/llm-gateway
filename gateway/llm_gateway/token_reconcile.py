"""Token reconciler: converge the Postgres token mirror to the file store (token-sync repair, 2026-11).

The file store (tokens.json + tokens.json.audit) is authoritative for authentication; Postgres
is a mirror. CLI mutations never reached Postgres, and the live mirror can drop writes (queue
full, connection lost after dequeue, process exit). This module repairs that by reconciliation:

  * token state: every file token whose Postgres row is missing or differs is upserted with the
    shared guarded statement (db.TOKEN_UPSERT_SQL_AT): the hash (identity) is never rewritten,
    a Postgres revocation is never cleared, and a row the live path changed after this pass's
    snapshot time T0 is left alone;
  * resurrection guard: a token revoked in Postgres but active in the file (a file restored from
    an older copy) has the revocation re-applied to the FILE, with Postgres's revoked_at, after
    an exact identity re-check under the file lock;
  * audit delivery: file lines at or after `token_audit_since` (and older than a short grace)
    whose audit_hash is absent from token_audit are inserted with db.audit_row(). Earlier lines
    are the historical backlog and are only ever delivered by `gateway-admin pg-audit-reconcile`.

Runs only on the configured primary (never on a standby, even when promoted). Modes: "off",
"observe" (read-only: reports what it would do) and "on". Every blocking step is bounded; no
outer timeout cancels thread work; a stop flag is checked before any file mutation and before
commit. Never logs or exposes a token, hash, password or DSN: /health gets counts and an error
CLASS (with SQLSTATE) only.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import functools
import json
import logging
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from .db import TOKEN_UPSERT_SQL_AT, audit_hash, audit_row, token_params

log = logging.getLogger("llm_gateway.token_reconcile")

MODES = ("off", "observe", "on")
PASS_INTERVAL_SECONDS = 60.0
AUDIT_GRACE_SECONDS = 30.0
FILE_LOCK_TIMEOUT_SECONDS = 5.0
CONNECT_TIMEOUT_SECONDS = 10
STATEMENT_TIMEOUT_MS = 15_000
LOCK_TIMEOUT_MS = 5_000
LOG_LIST_MAX = 20
# Shutdown (review r1 #1): how long shutdown() waits for an in-flight pass after setting the stop
# flag (writes stop between statements, so this covers one statement or one bounded lock wait),
# then for a cancelled pass to unwind.
SHUTDOWN_WAIT_SECONDS = 30.0
SHUTDOWN_CANCEL_WAIT_SECONDS = 5.0
SHUTDOWN_WORKER_WARN_SECONDS = 10.0

_ERROR_CLASSES = {
    "OperationalError", "InterfaceError", "DatabaseError", "ProgrammingError", "DataError",
    "IntegrityError", "UniqueViolation", "NotNullViolation", "CheckViolation", "ForeignKeyViolation",
    "QueryCanceled", "LockNotAvailable", "InFailedSqlTransaction", "ReadOnlySqlTransaction",
    "InsufficientPrivilege", "UndefinedTable", "UndefinedColumn", "ConnectionTimeout",
    "TimeoutError", "RuntimeError", "OSError", "PermissionError", "FileNotFoundError",
    "ValueError", "JSONDecodeError", "ConfigError",
}


class ConfigError(Exception):
    pass


def error_label(e: BaseException) -> str:
    """Class name from an allowlist, plus SQLSTATE: never message text (B8: a unique-violation's
    detail would carry a token hash)."""
    name = type(e).__name__
    label = name if name in _ERROR_CLASSES else "Error"
    st = getattr(e, "sqlstate", None)
    if isinstance(st, str) and re.fullmatch(r"[0-9A-Z]{5}", st):
        label += "/" + st
    return label


def instant(v: Any) -> Optional[float]:
    """UTC instant at 1 ms resolution, from a datetime or an ISO-8601 string; None for None/""."""
    if v is None or v == "":
        return None
    dt = v if isinstance(v, datetime) else datetime.fromisoformat(str(v).strip().replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return round(dt.timestamp(), 3)


def iso_utc(v: datetime) -> str:
    return v.astimezone(timezone.utc).isoformat()


# ---------------------------------------------------------------------- comparison (pure)

def pg_token_rows(rows) -> dict:
    """{prefix: view} from rows of
    select prefix, hash, username, grp, role, label, allowed_models, created_at, revoked_at."""
    out = {}
    for prefix, h, user, grp, role, label, am, created, revoked in rows:
        if isinstance(am, str):
            am = json.loads(am)
        out[prefix] = {"hash": h, "user": user, "group": grp, "role": role, "label": label,
                       "allowed_models": list(am or []), "created_at": created, "revoked_at": revoked}
    return out


def token_field_diffs(rec: Any, p: dict) -> list:
    """Names of the fields (not the hash) where a file record and its Postgres row differ."""
    d = [f for f in ("user", "group", "role") if getattr(rec, f) != p[f]]
    if (rec.label or "") != (p["label"] or ""):
        d.append("label")
    if list(rec.allowed_models or []) != list(p["allowed_models"] or []):
        d.append("allowed_models")
    for f in ("created_at", "revoked_at"):
        try:
            if instant(getattr(rec, f)) != instant(p[f]):
                d.append(f)
        except (ValueError, TypeError):
            d.append(f)
    return d


def diff_tokens(file_recs: list, pg: dict) -> dict:
    """Classify every prefix. Returns lists of prefixes (and the data the repair needs)."""
    out = {"missing": [], "differing": [], "hash_conflicts": [], "resurrect": [],
           "revoked_at_differs": [], "pg_only": []}
    seen = set()
    for r in file_recs:
        seen.add(r.prefix)
        p = pg.get(r.prefix)
        if p is None:
            out["missing"].append(r.prefix)
            continue
        if p["hash"] != r.hash:
            out["hash_conflicts"].append(r.prefix)          # identity differs: never written (I9)
            continue
        if p["revoked_at"] is not None and r.revoked_at is None:
            out["resurrect"].append((r.prefix, r.hash, p["revoked_at"]))
            continue
        fields = token_field_diffs(r, p)
        if "revoked_at" in fields and r.revoked_at is not None and p["revoked_at"] is not None:
            out["revoked_at_differs"].append(r.prefix)     # both revoked: Postgres keeps its instant
            fields.remove("revoked_at")
        if fields:
            out["differing"].append((r.prefix, fields))
    out["pg_only"] = sorted(set(pg) - seen)
    return out


def read_audit(path: Path) -> list:
    """[(line_number, entry_or_None)] for every non-empty line (physical numbering from 1, as
    parity_sets.py). None = not a JSON object. A missing file is an empty trail; any other read
    error raises."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    out = []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            e = json.loads(line)
            out.append((n, e if isinstance(e, dict) else None))
        except json.JSONDecodeError:
            out.append((n, None))
    return out


def audit_gaps(entries: list, pg_hashes: set, since: Optional[float], now: float,
               grace: float = AUDIT_GRACE_SECONDS) -> dict:
    """Split file lines missing from Postgres into deliverable (ts >= since, older than grace),
    young (inside the grace), backlog (before since, or no cutoff) and unparseable."""
    out = {"deliver": [], "young": [], "backlog": [], "unparseable": [], "file_hashes": set()}
    for n, e in entries:
        if e is None:
            out["unparseable"].append(n)
            continue
        h = audit_hash(e)
        out["file_hashes"].add(h)
        if h in pg_hashes:
            continue
        try:
            t = instant(e.get("ts"))
        except (ValueError, TypeError):
            t = None
        if t is None:
            out["unparseable"].append(n)
        elif since is None or t < since:
            out["backlog"].append((n, e))
        elif t > now - grace:
            out["young"].append((n, e))
        else:
            out["deliver"].append((n, e))
    return out


def _has_fraction(v: Any) -> bool:
    dt = v if isinstance(v, datetime) else datetime.fromisoformat(str(v).strip().replace("Z", "+00:00"))
    return dt.microsecond != 0


def _at_or_after(entry: dict, since: Optional[float]) -> bool:
    try:
        t = instant(entry.get("ts"))
    except (ValueError, TypeError):
        return False
    return t is not None and since is not None and t >= since


# ---------------------------------------------------------------------- the reconciler

class TokenReconciler:
    def __init__(self, store: Any, dsn: str, mode: str = "observe", audit_since: Optional[str] = None, *,
                 interval: float = PASS_INTERVAL_SECONDS, grace: float = AUDIT_GRACE_SECONDS,
                 file_lock_timeout: float = FILE_LOCK_TIMEOUT_SECONDS):
        self.store, self.dsn, self.mode, self.audit_since = store, dsn, mode, audit_since
        self.interval, self.grace, self.file_lock_timeout = interval, grace, file_lock_timeout
        self.stop = threading.Event()               # checked by worker threads (N1)
        # File work (snapshot, audit read, re-apply) runs on this one thread, so shutdown() can wait
        # for a running re-apply to finish and cancel queued ones (review r1 #1).
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="token-reconcile")
        self._in_pass = False
        self._logged: dict = {}
        self.status: dict = {"mode": mode, "effective_mode": None, "passes": 0, "last_run": None,
                             "last_ok": None, "last_error": None, "last": {},
                             "totals": {"tokens_upserted": 0, "reapplied": 0, "audit_delivered": 0}}

    # -- configuration -----------------------------------------------------------------
    def effective(self, now: float) -> tuple:
        """(mode, since_instant, config_error). "on" needs a valid cutoff in the past (note 2);
        otherwise it runs as observe and reports ConfigError."""
        if self.mode not in MODES:
            return "off", None, "ConfigError"
        since = None
        bad = None
        if self.audit_since:
            try:
                since = instant(self.audit_since)
            except (ValueError, TypeError):
                bad = "ConfigError"
            if since is not None and since > now:
                since, bad = None, "ConfigError"
            # Audit timestamps have 1 s resolution (tokens._iso_now): a fractional cutoff would put
            # lines written after it, in the same second, before it (review r1 #3). Checked on the
            # value as written, not after instant()'s millisecond rounding (review r2 note 1).
            if since is not None and _has_fraction(self.audit_since):
                since, bad = None, "ConfigError"
        if self.mode == "on" and since is None:
            return "observe", since, bad or "ConfigError"
        return self.mode, since, bad

    def health(self) -> dict:
        return json.loads(json.dumps(self.status, default=str))

    # -- one pass ------------------------------------------------------------------------
    async def run_pass(self) -> dict:
        import psycopg
        now = time.time()
        mode, since, cfg_err = self.effective(now)
        self.status["effective_mode"] = mode
        if mode == "off":
            return {}
        self.status["last_run"] = now
        self.status["passes"] += 1
        last: dict = {}
        try:
            async with await psycopg.AsyncConnection.connect(
                    self.dsn, autocommit=False, connect_timeout=CONNECT_TIMEOUT_SECONDS,
                    application_name="llm-gateway:token-reconcile",
                    options=f"-c statement_timeout={STATEMENT_TIMEOUT_MS} -c lock_timeout={LOCK_TIMEOUT_MS}") as con:
                if mode != "on":
                    await con.execute("set transaction read only")
                # 1. Postgres first: T0, tokens, audit identities.
                t0 = (await (await con.execute("select now()")).fetchone())[0]
                pg = pg_token_rows(await (await con.execute(
                    "select prefix, hash, username, grp, role, label, allowed_models, created_at, revoked_at "
                    "from tokens")).fetchall())
                pg_hashes = {r[0] for r in await (await con.execute(
                    "select src_hash from token_audit where src_hash is not null")).fetchall()}
                legacy = (await (await con.execute(
                    "select count(*) from token_audit where src_hash is null")).fetchone())[0]
                # 2. File second (validated, current): any failure ends the pass with no write.
                recs, _fp = await self._in_thread(self.store.snapshot)
                entries = await self._in_thread(read_audit, self.store.audit_path)
                # 3/4. Classify.
                d = diff_tokens(recs, pg)
                g = audit_gaps(entries, pg_hashes, since, now, self.grace)
                file_hashes = g["file_hashes"]
                last = {"tokens_file": len(recs), "tokens_pg": len(pg),
                        "tokens_missing": len(d["missing"]), "tokens_differing": len(d["differing"]),
                        "hash_conflicts": len(d["hash_conflicts"]), "revoked_at_differs": len(d["revoked_at_differs"]),
                        "resurrect": len(d["resurrect"]), "pg_only": len(d["pg_only"]),
                        "audit_missing": len(g["deliver"]) + len(g["young"]), "audit_backlog": len(g["backlog"]),
                        "audit_unparseable": len(g["unparseable"]),
                        "audit_pg_only": len(pg_hashes - file_hashes), "audit_legacy_rows": int(legacy),
                        "tokens_upserted": 0, "reapplied": 0, "lock_busy": 0, "audit_delivered": 0,
                        "write_errors": 0}
                self._log_sets(d, g)
                if mode == "on":
                    by_prefix = {r.prefix: r for r in recs}
                    for prefix in d["missing"] + [p for p, _ in d["differing"]]:
                        if self.stop.is_set():
                            break
                        n = await self._write(con, last, TOKEN_UPSERT_SQL_AT, token_params(by_prefix[prefix]) + (t0,))
                        last["tokens_upserted"] += n
                    for prefix, h, pg_revoked in d["resurrect"]:
                        if self.stop.is_set():
                            break
                        try:
                            applied, entry = await self._in_thread(
                                self.store.reapply_revocation, prefix, h, iso_utc(pg_revoked),
                                stop=self.stop, lock_timeout=self.file_lock_timeout)
                        except TimeoutError:
                            last["lock_busy"] += 1
                            continue
                        if applied:
                            last["reapplied"] += 1
                            # Same rules as any other line (review r1 #2/#3): not while legacy rows
                            # suspend delivery, and only from the cutoff on. Otherwise the file line
                            # waits for a later pass (or pg-audit-reconcile).
                            if entry is not None and legacy == 0 and _at_or_after(entry, since):
                                last["audit_delivered"] += await self._write(con, last, *audit_row(entry))
                    if legacy == 0:                       # N2: legacy NULL-src_hash rows suspend replay
                        for _n, e in g["deliver"]:
                            if self.stop.is_set():
                                break
                            last["audit_delivered"] += await self._write(con, last, *audit_row(e))
                    if self.stop.is_set():
                        await con.rollback()
                        last["aborted"] = "stopping"
                    else:
                        await con.commit()
                        for k in ("tokens_upserted", "reapplied", "audit_delivered"):
                            self.status["totals"][k] += last[k]
                else:
                    last["would_upsert"] = last["tokens_missing"] + last["tokens_differing"]
                    last["would_reapply"] = last.pop("resurrect")
                    last["would_deliver"] = 0 if legacy else len(g["deliver"])
                    await con.rollback()
            self.status["last"] = last
            self.status["last_ok"] = now
            self.status["last_error"] = cfg_err
        except Exception as e:                      # bounded steps; the next pass retries
            self.status["last_error"] = error_label(e)
            self.status["last"] = last
            log.warning("token reconciler pass failed: %s", error_label(e))
        return last

    @staticmethod
    async def _write(con, last: dict, sql: str, params: tuple) -> int:
        """One statement in its own savepoint, so one bad row cannot roll back the whole pass.
        Returns the rowcount (0 on error, counted as write_errors, class logged)."""
        import psycopg
        try:
            async with con.transaction():
                cur = await con.execute(sql, params)
                return max(cur.rowcount, 0)
        except (psycopg.OperationalError, psycopg.InterfaceError):
            raise                                    # connection lost or statement timeout: end the pass
        except psycopg.Error as e:
            last["write_errors"] += 1
            log.warning("token reconciler: write failed (%s)", error_label(e))
            return 0

    def _log_sets(self, d: dict, g: dict) -> None:
        """Log prefixes and line numbers (never hashes) when a category's content changes."""
        cats = {"missing": d["missing"], "differing": [f"{p}:{','.join(f)}" for p, f in d["differing"]],
                "hash_conflicts": d["hash_conflicts"], "resurrect": [p for p, _h, _t in d["resurrect"]],
                "pg_only": d["pg_only"], "audit_backlog_lines": [n for n, _ in g["backlog"]],
                "audit_missing_lines": [n for n, _ in g["deliver"]]}
        for k, v in cats.items():
            sig = tuple(v)
            if self._logged.get(k) != sig:
                self._logged[k] = sig
                if v:
                    shown = ", ".join(str(x) for x in v[:LOG_LIST_MAX])
                    more = f" (+{len(v) - LOG_LIST_MAX} more)" if len(v) > LOG_LIST_MAX else ""
                    log.info("token reconciler: %s %d: %s%s", k, len(v), shown, more)

    # -- loop ----------------------------------------------------------------------------
    async def loop(self, stop_event: asyncio.Event) -> None:
        """One pass every `interval` seconds; each pass is awaited to completion, so passes never
        overlap (N1). Shutdown sets self.stop (threads) and stop_event (this loop)."""
        while not stop_event.is_set() and not self.stop.is_set():
            self._in_pass = True
            try:
                await self.run_pass()
            except Exception as e:                  # run_pass catches; this is belt and braces
                self.status["last_error"] = error_label(e)
            finally:
                self._in_pass = False
            if self.stop.is_set():                  # shutdown came during the pass: do not sleep
                break
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=self.interval)
            except asyncio.TimeoutError:
                pass

    async def _in_thread(self, fn, *args, **kwargs):
        return await asyncio.get_running_loop().run_in_executor(
            self._executor, functools.partial(fn, *args, **kwargs))

    async def shutdown(self, task: Optional[asyncio.Task], *, wait: float = SHUTDOWN_WAIT_SECONDS,
                       cancel_wait: float = SHUTDOWN_CANCEL_WAIT_SECONDS,
                       worker_warn: float = SHUTDOWN_WORKER_WARN_SECONDS) -> str:
        """Stop the loop; on return, this reconciler can no longer write any file (review r1 #1,
        r2 #1).

        Sets the stop flag: a pass makes no further write (checked before each statement and, in
        the worker, under the file lock) and rolls back. A loop between passes is cancelled at
        once. A pass still running after `wait` seconds is cancelled. Cancellation normally rolls
        its transaction back, but a COMMIT the server already received may still succeed, and for
        an "abandoned" pass (still running after `cancel_wait`) the rollback is not confirmed;
        either way its Postgres writes are the guarded, monotone ones (review r3 note 1). It
        touches files only through the worker. The worker
        is the only file writer: queued work is cancelled and a running re-apply that already
        passed its stop check is waited for WITHOUT a deadline (a warning every `worker_warn`
        seconds). Interpreter exit would join that thread anyway; returning early would only hide
        a late write. Afterwards the executor refuses new work. Returns what happened."""
        self.stop.set()
        outcome = "idle"
        if task is not None and not task.done():
            if not self._in_pass:
                task.cancel()                       # sleeping between passes
            done, _ = await asyncio.wait({task}, timeout=wait)
            if done:
                outcome = "finished"
            else:
                task.cancel()
                done, _ = await asyncio.wait({task}, timeout=cancel_wait)
                outcome = "cancelled" if done else "abandoned"
        worker = asyncio.get_running_loop().run_in_executor(
            None, functools.partial(self._executor.shutdown, wait=True, cancel_futures=True))
        waited = 0.0
        while True:
            done, _ = await asyncio.wait({worker}, timeout=worker_warn)
            if done:
                break
            if waited == 0.0:
                outcome += ", waited for the file worker"
            waited += worker_warn
            log.warning("token reconciler: shutdown waiting for its file worker (%.0f s)", waited)
        self.status["shutdown"] = outcome
        (log.info if outcome in ("idle", "finished") else log.warning)("token reconciler stopped: %s", outcome)
        return outcome
