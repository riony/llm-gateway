"""pg-audit-reconcile: deliver audit lines missing from token_audit, with a provenance record
(token-sync repair R5, 2026-11).

Dry run (default): lists every file line whose audit_hash is absent from token_audit, every
token_audit row whose src_hash is not in the file, and legacy rows without a src_hash. Writes
nothing.

Apply (--apply --expect N --file-sha256 HEX --reason TEXT), on the configured primary only:
  1. take the token store's file lock (bounded). Every mutation appends its audit line under
     that lock, so the trail is frozen while this runs;
  2. re-read both sides; refuse unless the file's sha256 is HEX, exactly N lines are missing,
     no Postgres-only and no legacy (NULL src_hash) rows exist, and N > 0;
  3. append ONE summary line to the audit file (raising write + fsync: any failure stops here):
     {"action": "audit_reconcile", "count": N, "src_hashes": [...], "file_sha256_before": HEX, ...};
  4. one Postgres transaction inserts the N lines verbatim plus the summary, each with
     db.audit_row() (src_hash = audit_hash(line), exactly as the live mirror computes it), and
     commits. A failure before commit leaves nothing; a failure DURING commit is an unknown
     outcome: run the dry run again (the sha and count are rechecked) and never assume.
The lines' content is not secret (no token or hash is written to the audit trail); the
src_hashes are digests of those lines, and the file sha256 is a checksum.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from .db import audit_hash, audit_row
from .token_reconcile import error_label, read_audit

LOCK_TIMEOUT_SECONDS = 30.0


class ApplyFailed(RuntimeError):
    """A failure after the checks passed. The message names the stage, what is known to be
    written, and the error class only (review r1 note 2)."""
STATEMENT_TIMEOUT_MS = 30_000


def _state(con, audit_path: Path) -> dict:
    data = audit_path.read_bytes() if audit_path.exists() else b""
    entries = read_audit(audit_path)
    pg = {h: (i, t, a) for i, t, a, h in con.execute(
        "select id, ts, action, src_hash from token_audit where src_hash is not null").fetchall()}
    legacy = con.execute("select count(*) from token_audit where src_hash is null").fetchone()[0]
    missing, file_hashes, unparseable = [], set(), []
    for n, e in entries:
        if e is None:
            unparseable.append(n)
            continue
        h = audit_hash(e)
        file_hashes.add(h)
        if h not in pg:
            missing.append((n, e, h))
    pg_only = sorted(v for h, v in pg.items() if h not in file_hashes)
    return {"sha256": hashlib.sha256(data).hexdigest(), "lines": len(entries), "missing": missing,
            "pg_only": pg_only, "legacy": int(legacy), "unparseable": unparseable}


def dry_run(dsn: str, store: Any) -> dict:
    import psycopg
    with psycopg.connect(dsn, connect_timeout=10) as con:
        con.read_only = True
        return _state(con, store.audit_path)


def apply(dsn: str, store: Any, *, expect: int, file_sha256: str, reason: str, actor: str,
          now_iso) -> dict:
    """Returns {"inserted": n, "already_present": m, "summary_hash": h}. Raises RuntimeError with
    a refusal reason (nothing written) or the database error (see the module docstring)."""
    import psycopg
    if not reason or not reason.strip():
        raise RuntimeError("refused: --reason is required")
    with store._file_lock(timeout=LOCK_TIMEOUT_SECONDS):
        with psycopg.connect(dsn, connect_timeout=10, autocommit=False,
                             options=f"-c statement_timeout={STATEMENT_TIMEOUT_MS}") as con:
            st = _state(con, store.audit_path)
            problems = []
            if st["sha256"] != file_sha256:
                problems.append("the audit file changed since the dry run (sha256 differs)")
            if len(st["missing"]) != expect:
                problems.append(f"{len(st['missing'])} lines are missing now, --expect says {expect}")
            if st["pg_only"]:
                problems.append(f"{len(st['pg_only'])} token_audit rows are not in the file")
            if st["legacy"]:
                problems.append(f"{st['legacy']} token_audit rows have no src_hash (legacy)")
            if expect <= 0:
                problems.append("nothing to deliver")
            if problems:
                con.rollback()
                raise RuntimeError("refused: " + "; ".join(problems))
            hashes = [h for _n, _e, h in st["missing"]]
            summary = {"ts": now_iso(), "actor": actor, "action": "audit_reconcile", "count": expect,
                       "src_hashes": hashes, "file_sha256_before": file_sha256, "reason": reason.strip()}
            try:
                store.append_audit_strict(summary)      # durable provenance first; raises on failure
            except OSError as e:
                con.rollback()
                raise ApplyFailed(f"provenance append failed ({error_label(e)}): nothing was written to "
                                  "Postgres; the audit file may or may not end with the provenance line. "
                                  "Run the dry run again before anything else.") from None
            inserted = 0
            try:
                for _n, e, _h in st["missing"]:
                    cur = con.execute(*audit_row(e))
                    inserted += max(cur.rowcount, 0)
                cur = con.execute(*audit_row(summary))
                inserted += max(cur.rowcount, 0)
            except psycopg.Error as e:
                try:
                    con.rollback()
                except psycopg.Error:
                    pass                                # a closed connection rolls back on the server
                raise ApplyFailed(f"Postgres insert failed ({error_label(e)}): rolled back, nothing "
                                  "delivered by this run. The provenance line IS in the audit file. Run "
                                  "the dry run again and reassess from its numbers.") from None
            try:
                con.commit()
            except psycopg.Error as e:
                raise ApplyFailed(f"COMMIT failed ({error_label(e)}): OUTCOME UNKNOWN. Run the dry run "
                                  "again and reassess: it shows what Postgres holds now, not whether this "
                                  "commit succeeded. Never assume.") from None
    return {"inserted": inserted, "already_present": expect + 1 - inserted, "summary_hash": audit_hash(summary)}
