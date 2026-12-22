"""Backfill + parity for the Phase 1 mirror (run ON the gateway host, where the
files live). Idempotent: usage/job_history key on src_id (SQLite rowid),
tokens on prefix. Safe to re-run any time.

  gateway-admin pg-backfill        # tokens, usage, job_history -> Postgres (configured primary only)
  gateway-admin pg-parity          # counts + identities, non-zero exit on mismatch
  gateway-admin pg-audit-reconcile # audit lines -> token_audit, with a provenance record

Token-sync repair (2026-11): backfill uses the shared guarded token upsert (a revocation in
Postgres is never cleared, a prefix's hash is never replaced) and no longer imports audit lines:
those go through `pg-audit-reconcile`, which records what it delivered and why.
"""
from __future__ import annotations
import json, sqlite3, sys, time
from typing import Optional
from pathlib import Path

from . import TOKEN_UPSERT_SQL, migrate
import socket
HOST = socket.gethostname()      # src_gateway for rows backfilled from THIS host's files
REPAIR_LIMIT = 200_000           # v0.4.2: newest ledger rows re-offered for metadata repair per run

BATCH = 5000


def _sq(path):
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True); con.row_factory = sqlite3.Row
    return con


def backfill(dsn: str, usage_db: Path, tokens_file: Path, out=sys.stdout) -> dict:
    import psycopg
    ver = migrate(dsn); res = {"schema": ver}
    with psycopg.connect(dsn, autocommit=False) as pg:
        # ---- tokens (73 rows): upsert all, incl. revoked ----
        recs = json.loads(Path(tokens_file).read_text() or "{}").get("tokens", [])
        n_tok, conflicts = 0, []
        with pg.cursor() as cur:
            for r in recs:
                cur.execute(TOKEN_UPSERT_SQL,
                            (r["prefix"], r["hash"], r["user"], r.get("group", "gateway-admin"), r.get("role", "member"),
                             r.get("label"), json.dumps(r.get("allowed_models") or []), r["created_at"], r.get("revoked_at")))
                if cur.rowcount > 0:
                    n_tok += cur.rowcount
                else:
                    conflicts.append(r["prefix"])   # only a different hash under the prefix updates nothing
        pg.commit(); res["tokens"] = n_tok; res["token_conflicts"] = conflicts
        print(f"tokens: {n_tok} of {len(recs)} written", file=out)
        for prefix in conflicts:
            print(f"  token {prefix}: NOT written (Postgres holds a different hash under this prefix)", file=out)
        # ---- audit: not imported here (token-sync repair, I5) ----
        res["audit_new"] = 0
        print("audit: not imported here; use `gateway-admin pg-audit-reconcile` (dry run first)", file=out)
        # ---- usage + job_history: batched, ON CONFLICT (src_id) DO NOTHING ----
        sq = _sq(usage_db)
        # v0.4.2: the accounting fields (nullable, present only in ledgers written by v0.4.2+;
        # an older ledger backfills NULLs). Repaired on conflict: a mirror row inserted
        # without them (a pre-v0.4.2 backfill, a lossy replay) takes the ledger's values
        # for exactly these columns; counts and identity are never touched.
        v042 = ["request_id","usage_quality","stream","finish_reason","error_class","t_boot_ready_ms","t_dispatched_ms",
                "t_first_byte_ms","t_first_output_ms","t_last_output_ms","t_closed_ms"]
        have = {r[1] for r in sq.execute("PRAGMA table_info(usage)")}
        est_have = {r[1] for r in sq.execute("PRAGMA table_info(priority_estimates)")}
        usage_cols = ["ts","user","grp","token_prefix","model","prompt_tokens","completion_tokens",
                      "cached_tokens","latency_ms","status","jobid","requested_model"] + [c for c in v042 if c in have]
        for table, cols in (("usage", usage_cols),
                            ("job_history", ["jobid","jobid_short","group_name","pbs_project","model","served_name","host","state",
                                             "started_at","ended_at","end_reason","walltime_used","tokens_served","prompt_tokens",
                                             "completion_tokens","request_count","gpu_count","gpu_memory_util","error_summary",
                                             "pbs_exit_code","raw_pbs_stats"]),
                            # v0.3.66: request-priority estimates (absent from pre-v0.3.64 files);
                            # request_id since schema v13 -- without it a backfilled estimate breaks the
                            # scorer's one-record-per-request rule. Repaired like usage (below).
                            ("priority_estimates", ["ts","grp","user","model","tokens"]
                             + (["request_id"] if "request_id" in est_have else []))):
            if not sq.execute("select 1 from sqlite_master where type='table' and name=?", (table,)).fetchone():
                print(f"{table}: no such table in this ledger, skipped", file=out); continue
            pgcols = [("username" if c == "user" else c) for c in cols]
            # Resume point: NOT max(src_id) — the LIVE mirror writes today's rows with
            # the highest ids, so max() would skip all history (it did, 2026-09-07).
            # Resume from the end of the CONTIGUOUS run of src_ids starting at 1;
            # everything above that is re-offered and deduped by ON CONFLICT.
            last = pg.execute(f"""
                select coalesce(max(src_id), 0) from (
                  select src_id, row_number() over (order by src_id) as rn
                  from {table} where src_id is not null and src_gateway = %s) t
                where src_id = rn""", (HOST,)).fetchone()[0] or 0
            total = sq.execute(f"select count(*) from {table} where id > ?", (last,)).fetchone()[0]
            done = 0; inserted = 0; t0 = time.time()
            repair = [c for c in cols if c in v042]
            # a conflict repairs ONLY a row that lacks a value the ledger has (the WHERE keeps
            # rowcount = inserted + genuinely repaired; an unchanged row counts 0)
            on_conflict = ("do nothing" if not repair else
                           "do update set " + ", ".join(f"{c} = coalesce({table}.{c}, excluded.{c})" for c in repair)
                           + " where " + " or ".join(f"({table}.{c} is null and excluded.{c} is not null)" for c in repair))
            sql = (f"insert into {table} ({', '.join(pgcols)}, src_gateway, src_id) values ({', '.join(['%s']*len(cols))}, %s, %s) "
                   f"on conflict (src_gateway, src_id) where src_id is not null {on_conflict}")
            while True:
                rows = sq.execute(f"select id, {', '.join(cols)} from {table} where id > ? order by id limit ?", (last, BATCH)).fetchall()
                if not rows: break
                with pg.cursor() as cur:
                    cur.executemany(sql, [tuple((None if r[c] is None else bool(r[c])) if c == "stream" else r[c]
                                                for c in cols) + (HOST, r["id"]) for r in rows])
                    inserted += max(cur.rowcount, 0)          # rows actually inserted (conflicts excluded)
                pg.commit(); last = rows[-1]["id"]; done += len(rows)
                if done % (BATCH * 20) == 0 or done == total:
                    print(f"{table}: {done}/{total} ({time.time()-t0:.0f}s)", file=out, flush=True)
            res[table] = inserted; res[f"{table}_scanned"] = done
            print(f"{table}: {inserted} inserted of {done} scanned", file=out)
            if repair:
                # (estimates, review of 41cc5fe: the same pass restores a request_id that an
                # earlier backfill dropped, from the matching local record; a set id is kept)
                # v0.4.2 (review of 63161ba, finding 3): rows the cursor never offers (already
                # in the mirror, contiguous) may still lack the accounting fields a lossy
                # replay or an older backfill dropped. A bounded pass over the NEWEST ledger
                # rows that carry a request id updates exactly the NULL columns; a second run
                # changes nothing (the WHERE needs a NULL on the mirror side).
                # every parameter is cast to its column type: a bare "%s is not null" has no
                # type context and Postgres refuses it (IndeterminateDatatype; review of b976b16)
                ty = {c: ("boolean" if c == "stream" else "integer" if c.startswith("t_") else "text") for c in repair}
                upd = (f"update {table} set " + ", ".join(f"{c} = coalesce({table}.{c}, %s::{ty[c]})" for c in repair)
                       + " where src_gateway = %s and src_id = %s and ("
                       + " or ".join(f"({c} is null and %s::{ty[c]} is not null)" for c in repair) + ")")
                repaired = 0; offered = 0
                rows = sq.execute(f"select id, {', '.join(repair)} from {table} where id <= ? and request_id is not null "
                                  f"order by id desc limit ?", (last, REPAIR_LIMIT)).fetchall()
                for i in range(0, len(rows), BATCH):
                    batch = rows[i:i + BATCH]
                    params = []
                    for r in batch:
                        vals = [(None if r[c] is None else bool(r[c])) if c == "stream" else r[c] for c in repair]
                        params.append(tuple(vals) + (HOST, r["id"]) + tuple(vals))
                    with pg.cursor() as cur:
                        cur.executemany(upd, params)
                        repaired += max(cur.rowcount, 0)
                    pg.commit(); offered += len(batch)
                res[f"{table}_repaired"] = repaired
                print(f"{table}: repair pass offered {offered} existing rows (newest, bounded {REPAIR_LIMIT}), "
                      f"{repaired} repaired", file=out)
    return res


def parity(dsn: str, usage_db: Path, tokens_file: Path, out=sys.stdout,
           audit_since: Optional[str] = None, detail_max: int = 50) -> bool:
    """Read-only comparison of the files/SQLite with the Postgres mirror.

    Token-sync repair (R4): besides counts, tokens and audit lines are compared by IDENTITY.
    Postgres rows for tokens no longer in the file (purged, or overwritten on another host) are
    retained history, reported as INFO, never a MISMATCH. Detail lines name prefixes, field
    names and audit line numbers, never hash values."""
    import psycopg
    from types import SimpleNamespace
    from ..token_reconcile import audit_gaps, diff_tokens, instant, pg_token_rows, read_audit
    sq = _sq(usage_db); ok = True
    def row(label, a, b):
        nonlocal ok
        flag = "OK " if a == b else "MISMATCH"; ok &= (a == b)
        print(f"{flag}  {label:<34} sqlite/file={a!s:>14}  postgres={b!s:>14}", file=out)
    def info(label, v):
        print(f"INFO  {label:<34} {v!s:>14}", file=out)
    def detail(lines):
        for x in lines[:detail_max]:
            print(f"      {x}", file=out)
        if len(lines) > detail_max:
            print(f"      ... {len(lines) - detail_max} more", file=out)
    with psycopg.connect(dsn) as pg:
        pg.read_only = True
        q = lambda s, *p: pg.execute(s, p).fetchone()[0]
        raw = json.loads(Path(tokens_file).read_text() or "{}").get("tokens", [])
        recs = [SimpleNamespace(prefix=r.get("prefix", ""), hash=r["hash"], user=r["user"],
                                group=r.get("group", "gateway-admin"), role=r.get("role", "member"),
                                label=r.get("label"), allowed_models=list(r.get("allowed_models") or []),
                                created_at=r.get("created_at", ""), revoked_at=r.get("revoked_at")) for r in raw]
        pgt = pg_token_rows(pg.execute("select prefix, hash, username, grp, role, label, allowed_models, "
                                       "created_at, revoked_at from tokens").fetchall())
        in_file = {r.prefix for r in recs}
        row("tokens total", len(recs), sum(1 for p in pgt if p in in_file))
        row("tokens active", sum(1 for r in recs if not r.revoked_at),
            sum(1 for p, v in pgt.items() if p in in_file and v["revoked_at"] is None))
        d = diff_tokens(recs, pgt)
        bad = len(set(d["missing"]) | {p for p, _f in d["differing"]} | set(d["hash_conflicts"])
                  | {p for p, _h, _t in d["resurrect"]} | set(d["revoked_at_differs"]))   # distinct prefixes
        row("tokens equal by identity", len(recs), len(recs) - bad)
        detail([f"token {p}: missing in postgres" for p in d["missing"]]
               + [f"token {p}: differs in {','.join(f)}" for p, f in d["differing"]]
               + [f"token {p}: HASH CONFLICT (same prefix, different identity)" for p in d["hash_conflicts"]]
               + [f"token {p}: revoked in postgres, ACTIVE in the file" for p, _h, _t in d["resurrect"]]
               + [f"token {p}: revoked in both, at different instants" for p in d["revoked_at_differs"]])
        info("tokens retained in postgres only", len(d["pg_only"]))
        detail([f"token {p}: retained in postgres only (not in the file)" for p in d["pg_only"]])
        audit = Path(str(tokens_file) + ".audit")
        lines = [l for l in (audit.read_text().splitlines() if audit.exists() else []) if l.strip()]
        row("audit lines", len(lines), q("select count(*) from token_audit where src_hash is not null"))
        pg_audit = {h: (i, t, a) for i, t, a, h in pg.execute(
            "select id, ts, action, src_hash from token_audit where src_hash is not null").fetchall()}
        legacy = q("select count(*) from token_audit where src_hash is null")
        since = None
        if audit_since:
            try:
                since = instant(audit_since)
            except (ValueError, TypeError):
                print(f"WARN  token_audit_since {audit_since!r} is not an ISO-8601 instant; treated as unset", file=out)
        g = audit_gaps(read_audit(audit), set(pg_audit), since, time.time(), grace=0.0)
        after = g["deliver"] + g["young"]
        parseable = len(lines) - len(g["unparseable"])
        row("audit lines by identity", parseable, parseable - len(after) - len(g["backlog"]))
        detail([f"line {n} {e.get('ts')} {e.get('action')}: missing in postgres" for n, e in after]
               + [f"line {n} {e.get('ts')} {e.get('action')}: missing in postgres (backlog, before "
                  f"token_audit_since; pg-audit-reconcile)" for n, e in g["backlog"]])
        pg_only = sorted(v for h, v in pg_audit.items() if h not in g["file_hashes"])
        row("audit rows only in postgres", 0, len(pg_only))
        detail([f"pg id {i} {t} {a}: not in the file" for i, t, a in pg_only])
        if g["unparseable"]:
            info("audit lines not parseable", len(g["unparseable"]))
        if legacy:
            info("audit rows without src_hash", legacy)
        has_est = sq.execute("select 1 from sqlite_master where type='table' and name='priority_estimates'").fetchone()
        for table in ("usage", "job_history") + (("priority_estimates",) if has_est else ()):
            row(f"{table} rows", sq.execute(f"select count(*) from {table}").fetchone()[0],
                q(f"select count(*) from {table} where src_id is not null and src_gateway = %s", HOST))
            row(f"{table} max id", sq.execute(f"select coalesce(max(id),0) from {table}").fetchone()[0],
                q(f"select coalesce(max(src_id),0) from {table} where src_gateway = %s", HOST))
        row("usage token checksum", sq.execute("select coalesce(sum(prompt_tokens)+sum(completion_tokens),0) from usage").fetchone()[0],
            q("select coalesce(sum(prompt_tokens)+sum(completion_tokens),0) from usage where src_id is not null and src_gateway = %s", HOST))
        # v0.4.2 accounting fields: rows that carry a request id on each side
        if sq.execute("select 1 from pragma_table_info('usage') where name = 'request_id'").fetchone():
            row("usage rows with request_id", sq.execute("select count(*) from usage where request_id is not null").fetchone()[0],
                q("select count(*) from usage where src_id is not null and src_gateway = %s and request_id is not null", HOST))
        cutoff = int(time.time()) - 7 * 86400
        row("usage rows last 7 days", sq.execute("select count(*) from usage where ts >= ?", (cutoff,)).fetchone()[0],
            q("select count(*) from usage where src_id is not null and src_gateway = %s and ts >= %s", HOST, cutoff))
    print("PARITY " + ("OK" if ok else "MISMATCH"), file=out)
    return ok


def mirror_gaps(dsn: str, usage_db: Path, src_gateway: str, since_ts: int, until_ts: int) -> dict:
    """History readiness (docs/PRIORITY_HISTORY_READINESS.md section 6): which of this host's
    usage and estimate rows with since <= ts <= until are NOT in the Postgres mirror -- the rows
    behind a mirror audit that does not match. Read-only on both sides. Rows are listed for an
    operator to review before any repair; nothing is written."""
    import psycopg
    sq = _sq(usage_db)
    cols = {"usage": "id, ts, user, grp, model, prompt_tokens, completion_tokens, status, request_id",
            "priority_estimates": "id, ts, user, grp, model, tokens, request_id"}
    out = {"src_gateway": src_gateway, "since": int(since_ts), "until": int(until_ts)}
    with psycopg.connect(dsn, options="-c default_transaction_read_only=on") as pg:
        for table, sel in cols.items():
            local = {r["id"]: dict(r) for r in sq.execute(
                f"select {sel} from {table} where ts >= ? and ts <= ?", (int(since_ts), int(until_ts)))}
            have = {r[0] for r in pg.execute(
                f"select src_id from {table} where src_gateway = %s and ts >= %s and ts <= %s",
                (src_gateway, int(since_ts), int(until_ts))).fetchall()}
            missing = [local[i] for i in sorted(set(local) - have)]
            out[table] = {"local": len(local), "mirrored": len(have & set(local)), "missing": missing}
    return out
