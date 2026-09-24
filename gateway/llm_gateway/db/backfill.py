"""Backfill + parity for the Phase 1 mirror (run ON the gateway host, where the
files live). Idempotent: usage/job_history key on src_id (SQLite rowid),
token_audit on src_hash, tokens on prefix. Safe to re-run any time.

  gateway-admin pg-backfill   # tokens, audit, usage, job_history -> Postgres
  gateway-admin pg-parity     # counts + checksums, non-zero exit on mismatch
"""
from __future__ import annotations
import json, sqlite3, sys, time
from pathlib import Path

from . import audit_row, migrate
import socket
HOST = socket.gethostname()      # src_gateway for rows backfilled from THIS host's files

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
        with pg.cursor() as cur:
            cur.executemany("""insert into tokens (prefix, hash, username, grp, role, label, allowed_models, created_at, revoked_at, updated_at)
                values (%s,%s,%s,%s,%s,%s,%s::jsonb,%s,%s,now())
                on conflict (prefix) do update set hash=excluded.hash, username=excluded.username, grp=excluded.grp,
                  role=excluded.role, label=excluded.label, allowed_models=excluded.allowed_models, revoked_at=excluded.revoked_at, updated_at=now()""",
                [(r["prefix"], r["hash"], r["user"], r.get("group", "gateway-admin"), r.get("role", "member"), r.get("label"),
                  json.dumps(r.get("allowed_models") or []), r["created_at"], r.get("revoked_at")) for r in recs])
        pg.commit(); res["tokens"] = len(recs); print(f"tokens: {len(recs)} upserted", file=out)
        # ---- audit JSONL -> token_audit (dedupe on src_hash) ----
        audit = Path(str(tokens_file) + ".audit"); n = 0
        if audit.exists():
            rows = []
            for line in audit.read_text().splitlines():
                line = line.strip()
                if not line: continue
                try: rows.append(audit_row(json.loads(line)))
                except json.JSONDecodeError: continue
            with pg.cursor() as cur:
                for sql, params in rows:
                    cur.execute(sql, params); n += cur.rowcount
            pg.commit()
        res["audit_new"] = n; print(f"audit: {n} new rows (of {len(rows) if audit.exists() else 0} lines)", file=out)
        # ---- usage + job_history: batched, ON CONFLICT (src_id) DO NOTHING ----
        sq = _sq(usage_db)
        for table, cols in (("usage", ["ts","user","grp","token_prefix","model","prompt_tokens","completion_tokens",
                                       "cached_tokens","latency_ms","status","jobid","requested_model"]),
                            ("job_history", ["jobid","jobid_short","group_name","pbs_project","model","served_name","host","state",
                                             "started_at","ended_at","end_reason","walltime_used","tokens_served","prompt_tokens",
                                             "completion_tokens","request_count","gpu_count","gpu_memory_util","error_summary",
                                             "pbs_exit_code","raw_pbs_stats"])):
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
            sql = (f"insert into {table} ({', '.join(pgcols)}, src_gateway, src_id) values ({', '.join(['%s']*len(cols))}, %s, %s) "
                   f"on conflict (src_gateway, src_id) where src_id is not null do nothing")
            while True:
                rows = sq.execute(f"select id, {', '.join(cols)} from {table} where id > ? order by id limit ?", (last, BATCH)).fetchall()
                if not rows: break
                with pg.cursor() as cur:
                    cur.executemany(sql, [tuple(r[c] for c in cols) + (HOST, r["id"]) for r in rows])
                    inserted += max(cur.rowcount, 0)          # rows actually inserted (conflicts excluded)
                pg.commit(); last = rows[-1]["id"]; done += len(rows)
                if done % (BATCH * 20) == 0 or done == total:
                    print(f"{table}: {done}/{total} ({time.time()-t0:.0f}s)", file=out, flush=True)
            res[table] = inserted; res[f"{table}_scanned"] = done
            print(f"{table}: {inserted} inserted of {done} scanned", file=out)
    return res


def parity(dsn: str, usage_db: Path, tokens_file: Path, out=sys.stdout) -> bool:
    import psycopg
    sq = _sq(usage_db); ok = True
    def row(label, a, b):
        nonlocal ok
        flag = "OK " if a == b else "MISMATCH"; ok &= (a == b)
        print(f"{flag}  {label:<34} sqlite/file={a!s:>14}  postgres={b!s:>14}", file=out)
    with psycopg.connect(dsn) as pg:
        q = lambda s, *p: pg.execute(s, p).fetchone()[0]
        recs = json.loads(Path(tokens_file).read_text() or "{}").get("tokens", [])
        row("tokens total", len(recs), q("select count(*) from tokens"))
        row("tokens active", sum(1 for r in recs if not r.get("revoked_at")), q("select count(*) from tokens where revoked_at is null"))
        audit = Path(str(tokens_file) + ".audit")
        lines = [l for l in (audit.read_text().splitlines() if audit.exists() else []) if l.strip()]
        row("audit lines", len(lines), q("select count(*) from token_audit where src_hash is not null"))
        for table in ("usage", "job_history"):
            row(f"{table} rows", sq.execute(f"select count(*) from {table}").fetchone()[0],
                q(f"select count(*) from {table} where src_id is not null and src_gateway = %s", HOST))
            row(f"{table} max id", sq.execute(f"select coalesce(max(id),0) from {table}").fetchone()[0],
                q(f"select coalesce(max(src_id),0) from {table} where src_gateway = %s", HOST))
        row("usage token checksum", sq.execute("select coalesce(sum(prompt_tokens)+sum(completion_tokens),0) from usage").fetchone()[0],
            q("select coalesce(sum(prompt_tokens)+sum(completion_tokens),0) from usage where src_id is not null and src_gateway = %s", HOST))
        cutoff = int(time.time()) - 7 * 86400
        row("usage rows last 7 days", sq.execute("select count(*) from usage where ts >= ?", (cutoff,)).fetchone()[0],
            q("select count(*) from usage where src_id is not null and src_gateway = %s and ts >= %s", HOST, cutoff))
    print("PARITY " + ("OK" if ok else "MISMATCH"), file=out)
    return ok
