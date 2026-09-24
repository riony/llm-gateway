#!/usr/bin/env python3
"""Find (and, with --apply, remove) usage rows duplicated into the ledger by the
benchboard collector's slice-build bug (2026-08-04 → 2026-09-09; see
docs/incidents/2026-09-09-usage-ledger-duplicates/).

Signature of a collector duplicate: a LATER row (higher id) with identical
(ts, user, jobid, prompt_tokens, completion_tokens, latency_ms, status, grp,
token_prefix, model, cached_tokens) to an earlier row AND requested_model IS NULL
(the collector's INSERT omits that column). The EARLIER row (min id) is kept.

Default is a dry run that prints per-day counts and writes the would-be-deleted
rows to an archive CSV (archive, never delete blind). --apply deletes from SQLite
and, if a DSN is configured, the same src_ids from the Postgres mirror.
"""
import argparse, csv, datetime, os, re, sqlite3, sys, tomllib

SIG = """select b.id from usage a join usage b
          on a.ts=b.ts and a.user=b.user and a.jobid=b.jobid and a.prompt_tokens=b.prompt_tokens
         and a.completion_tokens=b.completion_tokens and a.latency_ms=b.latency_ms and a.status=b.status
         and a.grp=b.grp and a.token_prefix=b.token_prefix and a.model=b.model and a.cached_tokens=b.cached_tokens
         and a.id<b.id and b.requested_model is null"""

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=os.path.expanduser("~/.config/llm-gateway/usage.db"))
    ap.add_argument("--archive-dir", default=os.path.expanduser("~/.config/llm-gateway/archive"))
    ap.add_argument("--apply", action="store_true", help="delete (default: dry run + archive CSV)")
    ap.add_argument("--no-pg", action="store_true")
    a = ap.parse_args()
    sq = sqlite3.connect(a.db); sq.row_factory = sqlite3.Row
    ids = sorted({r[0] for r in sq.execute(SIG)})
    print(f"collector-duplicate rows: {len(ids)} of {sq.execute('select count(*) from usage').fetchone()[0]}")
    if not ids:
        return 0
    os.makedirs(a.archive_dir, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = os.path.join(a.archive_dir, f"usage-collector-duplicates-{stamp}.csv")
    cols = [r[1] for r in sq.execute("pragma table_info(usage)")]
    with open(out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        for i in range(0, len(ids), 900):
            chunk = ids[i:i+900]
            for r in sq.execute(f"select * from usage where id in ({','.join('?'*len(chunk))}) order by id", chunk):
                w.writerow([r[c] for c in cols])
    os.chmod(out, 0o600)
    print("archived to", out)
    per_day = {}
    for i in range(0, len(ids), 900):
        chunk = ids[i:i+900]
        for d, n, p in sq.execute(f"select date(ts,'unixepoch','localtime'), count(*), sum(prompt_tokens) from usage where id in ({','.join('?'*len(chunk))}) group by 1", chunk):
            x = per_day.setdefault(d, [0, 0]); x[0] += n; x[1] += p
    for d in sorted(per_day): print(f"  {d}: {per_day[d][0]:6d} rows  {per_day[d][1]:>13,d} prompt tokens")
    if not a.apply:
        print("DRY RUN — nothing deleted. Re-run with --apply to delete these ids from SQLite" + ("" if a.no_pg else " and the Postgres mirror") + ".")
        return 0
    with sq:
        for i in range(0, len(ids), 900):
            chunk = ids[i:i+900]
            sq.execute(f"delete from usage where id in ({','.join('?'*len(chunk))})", chunk)
    print(f"SQLite: deleted {len(ids)} rows")
    if not a.no_pg:
        cfg = tomllib.load(open(os.path.expanduser("~/.config/llm-gateway/config.toml"), "rb"))
        dsn = cfg.get("postgres", {}).get("dsn", "")
        if dsn:
            if not re.search(r"://[^:/]+:[^@]+@", dsn):
                os.environ["PGPASSWORD"] = open(os.path.expanduser("~/.config/llm-gateway/pg-llmgw.pw")).read().strip()
            import psycopg, socket
            gw = cfg.get("gateway", {}).get("gateway_id") or socket.gethostname()
            with psycopg.connect(dsn) as c:
                n = 0
                for i in range(0, len(ids), 5000):
                    n += c.execute("delete from usage where src_gateway=%s and src_id = any(%s)", (gw, ids[i:i+5000])).rowcount
                c.commit()
            print(f"Postgres: deleted {n} rows (src_gateway={gw})")
    return 0

if __name__ == "__main__":
    sys.exit(main())
