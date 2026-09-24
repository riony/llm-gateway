# Incident: benchboard collector re-inserted usage rows into the production ledger

**Found:** 2026-09-09 (while chasing a 203-row Postgres parity gap). **Window:** 2026-08-04 →
2026-09-09 22:5x (collector hardened). **Severity:** high for accounting — **107,866 duplicate
rows, 6.8 % of the ledger**, ~347 M duplicated prompt tokens, concentrated on benchmark days
(2026-08-18: 35,726 rows; 2026-09-08: 17,398). No request was affected; only the ledger,
its Postgres mirror, and every usage report/bill derived from them.

## Mechanism (proved on a private copy of the ledger)
`scripts/eval/collect_usage.sh` (a scheduled job, every 5 min, on the workstation) builds a
"recent slice" DB **on GATEWAY_HOST**:
```
rm -f $S; sqlite3 usage.db '.schema usage' | sqlite3 $S          # create slice schema
sqlite3 $S "ATTACH 'usage.db' AS live; INSERT INTO usage (...) SELECT ... FROM live.usage WHERE ts>=NOW-1500"
```
SQLite resolves an **unqualified** table name to the first attached database that has it.
Whenever the slice file had no `usage` table — the schema step failed, or an **overlapping
run** (cron tick while the previous run's throttled 126 MB full-db refresh was still
running over the slow link) `rm -f`'d it — `INSERT INTO usage` resolved to **`live.usage`**
and the last 25 minutes of production rows were re-inserted into production, without the
`requested_model` column (the INSERT omits it). Proof on a copy: with the slice missing the
copy grew by 789 rows in one run, newest row `requested_model IS NULL`.

Signature of a duplicate: later id, identical (ts, user, grp, token_prefix, model, tokens,
latency, status, jobid), `requested_model IS NULL`, inserted in a burst 25 min after the
original. The collector's own reference doc had recorded exactly this pitfall on 2026-08-18
and the fix that was applied then (ATTACH into a new file) closed the *deliberate* case but
not the race.

## How it was misread twice
- 2026-09-08 03:35 parity MISMATCH (mirror 17,332 rows short) was attributed to the EMFILE
  incident and **backfilled**. EMFILE genuinely lost ~490 rows; the rest were collector
  duplicates that never pass through the gateway's dual-write. The backfill copied them
  into the mirror.
- 2026-09-09 the same happened with 203 rows. Both backfills are why the mirror now holds
  the same 107,866 duplicates.
- Parity by count/checksum cannot see this class: SQLite is "ahead" of Postgres for the
  wrong reason. The mirror was never wrong.

## Fixes
- **Collector hardened** (same night): `flock` so runs cannot overlap; the target is
  qualified (`INSERT INTO main.usage`); the run aborts if `main.usage` does not exist; the
  live ledger is attached **read-only** (`file:…?mode=ro`) so a write through it is
  impossible (proved: "attempt to write a readonly database"). Ran once by hand: live
  row count unchanged.
- **Dedupe tool** `scripts/ops/usage_dedupe_collector_rows.py`: dry-run by default,
  archives the would-be-deleted rows to `~/.config/llm-gateway/archive/*.csv` (0600),
  `--apply` deletes from SQLite and the same `src_id`s from the mirror. **Applied
  2026-09-10 08:46 on owner decision**: 107,866 rows deleted from both (1,590,300 → 1,482,434),
  residual signature matches 0, `PARITY OK` on rows / checksum / 7-day; archives
  `~/.config/llm-gateway/archive/usage-collector-duplicates-2026091{0-084617,9-225400}.csv` (0600).
- Writer instrumentation (v0.3.21): per-table `enqueued` counts and a counted, logged
  `skipped_not_ready` so the next "parity short" can be reconciled against what the
  writer actually received instead of guessed at.

## Rules
1. Nothing but the gateway writes the ledger. Any tool that opens `usage.db` does so
   read-only (`?mode=ro`, `-readonly`); slices are built in a separate file with a
   **qualified** target.
2. A parity mismatch is a question, not a backfill trigger: identify the rows first
   (`scripts/ops/…` diff), then decide which side is wrong.
3. Cron collectors take a lock; a run that outlives its interval must skip, not overlap.
