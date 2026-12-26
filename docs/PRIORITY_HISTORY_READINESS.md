# Priority history readiness: freshness guard and safe fallback

Status: built on `feature/priority-history-readiness` (from the v0.7.0 candidate `09579ca`); review
approved 2026-10-27; folded into the v0.7.0 release candidate (the internal v0.7.0 release notes). Not
tagged or deployed; priority enforcement is not active anywhere. Source: the
shared-history readiness contract (an internal plan),
a blocking gate of the large-tier priority pilot.

## 1. The gap it closes

Before this change, a gateway in `[priority] mode = "enforce"` sent each caller's computed level
whatever state its history was in. A failed or stalled shared read kept the old scores and kept
enforcing them. A successful read proved only that Postgres answered, not that the other gateway's
rows had reached it. A row committed out of id order waited up to 10 minutes for the full
reconciliation. Nothing checked any of this at the point where a level is sent.

## 2. The rule

In enforce, a caller's level reaches a priority-scheduling worker only while the gateway's
history is **ready**. Otherwise every request to a managed worker gets the neutral user base
(`20`), and scheme requests are refused (503, "require current priority history; retry
shortly"); a scheme request is never sent at the neutral base. Observe and off are unchanged.
Accounting continues either way: scores are computed and kept, and a later complete pass fills
in what was missing.

History is ready when ALL of these hold (constants in `priority.py`):

| Condition | Budget |
|---|---|
| this host's ledger and estimates were read to their end (the startup replay included) | last such read within `READY_LOCAL_SECONDS` = 30 s |
| with a shared history configured: no failure or coverage gap since the last complete FULL pass | a failure or gap makes it not ready at once |
| the last COMPLETE shared pass (section 3) | within `READY_SHARED_SECONDS` = 120 s |
| the last complete FULL pass over the window | within `READY_FULL_SECONDS` = 720 s |
| every other gateway with rows in the window, or a mirror audit inside it, has a verified mirror (section 4) | its `current_through` within 120 s |

Recovery needs a complete FULL pass: after any failure or gap the next pass is full (and, after a
gap, due at once). An incremental pass, or a page that succeeds, never restores readiness by
itself, so readiness does not flap with individual reads. Job control is independent: readiness
never authorizes a submit, cancel or promotion, and promotion never makes history ready.

## 3. A complete shared pass: one snapshot

Each pass reads from ONE read-only REPEATABLE READ transaction (`SharedSnapshot`): its usage and
estimate pages, the number of window rows per source, and every gateway's latest mirror audit.
The tracker records which Postgres rows it has read. A pass is complete when the snapshot holds
no window row it never read, per table and source. Because the counts come from the same snapshot
as the pages, rows committed meanwhile cannot cause a false gap. A row committed out of id order,
below the incremental pass's overlap, is inside a later snapshot and shows up as a gap there.
History then goes not ready and a full pass runs straight away, instead of waiting up to
10 minutes. A full pass rebuilds the read set from the whole snapshot.

## 4. Each gateway proves its own mirror (schema v14)

A reader cannot tell an idle gateway from one whose mirror stopped delivering: both leave no new
rows. So every gateway audits its own mirror every `SOURCE_AUDIT_SECONDS` (30 s), to the writer
DSN. It compares (count, sum of rowids) of its SQLite usage and estimate rows from the window
start up to `SOURCE_GRACE_SECONDS` (15 s) ago with the same digest of its rows in Postgres
(`src_id` = rowid, same `ts`). The result is written to `priority_sources`. Only a match advances
`current_through` to the cut, and `current_through` never moves back. An idle gateway matches
trivially, so it stays verified without fabricated traffic. A gateway whose mirror stalls stops
advancing, and after the budget the other gateway is not ready. Rows of this host, crash charges
(source `slot`, written in Postgres itself) and rows without a source need no audit.

## 5. What operators see

- `/health` `priority.readiness`: `ready`, `reason`, `since`, `transitions`, `fallbacks`
  (requests sent the neutral base because of it), `scheme_refused`, the budgets, local / shared
  / full-pass ages, `gaps`, and per other gateway its verified and audit ages and counts. No
  user names.
- `/health` `priority.history.shared`: `complete`, `gaps`, `seconds` (pass duration) and
  `rows_read` (on a full pass, the window size); `priority.history.mirror_audit`: this host's
  latest audit, with its `seconds`.
- `gateway-admin pg-mirror-gaps` (read-only): this host's window rows missing from Postgres.
- One log line per transition: `priority: history NOT READY (<reason>): neutral priority,
  scheme refused`, then `priority: history READY`.

## 6. Decisions (review 2026-10-27) and pre-enforcement gates

The review approved the branch and kept the built behaviour:

1. **The primary's process dies while Postgres stays up** (the case where the standby promotes).
   About 75-105 s after the kill, the standby can no longer verify the primary's newest rows. Its
   legacy traffic then runs at the neutral base, and scheme requests are refused, until the
   primary audits again or its rows leave the window (up to 6 h). **Kept:** missing history is
   not waived because failover occurred. The relaxation (trusting a source through its last
   matched audit once failover confirms it down) would accept up to about 45 s of queued rows
   as a silent loss; it is not built.
2. **A row that never reached Postgres** (a dropped mirror write) keeps its gateway unverified
   until it is repaired or leaves the window. Usage has no automatic repair (estimates have the
   60 s reconcile). **Kept:** repair is an operator decision after review (section 6a).
3. **Scheme recovery after a Postgres pause takes 13-26 s** (B4; it was 0.1-0.5 s), waiting for a
   complete full pass and, after a long pause, the other gateway's next audit. Legacy traffic
   is unaffected. **Accepted** for the pilot and recorded; no faster retry without evidence.
4. **A restarted or handed-over process is not ready until its first full pass.** That took
   0-1 s in B4; production reads a 6-hour window. Scheme requests in that interval get 503
   "retry shortly". **Pre-enforcement gate:** a handover keeps the old, healthy
   instance serving until the new one's priority history is ready, with a bounded
   timeout that aborts the handover. Built on `feature/handover-readiness`, for review:
   `docs/HANDOVER_READINESS.md` (the successor listens only after its startup and, while
   readiness is in force, only once ready; `llm-gateway-ctl` owns the deadline).
5. **The budgets are constants** (review targets from the 30/60/600 s cadences), kept
   provisionally. **Pre-enforcement gate (open):** the separately approved read-only timing
   check on both gateways must confirm their margins against the real 6-hour window. It
   measures full-pass and audit duration, window size, mirror backlog and freshness, using
   bounded queries and sanitized aggregates only.

Also, not decisions:

- A gateway that never reached Postgres inside the window is unknown to the others: it has
  neither rows nor an audit there. It cannot read the shared history either, so it is itself
  not ready.
- The permanent user's priority (and preemption) is suspended while not ready, like every other
  level.
- Schema v14 adds one table. Older code never reads it, so rollback needs no schema change.

## 6a. A gateway whose mirror audit does not match: identify, review, repair, verify

1. **Notice.** The other gateway's `/health` `priority.readiness.reason` reads `source <host>:
   mirror not verified ...`. On `<host>`, `priority.history.mirror_audit` shows `matched: false`
   with its local and mirrored counts, and the log line `mirror audit: Postgres lacks rows of
   this host`. In observe nothing depends on readiness, so there is no hurry.
2. **Identify (read-only), on `<host>`:** `gateway-admin pg-mirror-gaps`. It lists every usage
   and estimate row of this host in the scoring window (6 h; `--hours`) that Postgres lacks:
   id, time, user, group, model, tokens. It writes nothing, and exits 1 when there are gaps.
3. **Review before any repair.** A parity mismatch is a question, not a backfill trigger.
   Check whether the rows are real requests: the known duplicate signature in
   the internal incident record of 2026-09-09, the host's `pg mirror write failed` and
   `queue full` log lines, and `/health` `postgres` `dropped` / `errors`. The owner decides.
4. **Repair (owner-approved; a production write):** `gateway-admin pg-backfill` on `<host>`.
   It is idempotent and inserts only rows Postgres lacks (unique `(src_gateway, src_id)`). It
   also re-offers tokens, audit lines and job history. Estimates keep their `request_id`. A
   bounded pass over the newest local records fills a request id that an earlier backfill
   left NULL, and never changes a set one. Before the review of `41cc5fe` the command dropped
   estimate request ids, which broke the one-record-per-request rule invisibly: counts and
   rowids still matched, so readiness stayed green. Alternatively, do nothing: the rows leave
   the window after 6 h, and readiness then returns by itself.
5. **Verify:** `gateway-admin pg-mirror-gaps` lists none. The next audit on `<host>` matches
   (`mirror_audit.matched` true, `current_through` advancing), `gateway-admin pg-parity` reports
   OK, and the other gateway is ready again after its next complete pass. A gateway that had
   already counted an estimate without its request id re-counts it per request when its next
   full pass (within 10 min) reads the repaired row. `priority.accounting.estimates_reidentified`
   counts these re-counts, and the scores on both gateways then agree.

The audit compares counts and rowid sums, not contents: a row that is present but carries a
wrong or missing request id is invisible to readiness. That is why the repair path itself must
keep ids, and why a re-read that names the request replaces the earlier count.

## 7. Validation (isolated, no cluster, disposable Postgres only)

- `tests/test_priority_history_readiness.py` (26, fixed clock): start, coverage gaps, failure
  and recovery, no flapping on page success, each age limit, source rules, neutral fallback at
  the wire and body carrier, scheme refusal, transition logging, equal scores on two trackers
  with in-flight requests kept local.
- `tests/test_priority_history_pg.py` (11, CI test-postgres): two gateways from real parts
  (SQLite ledger, `PgWriter` mirror, tracker, `priority_sync`) against the test database:
  convergence with request-id deduplication, a pass failing on a later page, a stalled mirror
  (inside and past the budget, lost row, backfill, idle), an out-of-order commit below the
  overlap, a reader that lost SELECT on `priority_sources` while writes go on, a history
  outage (closed port), a restart, crash charges, and `pg-mirror-gaps` listing exactly the
  missing rows without writing. Every repair runs the real `gateway-admin pg-backfill`: it
  keeps estimate request ids (the review's reproduction), and it restores one an earlier
  backfill dropped. A gateway that had already counted the id-less copy converges at its next
  full pass, not at an incremental one past the overlap.
- `tests/test_b4_crash_charge.py`: an estimate read first without its request id, in either
  order relative to the usage, converges once the id appears, and a repeated re-read changes
  nothing. A local estimate read after its id-less shared copy counts per request. A usage row
  read first without its id later replaces the estimate.
- Mutation check: disabling each protection (the wire fallback, the coverage gap, the source
  rule, failure marking, the audit match, full-pass-only recovery) fails between one and four of
  these tests. So does removing each part of the repair fix: the backfill's request id fails
  three, the re-count four, the usage-side counterpart one.
- B4 (`scripts/b4`): new scenario `history_readiness` with two real gateway processes. B's
  history reads go through a harness TCP proxy (`history_host`), so only they are cut. The
  `pg_outage`, `rollback` and `failover` scenarios record readiness and allow for the recovery
  above (section 7 of `docs/B4_LOAD_FAILURE.md`).

Not done: the live read-only validation, any production change.
