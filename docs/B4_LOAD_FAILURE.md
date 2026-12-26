# B4 isolated load and failure validation

Status: built and run on `feature/b4-load-failure` (on B3 cc39d48), with the crash charge on
`feature/b4-crash-charge`; integrated on v0.6.8 as `feature/b34-on-v068` and rerun there
(section 6); review passed at `3a92bdf`, v0.7.0 release candidate (the internal v0.7.0 release notes).
Nothing tagged, deployed or activated. Source: the internal user-platform plan, the B2.3 failure matrix and
the shared priority-history checks of an internal plan.
Record of the run: an internal validation record.

## 1. Set-up

Everything runs on STANDBY_HOST against a fresh database in the disposable test Postgres
(`llmgw-b2s-testpg`, 127.0.0.1:55439). No cluster host, production gateway or the replica is
touched; the standby's role file was `passive` after every run.

- Two real gateway processes of this branch: A active, B passive with failover armed against A
  (promote and demote after 10 s, check every 2 s). Both have the scheme enabled with slots
  enforced (renew 5 s, holder dead after 15 s), priority enforced for `gateway-admin` and
  `scheme-users`, token cache poll 5 s and maximum disconnected time 60 s. Production defaults
  differ (holder dead 120 s, disconnected 900 s); only the timings scale.
- `scripts/b4/gw_run.py` starts each gateway with its code unmodified. Only what would leave the
  process for the cluster is replaced: SSH, one ready priority-scheduling worker per model whose
  forward is the fake engine, and `qstat` job evidence read from a file the driver edits. The
  nightly eligibility re-check is off. It refuses to start unless HOME is a marked scratch home,
  every configured path lies under it, and the DSN is the disposable database.
- `scripts/b4/fake_engine.py` is a fake SGLang worker: body `priority` (higher first) and `rid`,
  `/abort_request`, 64 running slots, keeps generating after the client closes (as the large
  tier did, contract 3.3), and logs every request it saw. A marker in the prompt names the
  account, so the run can check that no account ever had two requests at the engine at once.
- 2,000 accounts are enrolled through the real store path (invitation, challenge, enrolment).
  Legacy tokens: a `gateway-admin` owner and member, and a member of `sc-b4` (opted out like course-101).

## 2. Scenarios, criteria and results (2026-10-23 20:20 run: crash charge, kill switch and rollback included)

| scenario | what happens | criteria | result |
|---|---|---|---|
| load | 120 s of Poisson scheme traffic at 50 req/s over 2,000 accounts (80 % to A, 20 % to B, half streamed, a fifth on completions); legacy 5 req/s and opted-out 2 req/s beside it; every 2 s one account sent to A and B at once | no scheme 5xx; every 429 explained by the same account having another request open; legacy and opted-out all 200; no collision pair both served; no account twice at the engine; slots drained | passed: 5,898 scheme requests (49.1/s), 5,860 x 200, 38 x 429 all explained; no collision pair both served; 0 engine overlaps; 0 client errors; at most 10 database connections |
| revocation | 20 revocations, 5 suspensions, 5 closures while both gateways are polled with the token | refused on both within poll (5 s) + 2 s; never served again after a refusal | passed: max 5.0 s over both gateways |
| priority history | ten requests of one account on A reporting 200,000 output tokens each | B's score reaches A's through the shared history within 35 s; B ranks the heavy account below a light one at the engine; the view shows the same level on both | passed: A 1.9 s, B 4.2 s (shared read every 30 s); engine priority 0 vs 10 |
| database outage | `docker pause` of the test Postgres for 20 s, then 75 s (past the 60 s disconnected limit) under scheme and legacy traffic | legacy all 200; scheme only 200, 429 or 503 and never longer than 10 s; scheme recovers; slots drained; past the limit every scheme request 503 | passed: scheme requests fail with 503 after the 3 s store deadline; legacy untouched; first scheme 200 within 0.8 s of resume |
| kill switch | the scheme group file archived on both gateways under scheme, legacy and opted-out traffic, restored 20 s later | passed: refused on A from 0.3 s and on B from 1.2 s (166 x 503, 4 x 200 still in flight); back in 0.6 s / 1.3 s; legacy 167/167 and opted-out 44/44 served |
| rollback | `[scheme] enabled = false` and a restart of B then A; re-enabled the same way | scheme tokens refused on both; legacy and opted-out served; the scheme back after re-enabling | passed: 401 for scheme tokens on both, 200 for legacy and opted-out; 200 again after re-enabling |
| SIGSTOP | A stopped for 25 s (past holder-dead) during a 40 s scheme stream | the account is refused on B while the request may still run; the slot is held (uncertain); usable once A resumes and finishes; B promotes and then demotes | passed: 13 probes all 429, slot `uncertain`, usable 0.1 s after A finished the stream |
| hard crash | A killed (SIGKILL) with 10 scheme requests in flight (streamed and not), engine work continuing for 7.9 s | B promotes; other accounts served on B; the 10 accounts refused while their work may run, freed only by job evidence; each killed request charged once, seen on B and on A after it returns; a revocation during the outage applies on B; A returns and B demotes; no account twice at the engine | passed: promoted at 11.9 s, 340 other requests served (3 x 429 explained), slots `uncertain` until the job ended, freed 5.1 s after; 10 charges of 8,040 tokens, seen on B in 28.6 s and on A 0.1 s after it returned; revocation 3.0 s; demoted 10.7 s after A returned |

From STANDBY_HOST the production primary on GATEWAY_HOST answers a TCP connect in 1.2 ms (direct over
Tailscale), so the standby's three slot round trips per scheme request cost a few milliseconds.

## 3. Findings

1. **Fixed on this branch.** The standby's `/v1/admin/priority` showed a scheme account known
   only from shared history at the user base (level 10). Its decisions used the scheme base
   (level 0, as the engine received). The view now shows those rows with the scheme basis
   (`priority.table`; test `test_the_view_shows_history_only_scheme_accounts_at_the_scheme_base`).
2. **Fixed on `feature/b4-crash-charge` (owner decision (b), 2026-10-23).** Work in flight at
   a hard crash was never charged: on B the 10 killed accounts scored 49 to 785 instead of the
   ~400,000 the engine reported. Freeing such a slot now charges the request once, in the same
   transaction, with the charge stored at acquire (prompt estimate + the 20,000 in-flight
   charge, capped at 4 x `max_tokens`); scorers count one record per request and reported usage
   replaces the estimate (docs/B2_SLOTS.md section 3a). Re-run: each killed request charged once
   (8,040 tokens: a ~40-token prompt + 4 x its 2,000 `max_tokens`), seen on B and on A after it
   returned; the failover scenario now has these as criteria.
3. **Runbook, not a defect.** After a hard crash the accounts whose requests were in flight stay
   refused (429) until there is evidence. With production timings, after 120 s the slot becomes
   uncertain, and it is freed by the worker job ending (verified termination). Perpetual tier
   workers rarely end, so the account usually stays refused until the next replacement; releasing
   it earlier is the audited override (`gateway-admin scheme slot-release` without evidence, owner
   approval), never a release on an idle count or a waited-out time (runbook section 3). This is
   the designed conservative behaviour.
4. **HTTP keep-alive, every client's race.** One run saw 2 of 5,922 scheme requests fail with an
   empty `ReadError` before any response, nothing in the gateway or engine. Reproduced against a
   bare uvicorn: a client that keeps idle connections as long as the server (5 s, httpx's
   default and uvicorn's) occasionally reuses one the server is closing (10 in 720 with ~5 s
   gaps; 0 with the client at 4 s). The run's clients now expire idle connections at 4 s. It
   applies to every tenant today; SDK retries cover it, and a longer server keep-alive would
   narrow it (a separate change, not made).
5. **Behaviour to know.** While Postgres is unreachable every scheme request waits the full store
   deadline (3 s) before its 503; after the disconnected limit (production 900 s) scheme tokens
   fail closed. Legacy and opted-out traffic never noticed either outage.

## 4. Limits

- The engine is fake: the latencies are the gateways' and the harness's on one host, not engine
  capacity. One host means no network partition between the gateways and Postgres (the round
  trip above was measured separately).
- The runbook is the internal scheme-pilot runbook; its kill switch and rollback are the two
  scenarios above, and its audit search (`gateway-admin scheme audit`) is tested against Postgres.
- The TTFT baseline from the production ledger is an internal validation record
  (runbook section 9): 6 days of timed rows; the small tier has no streamed traffic to compare.

## 5. Running it

    LLMGW_TEST_DB_DISPOSABLE=1 gateway/.venv/bin/python scripts/b4/b4.py \
        --run-dir <scratch dir> --out <result.json> [--accounts 2000 --rate 50 --duration 120] [--only load,failover]

It takes about 12 minutes and leaves its database (`llmgw_b4_<timestamp>`) in the disposable
container. Ports 18601, 18602 and 18701 on 127.0.0.1 must be free.

## 6. Rerun on v0.6.8 (2026-10-27, `feature/b34-on-v068`)

The stack was replayed on v0.6.8 (failover containment v0.6.6, stop confirmation v0.6.7,
slot cancellation v0.6.8) and the run repeated unchanged in scope, against code `998e368`.
Record: an internal validation record.

- First attempt: eight scenarios passed; **failover failed**. Since v0.6.7 the PBS reader
  refuses a non-numeric job id with `ValueError`; the harness's fake ids (`b4<port>`) made every
  job-evidence lookup raise, and the slot service let the exception abort each whole pass. No
  uncertain slot was freed on evidence, so the victims stayed refused and no crash charge was
  written.
- Two fixes: the slot service treats a failed evidence lookup as "no evidence" for that slot
  and continues (`91b46f4`, regression in `test_b2_slots.py`); the harness uses numeric fake job
  ids as PBS does (`998e368`). Production job ids are numeric and slots are off, so production
  was not affected.
- Second attempt: all nine scenarios passed. Failover: B promoted after 12.2 s; slots freed
  5.0 s after the job evidence; victims served again; each of the 10 killed requests charged
  once (8,040-8,041 weighted tokens), seen on B after 28.9 s and on A at once after its
  return; B demoted 10.1 s after A returned. Load: 6,084 x 200 and 20 x 429 (all explained)
  for the scheme, legacy 578/578 and opted-out 234/234 served. The standby's real role file
  stayed `passive`.
- The new containment (v0.6.6) did not change these results: in this run Postgres stays up
  when A is killed, so B's promotion check passes. Loss of the database host is not exercised
  here (runbook section 8).

## 7. History readiness (`feature/priority-history-readiness`)

The freshness guard (`docs/PRIORITY_HISTORY_READINESS.md`) changes what B4's gateways do in
enforce: levels and scheme requests depend on history readiness.

- New scenario `history_readiness`: B's shared-history reads go through a harness TCP proxy on
  127.0.0.1:18702 (`[priority] history_host`, B only; `gw_run.py` refuses any other host). The
  scenario cuts only that path. Criteria: both ready at start; B sends differentiated levels to
  the engine (admin 30, member 20); after the cut B is not ready within 60 s, the engine
  receives the neutral 20 for both, and B refuses scheme requests with the history reason;
  A is unaffected; after the path returns, B is ready within 60 s (a complete full pass) and
  differentiated again; every legacy request is served.
- `pg_outage`: the observation after the resume is 75 s, at least the shared interval plus a
  pass plus the other gateway's audit interval, and readiness at the end is recorded.
- `rollback`: after the re-enabling restarts the scenario waits for readiness and records how
  long it took; a restarted gateway refuses scheme requests until then.
- `failover`: past the budget B can no longer verify A's newest rows. A victim probe may then be
  refused with the history reason (503) instead of the slot (429): it is still never served.
  B's readiness before A returns and the time to ready afterwards are recorded, and B must be
  ready again after A returns.

Run on `c9582c9` (2026-10-27 14:53, record an internal validation record):
all ten scenarios passed.

- `history_readiness`: B was not ready 25.5 s after its reads were cut (the next pass failed).
  The engine then received 20 / 20 instead of 30 / 20, and B's scheme request got 503 with the
  history reason, while A kept 30 / 20 and served scheme traffic. B was ready again 28.5 s after
  the path returned, after a complete full pass, and sent 30 / 20 again.
- No readiness transition happened outside the deliberate faults: each gateway logged three
  NOT READY events, all inside `history_readiness` (B only) or the two Postgres pauses, and
  none under load.
- Behaviour change: after a Postgres pause, scheme traffic waits for readiness. The first scheme
  200 after the resume came 26 s (20 s pause) and 13 s (75 s pause) later, against 0.1-0.5 s
  without the guard (`2026-10-27-b4-load-failure-integrated.json`). That meant 268 and 301
  refusals at 10 scheme requests/s. After the long pause, A also waited for B's next mirror
  audit (B's `current_through` had aged past 120 s). Legacy traffic was served throughout.
- `failover` lasted 56.5 s from the kill to A's return, inside B's budget for A, so B stayed
  ready; the post-budget refusal (`docs/PRIORITY_HISTORY_READINESS.md` section 6.1) is covered
  by the isolated Postgres tests, not here. B was ready at once after A returned.
- Restarted gateways were ready within 1 s (the B4 window is small).

