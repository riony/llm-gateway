# Incident: gateway hit the open-file limit (EMFILE) twice overnight — 2026-09-08

**Impact:** 00:19 and 03:35 SGT, GATEWAY_HOST gateway process at RLIMIT_NOFILE 1024.
~490 usage rows failed to record to SQLite ("unable to open database file"),
the Postgres mirror connection dropped (nightly parity 03:35 = MISMATCH — **corrected
2026-09-09: of the 17,332 "missing" usage rows only ~490 were EMFILE losses; the rest were
collector duplicates present only in SQLite, see
`docs/incidents/2026-09-09-usage-ledger-duplicates/`**), forwards were invalidated
("Device or resource busy") and re-opened. Requests during the overnight benchmark
(13k–33k rows/h) saw transient 502s. No worker was lost.

**Evidence (taken before the 10:37 restart):** 672 fds open, **641 of them
`/dev/null`**, 22 sockets. Previous process lifetime 21:48 → 10:37: 151 forward
opens, 137 forward invalidations, 4 ssh-master restarts. First EMFILE line 00:19:05.

**Root cause:** NOT yet identified. A reproduction on the same interpreter
(venv Python 3.11.13) of every asyncio-subprocess pattern ssh.py uses
(`DEVNULL` stdout/stderr with `wait()`, `wait_for`+`kill`, `stdin=DEVNULL`,
`PIPE`+`communicate`) leaks nothing. The leak correlates with forward churn under
load; the `/dev/null` handles are the only anomaly. Watch is now in place to tie
growth to log events.

**Remediation done 2026-09-08:**
- 10:37 restart (v0.3.18 deploy) cleared the table (16 fds).
- `gateway-admin pg-backfill` (17,332 rows, 20 s) → `pg-parity` **OK**. The 1b gate
  needs a fresh green nightly run (tonight 03:35).
- v0.3.19: `/health.process.open_fds` census by class + soft limit,
  `/metrics llm_gateway_open_fds{kind}` / `llm_gateway_open_fds_limit`, and a
  `fd census` WARNING line whenever the total grows by ≥32.
- GATEWAY_HOST unit drop-in `30-fdlimit.conf`: `LimitNOFILE=65536` (effective since the
  11:0x restart; standby still 1024 — apply the same drop-in there).

**Next:** correlate the `fd census` lines with `forward open`/`invalidated`/
`starting ssh master` events over tonight's benchmark; if `/dev/null` grows in
step with forward opens, instrument `SSHMaster.open_forward`/`cancel_forward`
(candidate: asyncio subprocess transports never closed on the invalidation path
under EMFILE pressure — a cascade once the first limit hit, which would explain
why the count is bursty, not linear).
