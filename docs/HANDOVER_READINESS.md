# Handover readiness

Status: included in the v0.7.1 candidate on `release/v0.7.1`, from the reviewed
`feature/handover-readiness`. Not tagged or deployed. See the internal v0.7.1 release notes. It closes the
first pre-enforcement gate recorded in `docs/PRIORITY_HISTORY_READINESS.md` section 6 and
the internal v0.7.0 release notes.

## 1. The problem

A deploy, a certificate rotation and the standby's upgrade are all hand-overs: `llm-gateway-ctl
handover` starts the idle systemd instance on the same port (SO_REUSEPORT) and stops the old one
once the new one serves. Two things let the new instance take requests too early:

- **It listened before its startup.** `bind_listen_socket` called `listen()` as the process
  started, before the lifespan startup (schema, Postgres writer, SSH master, loops). From that
  moment the kernel sent it a share of new connections, which waited in its backlog until startup
  finished. This is not new; it has been so since v0.3.22.
- **Nothing waited for its priority history.** Once enforcement is on, an instance whose history
  is not ready sends the neutral level 20 to managed workers and refuses scheme requests (v0.7.0,
  `docs/PRIORITY_HISTORY_READINESS.md`). A successor is never ready at the moment it starts: it
  has to read its ledger to the end, complete a full shared pass and see the other gateway's
  current mirror audit. In B4 and on the production gateways that takes 5 to 30 s.

The control script could not have caught either: the kernel decides which listener answers a
probe on the shared port, so `/health` cannot single out the new instance.

## 2. What changes

**The gateway (`gateway/llm_gateway/handover.py`, `main.serve`).**

- The socket is bound at start but listens only when uvicorn creates the server, which happens
  after the lifespan startup has returned. Until then the instance receives no connection at all.
- The last startup step is the join gate, `wait_to_join`:
  - when the port *refuses* a connection (nobody listens: a cold start, a `restart`, a
    recovery), it joins at once, ready or not, because an unserved port is worse than neutral
    priority. A refusal is the only proof of absence: a probe that times out, meets a full accept
    queue (a busy old instance drops new SYNs) or fails locally (EMFILE) is *unknown* and keeps
    the wait going, like a serving peer, until history is ready or the control script aborts
    (P2, review of 6118223);
  - with another instance serving, and readiness in force, it waits until its own priority
    history is ready. "In force" (`[gateway] handover_wait = "auto"`, the default) means
    `[priority] mode = "enforce"` with at least one model, or the scheme enabled: the two cases
    where readiness changes what a request gets. `always` waits in every mode, `never` never;
  - the wait has no deadline of its own; the control script owns it. A stop request while
    waiting ends startup without ever listening (`JoinAborted`; uvicorn exits with its startup
    failure status).
- Progress for the control script goes to `<[gateway] instance_status_dir>/<instance>.json`
  (default `~/.config/llm-gateway/instances/`): `state` (starting, waiting, joining, listening,
  aborted), `ready`, `reason`, `waited_s`, and the join result. Only `serve()` writes it, and only
  with `LLM_GATEWAY_INSTANCE` set (the systemd units set it).
- `/health.process.join` reports how the answering instance came to listen: result (`no_peer`,
  `ready`, `not_required`, `override`, `disabled`), seconds waited, and the history reason if it
  joined unready.

**The control script (`scripts/ops/llm-gateway-ctl`).**

- It waits up to `LLMGW_HANDOVER_TIMEOUT` (300 s) until the new instance's own main process
  (systemd's MainPID) holds a listener on the port (`ss -p`), not merely until there are two
  listeners. It prints the new instance's status line every 30 s.
- On the deadline, or if the unit fails, it stops the new instance, which exits without having
  listened, and returns 1 with the new instance's reason. The old instance is never touched: it
  keeps serving, enabled. `llm-gateway-pull` treats this like any failed hand-over (rollback of
  the files, hold marker).
- `handover --no-history-wait` is the operator's emergency path (a fix that must ship while
  history cannot become ready): it writes `<instance>.no-history-wait` for the new instance only,
  for this hand-over only, and removes it afterwards.
- `status` shows each instance's MainPID, whether it listens, and its status line.

## 3. Behaviour by situation

| Situation | Before | Now |
|---|---|---|
| Hand-over, observe mode (production today, `auto`) | new instance gets connections from process start | gets none until its startup is done; no history wait |
| Hand-over, enforcing, history ready in time | as above, then neutral levels until ready | joins once ready; the old instance serves meanwhile |
| Hand-over, enforcing, history not ready by the deadline | joins anyway, neutral levels and scheme refusals | aborted; the new instance never listened; the old one serves |
| Cold start, restart, watchdog recovery | listens at once | listens after startup, no history wait (the port refused: nobody else serves) |
| Peer probe inconclusive (timeout, full accept queue, EMFILE) | n/a | treated as a serving peer: waits for ready history or the control script's deadline |
| Emergency, `--no-history-wait` | n/a | joins after startup, unready if need be (no probe) |

A cold start whose probe stays inconclusive and whose history cannot become ready (for example
Postgres down) does not listen until the deadline; the operator then uses `--no-history-wait`.

The old instance's drain is unchanged (no new connections after SIGTERM, up to
`graceful_shutdown_seconds` for in-flight requests).

## 4. Validation

- `gateway/tests/test_handover_readiness.py`: the gate (every result, a peer leaving while
  waiting, a stop while waiting, the override naming one instance), the status file, the peer
  probe, the config. P2 regressions: a probe timeout and EMFILE are unknown, not absence, and
  keep an unready successor waiting; a real listener with a full accept queue keeps it waiting
  (status `peer: unknown`, reason "cannot tell whether another instance serves the port");
  unknown then ready joins as ready, unknown then refused as `no_peer`; the override still wins
  without probing.
- `gateway/tests/test_bluegreen.py`: a bound successor takes no connection until it listens,
  then a share; a bound socket alone refuses connections; the legacy cutover is still blocked.
- `gateway/tests/test_ctl_handover.py`: the real bash script against a fake systemctl and ss.
  Success only once the new MainPID listens (another listener does not count), abort at the
  deadline with the new instance's reason and the old one untouched, a failed unit, the override
  handed to the new instance only, cold start, `status`.
- B4 scenario `handover` (`scripts/b4/b4.py`, `scripts/b4/fake_systemctl.py`): the real control
  script hands gateway B's real port between two real gateway processes (units @a/@b through a
  fake systemctl that refuses every other unit), with B's shared-history reads cut through the
  harness proxy. Cold start joins at once; with history cut the hand-over aborts at its deadline,
  the successor never appears among the port's listeners and @a answers every request; with
  history back the successor joins only when ready and answers no request unready; the override
  joins without waiting. Run record: section 6.

## 5. Rollout

The release that carries this changes production behaviour in one way only while priority stays
in observe: a successor gets connections after its startup instead of during it. Production's
hand-overs then wait for the new instance's startup (a few seconds on both gateways). The history
wait itself stays inactive (`auto`, observe, no models) until enforcement or the scheme is
switched on, which is a separate approval. To exercise the wait in observe before then, set
`handover_wait = "always"` on a host (a configuration change, separately approved).

## 6. Run record

- **Review of `6118223` (2026-10-29), P2:** `peer_listening()` read every OSError as "no peer";
  a probe timeout, a local EMFILE and a real listener with a full accept queue each returned
  `join=no_peer` with history unready (the last after 0.5 s, the old socket still listening).
  Fixed: `probe_peer()` is three-valued and only a refusal is absence. The reviewer's
  reproduction, unchanged, now blocks in all three cases (nothing in it stops the wait; bounded
  at 15 s, none joined); the maintained regressions stop it explicitly.

- **Removal checks** (each protection taken out, the three test files run): 11 of 11 caught
  (9 on `97b3da6`, 2 added with the P2 fix): listening at bind, startup skipping the gate, the gate
  ignoring readiness, joining beside a serving peer, an unknown probe counted as absence, every
  probe error read as a refusal, ignoring a stop, ignoring the override, the control script
  counting listeners instead of the new MainPID, leaving the new instance running on abort,
  leaving the override behind.
- **Local CI on `97b3da6`**: all five jobs passed (1,685 tests per Python, 106 Postgres tests);
  status `local-ci/STANDBY_HOST` posted.
- **B4 on `97b3da6`** (`ci-local/runs/97b3da6f6b6c-20261028-155001/b4-handover-and-load-97b3da6.json`):
  the ten existing scenarios passed unchanged (load, revocation, priority history, history
  readiness, both Postgres outages, break-glass, rollback, SIGSTOP, failover), so listening after
  startup changed nothing they measure. `handover` passed 10 of 11: with the history cut the
  hand-over aborted after 40.5 s with the successor's reason, the successor never appeared among
  the port's listeners and @a answered all 208 probes; with the history back the successor joined
  1.0 s after starting, ready, and answered 18 probes, none unready. The override check failed on
  the harness, not the gateway: the control script showed the new instance listening with
  `join=override after 0.0 s`, but the scenario's single `/health` probe reached the old instance,
  which was still draining. The scenario now asks the new instance on fresh connections and reads
  its status file; the rerun on the head commit is recorded beside the CI run of that commit.

- **Review of `9cb2876` (2026-10-29):** the tri-state peer probe closes the timeout,
  EMFILE and full-accept-queue bypass. All 51 maintained handover tests pass. A related
  control-script gap was found: cold start and legacy migration ignored `--no-history-wait`
  and could reuse a stale override. All handover start paths now set and clear the override
  through the same helper. Six isolated regressions cover explicit override, stale marker
  removal, and failed-start cleanup; five fail on `9cb2876`.
