# Stop confirmation fix: v0.6.7, released 2026-10-27

Status: released as v0.6.7 (`64d72d0`) on 2026-10-27 and deployed to GATEWAY_HOST and the
standby. Hosted CI was unavailable (Actions minutes exhausted); the owner accepted a
passing local CI report on that exact commit under the temporary rule and approved
tagging and deployment separately. The text below is the release candidate record.

Baseline: v0.6.6 (`0d7c8b6`, failover containment, deployed 2026-10-26). It changes no
launcher, model file, group file, schema or production configuration, and needs
no worker relaunch. course-101's jobs and launcher are untouched. The shared stop
API's safer confirmation semantics apply to any future operator-requested stop,
including a multi-model job.

## Release notes (v0.6.7): what operators will see

- `DELETE /v1/workers/<jid>`, retirements and cleanup stops never force-delete.
  PBS confirmation can take five minutes, plus up to five seconds of local SSH
  cancellation cleanup. Ownership/registry reads and registry cleanup have
  separate timeouts; this is not an end-to-end HTTP response deadline.
- A stop that cannot be confirmed (job still active or exiting at the deadline,
  lost delete reply, SSH timeout, reconnect or local spawn failure) returns HTTP
  502 with `stopped=false` and the failed step; registry and forwards are kept.
  A lost reply may still mean PBS accepted the delete. Retrying is safe: it reads
  PBS first and sends no second delete to an exiting job.
- `job_ended=true` with `cleanup_pending=true` means the job ended and only the
  registry cleanup is outstanding; a retry finishes it. Authority refusals stay
  503 `control_authority_unavailable` (v0.6.6).
- A retiring predecessor stays excluded from routing on every gateway for the
  existing 24-hour recovery window if its stop is unconfirmed.
- Rollout is as for v0.6.6 (the internal failover-containment notes, "Rollout and
  rollback"): tagging deploys GATEWAY_HOST; upgrade the standby by hand immediately
  after, then verify both. A rollback is a new commit with a matching
  `__version__`, not a re-tag; it restores automatic forced deletion.

## Problem

The previous stop path polled three times five seconds apart, then automatically
used `qdel -W force` if PBS still reported the job active. PBS can take several
minutes to terminate a job normally. It also treated `E` (exiting) as proof the job
had ended. An SSH timeout during delete or confirmation escaped as HTTP 500, even
though PBS may already have accepted the deletion.

## Behaviour

- Read PBS first. `F`, `X` or an explicit `Unknown Job Id` confirms termination.
  Missing, malformed or failed output does not. `E` means termination is underway.
- If already exiting, wait without sending another delete. Otherwise send one
  normal delete through the existing authority and submit-identity checks.
- Poll every five seconds over a 240-second grace window; the final state read
  retains its 20-second SSH timeout. This gives the observed roughly three-minute
  shutdown time some margin; it is not a promise that PBS will finish. The entire
  PBS confirmation sequence, including SSH, has a 300-second deadline, followed
  by at most five seconds for local SSH cancellation cleanup.
  Ownership/registry reads and cleanup retain their separate existing timeouts.
- Never escalate an ordinary stop/retirement to forced deletion. Even a fresh
  `qstat` cannot prevent PBS entering `E` between its reply and a forced delete.
  A job still active at the deadline stays unconfirmed for operator investigation.
- A lost delete reply or timeout yields HTTP 502 with `stopped=false` and the
  failed step in the delete diagnostic. It is not evidence the delete did not run.
  Keep registry and forwards until the job's end is confirmed. A replacement keeps
  its existing retire-pending handling; retry retirement, not replacement.
- Before retirement, publish the existing 24-hour recovery exclusion rather than
  a five-minute marker. Peers keep excluding the predecessor through registry
  refresh, reconnects, confirmation and cleanup, even if writing the subsequent
  failure marker fails. Successful retirement removes the marker as before.
  This retains the existing finite recovery window; it is not indefinite fencing.
- SSH reconnect failures have a distinct exception type and also return
  unconfirmed, including failures during ownership checks and registry cleanup.
  Authority refusals and unrelated programming errors are not classified as SSH
  failures. Deadline cancellation kills the local SSH child, including reconnect
  helpers, and allows five seconds to drain output and reap it. If inherited pipes
  remain open, the gateway logs cleanup as unconfirmed and closes its local
  transport rather than waiting forever. Further cancellation does not reset that
  deadline. This cannot recall a PBS command that has already reached the head.
- If only registry cleanup times out after a confirmed end, return HTTP 502 with
  `job_ended=true` and `cleanup_pending=true`. A retry sees the ended job and retries
  cleanup without another delete. Authority refusals remain 503; task cancellation
  still propagates.

The low-level force-capable helper remains, but no current caller requests force.
No operator scripts, canary installation,
PBS settings, or emergency manual procedures are changed.

## Isolated validation

`test_stop_confirmation.py` uses fake PBS replies, a fake clock and the real stop
state machine and HTTP route. It covers long normal exits, exiting at entry,
stale state changes, permanent active/exiting states, SSH timeouts, unknown PBS
output, idempotent retries, authority loss and cancellation. Existing stop,
retirement, identity and containment tests are updated to assert the new contract.
All SSH calls are replaced by test fixtures; no live worker is stopped or queried.
The reviewed remote-command inventory records the renamed read-only PBS sink;
normal deletes still use `_job_exec`.

Local validation on 2026-10-24: 32 new stop regressions pass on Python 3.11 and
3.12. The full suite passes 1,464 tests on each interpreter, including Postgres
in separate disposable loopback databases. Four temporary-copy mutations are
caught: accepting E as ended, allowing TimeoutError to escape, restoring automatic
force, and restoring the short grace period. Shell syntax, all 48 model TOMLs,
remote-command inventory and diff checks pass. Hosted CI is not a claimed pass.

Review follow-up, 2026-10-25: the three findings on `6982df8` are fixed on the
same branch. Seventeen additional cases cover peer exclusion after a 302-second
stop and a failed recovery-marker write, reconnect failure classification,
cancellation during exec/check/start/stop (including a second cancellation),
pipe draining, HTTP ownership checks, and preservation of non-SSH failures.
Reverting each of the three fixes in a temporary source copy makes its regression
fail. Test SSH wrappers always use temporary control-socket paths and fake
subprocesses; the pipe test uses only a local Python child.

The final full suite passes **1,481 tests with no skips on each of Python 3.11
and 3.12**, using separate disposable loopback databases. Dashboard CI checks
pass in a temporary deploy-tree copy; shell syntax, all 48 model TOMLs, the
sensitive-file scan and diff checks pass. A wheel builds offline from a temporary
source copy and contains the updated SSH code and containment module. An added
ownership test initially used mismatched synthetic groups; its fixture was fixed
before both final full-suite runs. No launcher, model or group files changed.
Hosted Actions remains unavailable; these are local results, not a hosted CI
pass or release approval.

Review follow-up, 2026-10-26: local process creation could still raise a plain
`OSError` during a connection check, master start or command dispatch, producing
HTTP 500 despite preserving job state. All SSH subprocess creation now uses a
narrow wrapper that converts `OSError` into `SSHConnectionError`. Control-directory
and diagnostic-file setup failures are classified too. The wrapper preserves
the original exception as its cause and omits command arguments from its message.
It does not wrap the authority callback, cancellation or unrelated caller code.
The existing stop handlers therefore return unconfirmed HTTP 502 without deleting
registry state or forwards; no caller needs a broad `except OSError`.

`test_ssh_spawn_failure.py` covers all six reported combinations: missing SSH
executable and file-descriptor exhaustion, each during check, start and exec.
Every case fails on `d79a83e` with HTTP 500 and passes with HTTP 502 after this fix.
Four additional cases cover local setup failures, authority-callback propagation
and preservation of the exception cause without including arguments in the
message. All use fake subprocesses and explicit temporary socket paths.

Local validation: all 63 targeted tests pass; the full suite passes **1,491 tests
with no skips on each of Python 3.11 and 3.12**, including Postgres in separate
disposable loopback databases. The six HTTP regressions were also run against a
temporary copy of `d79a83e` and all six failed at the expected 500-versus-502
assertion. The offline wheel build, remote-command inventory and diff checks
pass. No launcher, model or group files changed, and no hosted CI run, push, tag
or deployment was performed.

Additional review: cleanup now has the five-second deadline described above.
The stricter reviewer tests are maintained in `test_stop_cleanup_bounds.py`:
they allow multiple loop turns after a second cancellation and make the fake
child's wait depend on draining its output. Two more cases keep pipes open
indefinitely, with and without repeated cancellation, and require a bounded return,
an unconfirmed-cleanup warning and transport closure.

The orphaned-verifier sweep also bounds each stop at 600 seconds and holds its
lease for 660 seconds, covering the stop plus SSH cleanup and a safety margin.
It releases only after the stop returns or cancellation cleanup completes. Two
isolated tests exercise a second active gateway 330 seconds into a stop and a
stop that exceeds its operation deadline. This covers the current operation;
it is not a replacement for cluster-side fencing against arbitrary process pauses.

Validation of this follow-up: **1,497 tests pass with no skips on each of Python
3.11 and 3.12**, including Postgres in separate disposable databases. All five
temporary-copy mutations are caught: removing shielding, skipping pipe draining,
removing the cleanup deadline, restoring the 120-second lease, and removing the
orphan-stop deadline. This strengthens the earlier tests, which did not reliably
detect removal of shielding or draining. The offline wheel, reviewed command
inventory, scope and diff checks pass. No hosted CI, push, tag or deployment was
performed; course-101's launcher and configuration are unchanged.

Local-CI follow-up, 2026-10-27: the two B2 cancellation-during-send tests now
wait for an explicit send-entry event before cancelling, rather than assuming a
50 ms sleep reached that phase. A delayed-dispatch regression exceeds the old
sleep. Send entry, cancellation return, background settlement and test cleanup
have bounded waits with phase names and pending-task stacks on failure. Synthetic
regressions cover a missing signal, stuck settlement and cancellation-resistant
cleanup. These are test-harness changes only. A deterministic reproduction now
identifies a separate dispatch-cancellation race: on Python 3.11, cancellation
that lands as the slot's dispatch mark completes can be swallowed by
`asyncio.wait_for`, leaving the request waiting for the upstream answer. The same
reproduction propagates cancellation on Python 3.12. Load may change when that
window is hit; it is not evidence against a code defect. The revised send-entry
test deliberately tests a later phase and does not cover this race. The production
fix and its boundary regression are tracked separately on
`fix/slot-cancellation-race`; they are not part of this stop-fix candidate.
The full validation also exposed an independent timing assumption in the local
child-pipe test: its 100 ms timeout could expire before subprocess creation
returned. That test now establishes child readiness before timing cleanup, and
covers a setup delay longer than the old deadline. It still uses only a local
Python child and never invokes SSH.
