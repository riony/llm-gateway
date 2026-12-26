# Pre-cutover verification (v0.5.13)

Ships disabled: without a `[replacement_verification]` section (or with `enabled = false`)
replacements take the existing path, and the live tiers are unchanged. Enabling it for a
group is a separate, approved configuration change, after deployment to both gateways and
the head and a real-engine rehearsal. No worker replacement or live inference is part of
the release. course-101 is excluded.

v0.5.9 to v0.5.12 were tagged with `__version__ = "0.5.8"`; v0.5.13 aligns it again.

## Scope

An opt-in gate for operator replacements and the configured groups' pre-walltime
replacements. It supports a single keyed SGLang or vLLM text model submitted by the
gateway account. Cohost, identity-account and media replacements are refused when
the gate is enabled for their group; existing groups without the gate are unchanged.
Group backend-argument overrides are not supported in this first version. Put the
intended settings in the model TOML before starting verification.

Operator replacements (`/replace`), any replacement where `config_digest` changed, and any
replacement whose predecessor lacks an attested verified baseline bound to its current
incarnation (`<old_job>.verify-approved`) require manual approval. Pre-walltime renewals
auto-release (`actor: "auto:pre-walltime"`) only when an attested baseline exists for that
exact predecessor incarnation, `config_digest` matches that baseline digest, and all
automated verification checks pass.

A pre-walltime renewal that ends in a verdict on its candidate (a failed report, an
operator rejection, or an approval that runs out) cancels the quarantined candidate and
suppresses automatic renewal of that predecessor.

With leases (production) the authority is a Postgres row of its own
(`prewalltime_failed:<old_job>` in `submit_leases`, owner `prewalltime-failed#<operation>`,
90 days, which the startup orphan-lease sweep never removes). It is written first, in one
statement and only while the failed operation still holds its replacement lease
(`replace:<old_job>`, locked for that statement): an operation whose lease expired (for
example Postgres was down longer than the lease) or was taken over suppresses nothing, so
an operator retry in between is never undone. While the operation holds its lease, an
operator retry is refused as a replacement in progress. Only then is the replacement lease
released and the shared marker (`<old_job>.replace` with `phase: "prewalltime_failed"`)
written. The marker carries the details for `/health` and is
never written without its record, so a marker with no matching record is obsolete: it
suppresses nothing and the active gateway removes it. Every gateway, passive ones
included, brings its view in line with the records on every replacement pass, so a
suppression cleared anywhere is cleared everywhere, and a gateway started later (restart,
handover, failover) shows it under the predecessor's job id in `/health` `replacements`
(`source: "postgres"`). The operation id in the record's owner is its generation: a
gateway with a pending marker write checks before and after writing that the record still
belongs to its operation, so an obsolete writer never restores a cleared suppression. If
Postgres cannot be read, nothing renews. Without leases (development, one gateway) the
marker is the record and clears are not coordinated between gateways.

The suppression ends with an explicit operator `/replace` (even one then refused, for
example for capacity), a confirmed stop of the predecessor, or once PBS, asked by the
active gateway's reaper about that job, reports it ended (exiting, finished or unknown).
That check does not depend on the worker registry, which is empty once the last worker
exits, and a failed or empty PBS answer never clears anything.

Other failures of a pre-walltime renewal (a candidate that dies while booting, a
cold-start timeout, a lost marker or lease) say nothing about the candidate. They are
retried after a back-off (300 s, then 600 s) and suppress only after three failures in a
row (`prewalltime_retry` in `/health`). The back-off and the count are per gateway
process: a restart or handover starts them again, so the replacement lead window, not the
count, bounds how many boots a persistent fault can cost. A renewal refused before
anything is submitted (no capacity, another operation in progress, an unusable launch) is
retried on every pass and shown as `prewalltime_deferred`, with an alert after three
refusals.

Model weights/backend changes under an existing served model name still require manual
approval because `config_digest` changes. Moving an alias to a separately named model is
still a separate configuration operation; this feature does not intercept arbitrary
group-file edits or change tier aliases.

## Configuration (example only, not installed)

```toml
[replacement_verification]
enabled = false
groups = ["gateway-admin"]
models = ["deepseek-v4.1-flash-1017-vllm"]   # v0.5.14; empty = every model of the groups
timeout_seconds = 180
approval_seconds = 600
max_tokens = 1024
anthropic = true
tools = true
```

`models` (v0.5.14) narrows the gate to those served names within `groups`: listing only the
medium model leaves the group's other models on the existing replacement path. Without it,
the gate covers every model of the listed groups (the v0.5.13 behaviour). A replacement
started with `verify_only=true` needs the gate to cover that model.

Per-model timing (v0.5.14) lives in the model TOML's `[gateway]` section:
`cold_start_max_seconds`, `replacement_lead_seconds`, `verification_timeout_seconds` and
`verification_approval_seconds` (see CONFIGURATION.md). A replacement resolves them once and
keeps them on the operation, so the successor's boot wait, the replacement lease and marker,
the worker's quarantine deadline (verification + approval + 120 s) and the approval window
all use the same numbers. The submit claims and the request-path boot wait use the model's
readiness deadline too. The queued-job deadline is unchanged: a long lead never permits a
successor to sit in the queue. course-101 always gets the gateway-wide values. Setting any of
these keys changes the model TOML, and so the verification `config_digest`: the next
renewal after such a change waits for an operator.

Proposed medium settings, subject to the rehearsal (supported, NOT set by this release):

| Setting | Proposed | Reason |
|---|---|---|
| `replacement_lead_seconds` | 14400 (4 h) | conservative start for cold boots |
| `cold_start_max_seconds` | 10800 (3 h) | matches the model's `READY_TIMEOUT_S=10800` |
| `verification_timeout_seconds` | 300 | bounds the full synthetic suite |
| `verification_approval_seconds` | 900 | an operator must be present |
| drain (`graceful_shutdown_seconds`) | 300 (existing) | inspect long-running requests first |
| remaining allowance | 35 min | queueing, release acknowledgement, margin |

Explicit operator replacements always wait for manual approval. Same-configuration
automatic renewals auto-approve after passing; a model, backend or configuration change
waits for an operator. Requiring manual approval for every renewal would need a further
policy that does not exist.

Absent/disabled means the existing replacement path. Invalid settings fail configuration
loading (`max_tokens` must be in `16..4096`, default `1024`). course-101 cannot be listed.
Models declaring `[capabilities] tools = false` skip tool tests explicitly. Disabling an
API check is a change to the verification policy, not proof that the route works. Review
the `skipped` list.

Enable only after review, deployment to both gateways and the head, and an isolated
real-engine rehearsal. Same-digest pre-walltime renewals auto-release after passing all
checks, whereas any `config_digest` change waits for an operator; choose an approval
window and replacement lead time that leave room before walltime. The renewal lead must
cover the successor's boot, verification, approval, drain and a safety margin. The live
lead (`replacement_lead_seconds = 900`) cannot cover a medium-tier boot (18 to 75 min):
keep medium verification disabled until its own lead does (the per-model keys above), and
do not change course-101's timing for it. This gate does not
apply to ordinary cold boots or crash reboots with no predecessor.

## State machine and routing

`booting -> verifying -> awaiting_approval -> releasing -> draining -> retiring -> done`

A gated submit carries a random operation nonce, the SHA256 of its model TOML, and a
quarantine deadline `LLMGW_VERIFY_DEADLINE_S` (`timeout_seconds + approval_seconds + 120`,
default `900s`, validated in `60..86400`). Before submission the gateway verifies the
head's launcher/helper hashes. The job copies the model TOML to private tmpfs, checks its
digest, and uses that snapshot. Its registry state is `verifying` after engine readiness,
and its self-registration outbox pushes also report `verifying` while quarantined. That
state is persisted in both the file registry and Postgres (schema 11), and is never a
routing candidate, even if it is the only worker, a marker expires, the primary
disappears, or a gateway restarts. Its periodic registration preserves quarantine while
idle or generating synthetic verification responses.

Tests use a temporary SSH forward to that exact job, including when testing its
served alias names. They do not route through a gateway alias, use a user token,
the gateway proxy, its cached serving forward, or the usage/billing ledger.
Only synthetic prompts are used. The temporary forward is closed afterward.

After a passing report and approval (human approval or same-digest `auto:pre-walltime`),
the gateway rechecks configuration, worker incarnation, active role and replacement
ownership. It writes a private atomic permit `<registry_dir>/<jobid>.verify-approved`.
The job accepts it only if operation, model TOML digest, job, endpoint, start time, group
and worker-key/priority flags match. Only then does the job set `LLMGW_VERIFY_RELEASED=1`,
advertise `ready` in both the file registry and self-registration outbox, and stop
re-validating the permit on subsequent idle ticks. The gateway observes this
acknowledgement and performs the existing coordinated cutover/drain/retirement.

A permit is retained for the running job's lifetime, so later heartbeats and gateway
restarts cannot undo an approved cutover. It contains an audit record, no key or user
content. When the worker exits (`remove_registry`), is stopped via `stop_worker`, or is
reaped as a stale registry entry (`_reap_stale_registry`), `<jobid>.verify-approved` is
removed alongside `<jobid>.json`.

## Checks and evidence

- Anonymous and deliberately wrong-key requests must receive 401 on model listing
  and SGLang's server-info endpoint or vLLM's `/version`. A real key is then used for the remaining checks.
- The expected served model must appear in `/v1/models`.
- SGLang `/get_server_info`: exact model path, context length, TP size, logging off
  and the expected priority flag. Unknown response shapes fail closed.
- vLLM production mode: `/version` must answer with a version, and `/v1/models`
  must contain the canonical name and every `VLLM_SERVED_ALIASES` name, each with the
  expected `root` weights path and `max_model_len`. Each alias also gets a synthetic
  chat request, since a listing alone does not prove inference accepts it.
  `/server_info` is not used and dev mode must not be enabled for this gate.
  Tensor-parallel size, request logging and scheduler policy are not proven by
  those endpoints. The report names this limitation; the operator must confirm
  those launch settings before approval. The registry's priority flag is only
  a declaration, not proof of the engine's scheduling policy.
- Chat must return non-empty answer content without raw thinking/parser delimiters.
  Default `max_tokens` is `1024` (configurable up to `4096`) so reasoning models have
  headroom to finish thinking before emitting an answer. If a response contains
  `reasoning_content`, `reasoning`, or `thinking` blocks without final answer `content`
  in chat, alias chat, streaming, Anthropic, or multi-turn tool checks, verification
  fails explicitly with `reasoning exhausted max_tokens before final answer`.
- Streaming must produce answer content and terminate with `[DONE]`. TTFT and elapsed
  stream time are reported as advisory measurements, not performance acceptance gates.
- Anthropic-format chat when enabled, plus a forced tool call and its second-turn
  result when tools are supported/enabled.

Each report binds the worker incarnation, full model TOML, group settings, gate policy,
verification suite and relevant runtime files. Configuration or worker changes and
approval expiry invalidate it. Runtime API adapters are tested against synthetic
fixtures; validate each actual deployed engine build in the isolated rehearsal before
activation. A path match is not a cryptographic proof of weights contents. These checks
are smoke tests, not a benchmark, determinism guarantee or long-context quality test.

The existing plain-HTTP listener takeover limitation remains. This gate does not add
worker TLS or make a worker API key prove the listener's identity.

## Operator API

Use the existing owner/superadmin token mechanism, with credentials read privately.
No token should be pasted into these examples or stored in reports.

1. `POST /v1/admin/workers/{old_job}/replace` starts the gated replacement if its
   group is enabled. It returns 202; GET the same URL for progress and the report.
2. At `awaiting_approval`, inspect every check, `skipped`, limitations and binding.
3. `POST /v1/admin/workers/{old_job}/verification/approve` with JSON
   `{"operation":"<op from status>","report_id":"<verification.report_id>"}`.
   Repeating an approval, another operation/report, expired evidence, a changed
   worker/configuration, a passive gateway or another group's owner is refused.
4. To reject, use the same body at `/verification/reject`.
5. Poll the existing replacement status through retirement. A failure after cutover
   uses the v0.5.3 retire-only recovery; never re-POST replace to retire a predecessor.

For a rehearsal, `POST .../replace?verify_only=true` boots, tests and confirms
cancellation of the candidate without changing traffic or asking for approval.
A successful rehearsal reports `done` with `rehearsal: true`; it is not a cutover.

## Failure, restart and rollback

Failed tests, rejection and approval timeout leave the predecessor untouched and
attempt confirmed cancellation of the quarantined successor. Cancellation failure is
reported as `cleanup_pending`; the job remains `verifying`, never made routable as a
fallback. Inspect PBS and explicitly clean up that candidate before retrying.

A gateway shutdown/restart before approval loses the in-memory test report and approval
waiter, so it cannot approve the job after restart. Two independent mechanisms prevent a
candidate from remaining stranded on GPUs in `verifying`:
1. The worker enforces `LLMGW_VERIFY_DEADLINE_S` in its monitor loop and exits on its own
   if still in `verifying` once the deadline elapses.
2. On the active gateway, `replacement_loop` runs `_sweep_orphaned_verifying()` and
   cancels any `verifying` worker whose operation has no live in-memory task, no live
   shared replacement marker, and no active predecessor replacement lease. The sweep
   requires a fresh, clean marker read (`_markers_fresh_ok` with no `weka_failed` refresh
   issue) and coordinates cancellation with replacement leases when `lease_mode != "off"`;
   if marker or lease ownership is unreadable or uncertain, cleanup is deferred and the
   worker's own `LLMGW_VERIFY_DEADLINE_S` backstop remains in effect.

After a release permit is attempted, a timeout is ambiguous: the worker may already
be ready. Recovery therefore uses the existing coordinated successor drain rather
than treating it as never served. Retirement failures use the existing retire-only API.

Do not deploy/handover or change launch files during verification. If it happens,
quarantine prevents automatic promotion, but the operation needs explicit recovery.
Keep both gateways on this release before enabling the gate. The additive database
state constraint still accepts all old states; roll back with the gate disabled and
no verification operation running. Never turn a leftover `verifying` row into `ready`
by hand. Disabling the gate does not release a quarantined job.

## Review validation

Local tests cover both API formats, multi-turn tools, reasoning token exhaustion
diagnostics, failures, size/time bounds, authentication, exact report approval,
attested predecessor baseline recovery and same-digest pre-walltime auto-release,
persistence of pre-walltime failure suppression across restarts (Postgres record first,
marker for details), its clearing by operator retry, stop or the predecessor's end
(including with an empty worker registry) on every gateway, obsolete pending writers and
markers, failover, the first write fenced by the operation's lease (expiry, takeover, and
a concurrent fence change against Postgres),
retry with back-off for failures that are no verdict on the candidate, alerts for
persistent pre-submit refusals,
configuration/worker changes, quarantine after restart/cleanup failure, orphaned
`verifying` deadline and fresh-evidence/lease-coordinated gateway sweep,
self-registration outbox state consistency, permit cleanup on exit/stop/reap,
rehearsal, operator access and legacy replacement behaviour. Postgres CI includes
quarantine round trips and repeat migration. No production credentials, live gateway
endpoints, cluster commands or GPU jobs are used by tests.
