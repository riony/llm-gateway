# Plan: admission control, duplicate guarantees, and per-group submit identity

2026-09-15. Owner asks: (1) never leave a worker job queued when the GPU allocation is full —
fail the request instead; (2) guarantee no duplicate gateway jobs; (3) let a project owner
provide an SSH key so the gateway submits that group's jobs as the owner, not as CLUSTER_USER.

Status of the deployment matrix: GLM-5.3 (v0.5.18, EAGLE 5-1-6, HiCache write_back) and
DeepSeek V4.1 Flash (DSpark block 3) are promoted and stable; the audio endpoint shipped in
v0.3.39. The only open item from that track is the optional DeepSeek vLLM benchmark.

## 1. Admission control (shipped in v0.3.40, 2026-09-15; default `warn`, switch to `enforce` after a day)

**Problem.** A cold boot submits `worker_submit.sh` and polls for up to `cold_start_max_seconds`
(1500 s). When the project's GPU cap or the queue's free GPUs cannot fit the job, PBS queues it
indefinitely; the client has long timed out, and the job sits (lab-a: 16 queued jobs over
two days, cleared by hand). v0.3.37 stops *further* duplicates (503 "already queued behind a
limit") but still leaves the first queued job.

**Facts (verified 2026-09-15, all unprivileged):**
- Project caps: `qstat -Bf` → `max_run_res.ngpus = [p:<project>=N]` (all projects).
- In use: `qstat -f -F json` → sum of `Resource_List.ngpus` over `job_state == R` per project
  (0.23 s for 111 jobs).
- Free capacity: `pbsnodes -a -F json` → per node `state`, `Qlist`, available − assigned ngpus/ncpus.
- Queue limits: `qstat -Qf <queue>` (today only walltime and ACLs; parsed if present).

**Design.**
- `registry.pbs_capacity(spec, group)` runs the three reads (one SSH round trip each, cold path
  only) and returns one of: `ok`, `project_cap` (used + requested > cap), `no_node` (no node in
  the queue's Qlist with ≥ requested free GPUs and cores), `queue_limit`.
- In `_submit_inner`, before qsub: if not `ok` → `RuntimeError` naming the reason; the request
  path turns it into **503 with the reason** (`"project PBS_PROJECT_COURSE_B has 4/4 GPUs in use;
  a worker for qwen3-235b would queue, not start"`). No job is created.
- **Start deadline** for the race the pre-check cannot close (another job takes the last GPU
  between check and qsub): new config `boot_start_deadline_seconds` (default 300). The boot poll
  (`ensure_ready` / `ensure_ready_iter`, which since v0.3.39 already query the job every 30 s)
  fails fast when the job is still `Q` after the deadline: `qdel` it, release the marker, 503
  with PBS's comment. Perpetual/crash-reboot boots use the same path, so a crash-reboot into a
  full cluster gives one clean failure per hour-cap, not a queued job.
- Mode switch `admission_control = "warn" | "enforce" | "off"` (default `warn` for one day: log
  what would have been refused, then `enforce`). Same rollout pattern as `registry_mode`.
- `/health.admission`: mode, start deadline, counters of refusals / would-refuse by group:model:reason,
  and start-deadline kills. (A `/v1/admin/capacity` view for the dashboard is a follow-up, not in v0.3.40.)

**Not changed:** hand submits via `worker_submit.sh` (an admin may still queue on purpose);
route-only groups (they never submit).

**Tests:** mocked `qstat -Bf`, job JSON and `pbsnodes` JSON for each reason; the race (check ok,
job stays Q → qdel + 503); warn mode never refuses; perpetual boot refused counts as a failed
reboot, not a missing worker.

## 2. Duplicate gateway jobs: what is guaranteed today, and the last two gaps

Already in place: a submit marker (file) plus a Postgres lease (cross-gateway, CAS) claimed
before every submit (v0.3.13+); v0.3.36/37: PBS itself is consulted (`qselect` + `qstat -f -F
json`) and a queued or booting job for the same model **and group** is polled or refused, never
duplicated; v0.3.39: a boot whose job died or was held fails fast and releases its marker;
cohost siblings are claimed together. A 12 h watch after v0.3.37 found no duplicates.

Gaps closed in v0.3.40 (v0.3.41 fix: replacement successors are exempt from the ceiling — review finding 2026-09-16; the standby must be handed over on every release, it had sat on 0.3.31; `scripts/ops/llmgw-version-skew` now runs nightly on GATEWAY_HOST at 03:45 and flags any gateway not on the deployed tag):
- **A hard per-model ceiling.** Nothing today caps the number of *live* workers per served
  name; the "1 live + 1 test" rule is enforced by people. Add `max_workers_per_model` (default 1;
  set 2 in the group TOML for a canary window). The submit path refuses when
  `find_candidates(served)` (own + consented groups) already has that many live or booting
  workers. This also blocks a second group booting a model it could route to.
- **Visibility.** `/health.duplicates`: any (group, model) with more live jobs than allowed,
  computed from the registry every refresh, so a duplicate created by hand is visible in the
  dashboard within a minute.

## 3. Per-group submit identity (target v0.4.0, ~3 days + owner actions)

**Correction to the ask.** The gateway must never hold a user's private key. The working model
is the reverse: the **gateway generates a key pair per group**, and the project owner installs
the *public* key in their own `~/.ssh/authorized_keys` on the head, restricted to one forced
command. The owner gives us nothing secret; they can revoke by deleting the line.

**Design.**
- **Keys.** `llm-gateway keys generate --group lab-a` writes an ed25519 key to
  `~/.config/llm-gateway/keys/lab-a` (0600, GATEWAY_HOST + standby) and prints the line to install:
  `restrict,command="/usr/local/llm-gateway/bin/llmgw-submit-shell" ssh-ed25519 AAAA… llm-gateway/lab-a`.
  Group TOML: `[cluster] ssh_user = "<owner account>"`, `ssh_key = "keys/lab-a"` (the fields
  exist and are unused today).
- **Forced command** `llmgw-submit-shell` (the security boundary): accepts only
  `submit <toml-in-shared-tree> <validated flags>`, `qdel <jobid owned by this user and named
  LLM_*>`, `qstat`; rejects everything else and logs to syslog. With the key, the gateway can
  submit and cancel that group's workers as the owner, and nothing more.
- **Per-identity SSH master.** `SSHMaster` per (user, key), control socket per identity; routing
  forwards keep using the admin master (workers are reachable from the head regardless of who
  owns the job). `_submit_inner`, `stop_worker` and the reaper's `qdel` use the group's master
  when the group has one.
- **Shared, world-readable cluster tree.** `worker.pbs`, `_backends/`, model TOMLs and logs live
  under CLUSTER_USER's 0700 home today, unreadable by another account. Move the head sync target
  to `/usr/local/llm-gateway` (already on `worker.pbs`'s search path) or
  `/SHARED_STORAGE/llm-gateway` (0755); per-group log dirs.
- **Registration.** A worker running as the owner cannot write the registry dir in CLUSTER_USER's
  home. Use the existing HTTP self-registration (`LLMGW_REG_URL`, phase 2, live since v0.3.13)
  with a **per-group registration secret** in the owner's home (0600), and make the DB the
  registry of record for those workers (`registry_mode = enforce` is already the setting).
- **Billing and limits** follow automatically: the job runs as the owner with `-P <project>`,
  so PBS bills the project and applies its caps; admission control (§1) reads the same caps.
- **Pilot:** lab-a (owner's earlier decision). course-101 untouched. Layers: L1 = the owner
  runs `worker_submit.sh` by hand with the shared tree (zero code, proves the tree and the
  registration); L2 = the forced-command key path above.

**Owner actions needed:** pick the pilot account; approve the shared-tree location; install
the printed key line in that account's `authorized_keys`.

## Sequence

| Tag | Content | Risk |
|---|---|---|
| v0.3.40 | admission control (warn → enforce), start deadline, `max_workers_per_model`, `/health.duplicates` | low: cold path only, config-gated |
| v0.3.43 | `POST /v1/admin/workers/{jobid}/replace`: on-demand make-before-break reboot of a ready worker (successor with reason=replacement → ready → reroute → drain → qdel); `/health.replacements` | low: reuses the pre-walltime replacement and DELETE paths; old worker untouched until the successor is ready |
| v0.3.44 | review fixes: per-worker log/PBS routes check group ownership; cohost replica tunnels keyed per model; replace markers shared across gateways + peer in-flight drain (`peer_health_urls`); cohost replace waits for every model; replace refused when the successor would queue; confirmed qdel (DELETE 502 when unconfirmed); concurrent replace initiations serialized; duplicate-submit guard reads cohost `MODEL_TOMLS`; mid-stream upstream failures recorded as 502 and client cancels as 499 | low-medium: touches stop/DELETE and stream accounting; 50 regression tests, 46 of them fail on v0.3.43 |
| v0.3.45 | auth fails closed (empty or unreadable token store never means anonymous; `[auth] allow_anonymous` opt-in), token-store mutations under a cross-process flock with unique temp files | low: auth path only; a corrupt tokens file now yields 503 instead of an open gateway |
| v0.3.46 | replace ownership on a Postgres lease with op-scoped markers; publish-before-act for draining/retiring; successor re-validated from fresh snapshots before the qdel; failed replacements cancel the successor; submit claims tracked per job and swept; in-flight counts owned by requests (no reset on eviction/stop) + guarded responses that account never-started streams and pre-header cancels; capacity from the real cohost shape incl. memory; per-model duplicate guard; strict peer health | medium: touches the stream path and admission numbers; 41 new tests (39 fail on v0.3.45); cohost shapes verified live |
| v0.3.47 | successor unroutable until cutover and drained before a rollback cancel; per-claim ids in submit markers and lease owners (+ untrack on release, orphan-lease pid parse); single-snapshot successor readiness; token store: ctime fingerprint, 30 s retry, metadata errors as unreadable, file lock taken before the thread lock, admin token mutations off the event loop; memory in exact KiB; duplicate guard knows renamed launch TOMLs | low-medium: replace and claim paths; 20 new tests (18 fail and 2 deadlock on v0.3.46) |
| v0.3.48 | claim compensation (failed marker write releases the lease), release attempts marker+lease independently and stays tracked until both succeed, conditional rollback (keep the only ready worker; keep what cannot be published or is no longer owned), revoke group-scoped inside the store transaction, stale Postgres lease test fixed | low: failure paths of replace and admin ops; 14 new tests (11 fail on v0.3.47) |
| v0.3.49 | rollback cancels only with evidence the successor never served; group-scoped alternative check, re-checked during the drain and before the qdel; local marker cache follows what was published; shielded claim cleanup with `nojob:` tracking and cancellation-safe sweep; non-zero marker delete is a failure | low: rollback and cleanup paths; 15 new tests (12 fail on v0.3.48) |
| v0.3.53 | partial cohost readiness recorded as evidence + ownership checked before every cancellation; publishes beat in-flight scrapes and local removal is op-scoped; verbatim synthetic claim keys; marker+lease both compensated after a lost reply; blank-group workers are not alternatives | low: rollback and claim cleanup edges; 12 new tests (all fail on v0.3.52) |
| v0.3.54 | DB-down fallback claims are compensated; removal records are operation-scoped so a new owner's marker survives an overlapping scrape | low: claim and marker bookkeeping; 8 new tests (6 fail on v0.3.53). Replace series frozen here pending the live ASR replacement test |
| v0.3.55 | four ComfyUI generation builders: qwen-image-2.1 (gen+edit, 2k), z-image-turbo (6B), hidream-o1 (8B unified T2I), ltx-2.3 (22B audio+video → mp4/AAC); additive name-routed dispatch; weights staged + ComfyUI 0.27.0 → 0.37.0 on shared storage | low: new models only, no existing builder or dispatch path changed for existing names; each model smoke-verified on an H200 before release; 6 new tests |
| v0.4.0 | shared cluster tree + head sync, per-group SSH master, forced-command shell, key CLI, per-group registration secret; lab-a pilot | medium: touches submit and registration paths; pilot-gated |

Rollback for either: deploy the previous tag; the config switches default to today's behaviour.
