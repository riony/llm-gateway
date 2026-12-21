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

## 3a. v0.4.0 contracts (revised 2026-10-13, BEFORE any code)

External review of the section 3 design found five gaps; this section supersedes section 3
where they differ. Nothing below is implemented. Schedule is provisional: "~3 days" is an
estimate, and even a disabled release ships only after the isolation and regression gates
in 3a.7 pass.

**3a.1 Two gates, not one "zero-code" trial.**
- *Gate L1 (manual, no gateway code):* the pilot account runs `worker_submit.sh` by hand
  from the shared tree. Proves only: filesystem access (tree, containers, weights, caches),
  launch, and that PBS records the job as the pilot account on the pilot project. The worker
  must NOT register (no registration secret given to it), because today's endpoint cannot
  bind it to a group.
- *Gate L2 (needs 3a.4):* registration with a per-group secret and a server-bound group.
- *Gate L3 (needs 3a.3 + 3a.5):* gateway-driven submit/cancel through the forced command.

**3a.2 Shared code vs writable state.**
- `/usr/local/llm-gateway` (standing install rule; the project-volume alternative would need
  an explicit exception): READ-ONLY code tree, owned CLUSTER_USER, 0755 dirs / 0644 files,
  synced from the release (bin/, pbs/, _backends/, models/). No logs, registry or state in it.
- Per-group writable state in the OWNER's space, created by the owner, 0700:
  `~<owner>/.llm-gateway/{logs,state}` (worker logs, PBS output, run scratch). The launcher
  takes the state dir from the identity (3a.3), never from the tree. Today the worker writes
  beneath the install tree (`scripts/worker_submit.sh` ~205): that write path moves.
- No shared writable registry dir: registration is HTTP only (3a.4).
- Access checks, split by where the paths exist (verified 2026-10-15: `/SCRATCH_STORE` and
  `/usr/local/containers/*.sif` do not exist on the head; the containers README says they are
  visible on compute nodes only):
  - *On the head, as the pilot account, before L1:* read the shared tree; read the model's
    `container_home` SIF (for the SGLang models
    `/SHARED_STORAGE/applications/containers/sglang.sif`, a symlink to
    `sglang-v0.5.14-cu130.sif`; the chain is traversable for `PBS_PROJECT_GROUP` through the
    0770 `gp_hpcadmin`); create the state dir.
  - *On a compute node, inside the L1 job itself:* the job's first step prints and checks read
    access to the model's `container` SIF (`/usr/local/containers/...`, the path 29 model
    TOMLs use), its `weights_dir` (`/SCRATCH_STORE/llm-models/...`) and the backend caches,
    and fails fast with the failing path. Caches that are written must be per-group (in the
    state dir), never shared writable.
- `worker.pbs` writes the shared storage registry JSON today. A worker running under a group identity
  must skip that write (it cannot write CLUSTER_USER's registry dir, and must not fail or fall
  back): registration is HTTP only for those workers.

**3a.3 Forced-command contract (`llmgw-submit-shell`, the security boundary).**
- Each key is bound at generation time to ONE (group, account, project, allowed-models list):
  the `authorized_keys` line is `restrict,command="/usr/local/llm-gateway/bin/llmgw-submit-shell
  --group <pilot-group>"`, and the shell reads that group's binding from a file in the read-only
  tree; it also checks `id -un` == the bound account. Nothing in the client's command can
  change the binding.
- Accepted commands (from `SSH_ORIGINAL_COMMAND`, parsed as argv, no shell evaluation):
  `submit <model-name> [--walltime HH:MM:SS] [--hosts nodeNN]`,
  `qdel <jobid>`, `qstat <jobid>`. Everything else is rejected and logged (syslog).
- `submit`: model NAME (not a path) must be in the allowed list; resolved inside the tree with
  `realpath` and refused if it escapes it (symlinks included); flags whitelisted and range-
  checked (walltime cap, node-name pattern); the job's project is the bound project, never a
  flag; the environment passed to qsub is built by the shell, client env ignored
  (`restrict` + no `PermitUserEnvironment`); the job carries `LLMGW_SUBMITTED_BY=gateway`,
  `LLMGW_GROUP=<group>` and a per-submit claim id in `Variable_List`.
- `qdel`/`qstat`: allowed only if the PBS job's owner is the bound account AND its
  `Variable_List` has `LLMGW_SUBMITTED_BY=gateway` and `LLMGW_GROUP=<group>` (a job name
  `LLM_*` alone is not ownership).

**3a.4 Registration bound to a group.**
- One registration secret per group (owner's home, 0600, on the worker's path); the gateway
  maps secret -> group and IGNORES/compares the payload's `group` (mismatch = 403, logged).
  The global secret stays for CLUSTER_USER's own workers only.
- A registered worker is not routable until a PBS read confirms its job belongs to the
  group's account and carries the group's claim id.

**3a.5 Submit identity across the whole job lifecycle.**
- At submit time the identity (group, account, key id, claim id) is persisted WITH the job
  (submit claim, registry row and job_history), so later config changes cannot pick another
  account.
- Every cancel/inspect path uses the persisted identity's SSH master, not the shared admin
  master: queue-deadline cancellation, failed-boot cleanup, replace rollback, pre-walltime
  replacement, idle reaping, manual DELETE, and failover adoption on the standby (keys exist
  on both hosts). Today `_qdel` (workers.py ~3228) always uses the shared master: it gains an
  identity argument.
- If the identity's key is missing or refused: no fallback to the admin master (it cannot
  qdel another user's job anyway); the action fails loudly (alert + `unknown`), never "assumed
  stopped".

**3a.6 Out of scope here (separate changes, separate gates).** Request-priority enforce on
the fp8 worker and retiring the other qwen3.8 variants are two independent changes. The
Postgres cutover has per-store gates (registry reads are already DB-first; usage, tokens and
job history each need their own migration, primary-loss recovery and rollback test; two
clean parities are evidence, not sufficient).

**3a.7 Gates before tagging (even with the feature disabled).**
- Isolation tests: group A's secret cannot register group B; payload group ignored; forced
  command rejects path traversal, escaping symlinks, unknown flags, env overrides, foreign or
  non-gateway job ids, and a key used from the wrong account.
- Lifecycle tests: each path in 3a.5 uses the persisted identity, including after a config
  change and on the standby after adoption.
- Full regression suite; disabled-by-default proven (no group configured = byte-identical
  submit/cancel behaviour to v0.3.66).
- Live pilot (after the tag, owner approval): L1, then L2, then L3 with one boot, one
  request, one cancel, PBS billing checked.

**Pilot: see section 3b** (lab-a excluded: its trial project PBS_PROJECT_COURSE_B ends
2026-10-16; course-101 excluded).

## 3b. Pilot choice and build plan (2026-10-15)

### Pilot options (reviewed 2026-10-15; facts checked on the head, GATEWAY_HOST and the repo)

Every existing group (gateway-admin, default-group, lab-b, lab-a, course-101, demo-lab) submits as
`CLUSTER_USER` on `PBS_PROJECT`. **Correction:** demo-lab's header says it "proves the
key-selection path end-to-end", but no code uses `[cluster] ssh_user`/`ssh_key` (parsed in
config.py, unused in workers.py/ssh.py), so no separate-key path has ever run.

| Option | Account + project | Proves | Does not prove | Dependencies |
|---|---|---|---|---|
| **A (recommended for the weekend)** | `cluster-support` + `PBS_PROJECT` | a second Unix identity end to end: own key, forced command, per-group registration, persisted identity on every cancel path | billing or cap separation (same project as gateway-admin, no GPU cap) | none: account exists (bash, `/home/cluster-support` 0700, sole group `PBS_PROJECT_GROUP`, which is in the `SCHEDULER_QUEUE` and `SCHEDULER_QUEUE_DEDICATED` ACLs) |
| B (follow-up gate L4) | `cluster-support` + a new capped project | A, plus per-project billing and the admission cap-refusal path | - | a new AM project via the platform (not a weekend item) |
| C | `melvin` + `PBS_PROJECT` | the "real group owner" flow | billing separation | his agreement, availability and home |
| D | new service account | cleanest long term | - | platform identity system; heavier than a pilot |

Not usable: `CLUSTER_USER` (same identity as gateway-admin: proves nothing), project `PBS_PROJECT_ADMIN`
(zero-GPU limit per the 10-15 review; not re-checked), lab-a and course-101.

**Recommendation: A for the v0.4.0 pilot; B as gate L4 before a real tenant is onboarded**,
since A cannot show that billing and caps follow the project. Owner confirmation needed:
cluster-support is the team's shared support account.

**Pilot group: a NEW `groups/pilot-v040.toml`, not demo-lab.** demo-lab carries a cohost of
gemma-4-31b + qwen3.5-9b with `idle_timeout_minutes = 0` (never idles out) and a 336 h
walltime: reviving it would start a permanent two-model job. The pilot group:
`ssh_user = "cluster-support"`, `ssh_key` = the generated per-group key, `pbs_project =
"PBS_PROJECT"`, `queue = "SCHEDULER_QUEUE"`, `models = ["qwen3-4b"]` (1 GPU, SGLang, metrics on),
`placement = "separate"`, `idle_timeout_minutes = 30`, walltime cap 04:00:00 in the forced-
command binding. No users; one member token issued for the test requests and revoked after
the pilot (revocation: owner confirms twice).

**Accepted pilot risk (shared account).** Anyone who can log in as cluster-support can read its
registration secret and could register a fake worker for `pilot-v040`. Bounded by 3a.4: the
server binds the secret to that group only, and a registration is not routable until PBS
confirms a job owned by cluster-support carrying the group's claim id. The group has no users.

### Build plan (each item with its tests; nothing here changes existing groups)

| # | Work | Main files |
|---|---|---|
| B1 | Read-only tree: the release's head sync also fills `/usr/local/llm-gateway` (bin/, pbs/, _backends/, models/, etc/groups/); existing groups keep launching from today's path | `scripts/ops/llm-gateway-pull`, head-sync helper |
| B2 | Key CLI: `gateway-admin keys generate --group G` (ed25519, 0600, GATEWAY_HOST + standby), prints the `authorized_keys` line | `admin.py` |
| B3 | `llmgw-submit-shell` + per-group binding file `etc/groups/G.json` {group, account, project, models, walltime cap}; argv-only parsing, realpath containment, whitelisted flags, `LLMGW_*` markers, qdel/qstat ownership checks; syslog | `bin/llmgw-submit-shell` (new) |
| B4 | One SSH master per identity (own control socket); submit, stop, reaper and `_qdel` take an identity; routing forwards stay on the admin master | `ssh.py`, `workers.py` |
| B5 | Persisted identity {group, account, key id, claim id} on submit claims, registry rows and job_history (Postgres schema v7 + SQLite, new NULLable columns; v0.3.66 code must run unchanged on v7); standby adoption reads it; a missing/refused key = loud failure + `unknown` | `db/schema.sql`, `usage.py`, `workers.py`, `failover.py` |
| B6 | Registration: secret -> group map; payload group compared (403 on mismatch); routable only after PBS confirms owner + claim id | `main.py`, `workers.py` |
| B7 | Launch under an identity: state dir from the identity, shared storage registry write skipped, access self-check as the job's first step | `pbs/worker.pbs`, `scripts/worker_submit.sh` |
| T | Isolation (3a.7), one test per cancel path in 3a.5, schema v7 compatibility with v0.3.66 code, and a golden test that every existing group's submit/cancel calls are byte-identical to v0.3.66 | `gateway/tests/` |

Estimate: about 3 days of build plus review rounds. Even disabled, the tag waits for every
3a.7 gate and the owner's approval.

### Weekend window (provisional; owner sets the times)

| When | Step | Needs |
|---|---|---|
| Fri (working hours) | root creates `/usr/local/llm-gateway` (owned CLUSTER_USER); owner confirms option A; review rounds close | root, owner, reviewer |
| Sat 09:00 | ASR retirement (separate change, not part of v0.4.0) | owner token path |
| Sat afternoon | tag v0.4.0 with no identity group configured; deploy; fingerprints, skew, course-101 workers untouched | owner tag approval; Postgres + both SQLite ledgers backed up first; rollback = tag v0.3.66 content as a higher version (deploy-on-tag) |
| Sun | head checks as cluster-support; L1 by hand; then `pilot-v040.toml` + key line + `~/.llm-gateway` (0700); L2 registration; L3 gateway boot, one request, one cancel; PBS shows owner cluster-support, project PBS_PROJECT | cluster-support login (owner) |
| Fallback | if review is not finished: Sat ASR retirement and Sun L1 only (no code); tag early next week | - |

**Owner inputs:** (1) approve this plan for merge; (2) confirm option A (cluster-support); (3) root
creates `/usr/local/llm-gateway`; (4) cluster-support installs the key line and creates
`~/.llm-gateway` (0700); the account is already in a `SCHEDULER_QUEUE` ACL group (`PBS_PROJECT_GROUP`,
verified); (5) be available to approve the tag and to log in as cluster-support over the weekend.

## 3c. As built (v0.4.0, 2026-10-15) -- where it differs from 3a/3b

- **Forced command path:** `scripts/cluster/llmgw-submit-shell` (not `bin/`), so the
  existing head sync (pbs/ models/ scripts/) carries it; the key line is
  `restrict,command="/usr/local/llm-gateway/scripts/cluster/llmgw-submit-shell --group G"`.
  Python 3.9 (the head's interpreter), no shell evaluation of the request.
- **Persisted identity:** a dedicated table `job_identities` (SQLite + Postgres schema
  v7, first write wins) instead of new columns on submit claims / registry rows /
  job_history; the job's own Variable_List carries the same facts (LLMGW_GROUP,
  LLMGW_CLAIM, LLMGW_KEY_ID; owner = Job_Owner) as the last-resort lookup. A new table
  keeps v0.3.66 code (a rollback) unaffected.
- **shared storage registry write:** not skipped by a flag -- the forced command points
  REGISTRY_DIR at the account's private state dir, so the worker writes its JSON there
  (unseen by the gateway's scrape) and registers over HTTP only.
- **Binding overrides:** a binding may set `state_dir`, `pbs_bin` and `log` (used by the
  tests); the gateway's `keys binding/publish` never writes them, so production uses
  `~/.llm-gateway`, `/opt/pbs/bin` and syslog.
- **Registration secret:** created by the forced command in the state dir (0600) and
  fetched over the key's own channel by `gateway-admin keys enroll` -- it is never
  typed, printed or passed in argv.
- **Writability check:** the command refuses when the account can WRITE anything it
  trusts (os.access), which is the property that matters; the pull strips group/other
  write because identity accounts share the gateway account's POSIX group
  (PBS_PROJECT_GROUP).
- **Review of c20c35f (2026-10-15, seven findings, all fixed):** (1) group-bound
  registrations get a server-derived "id-<group>-<jid>__<served>.json" key; (2) PBS
  confirmation requires the job RUNNING, the registered model's TOML and the registered
  host among the job's exec hosts, and is bound to the endpoint (re-confirmed on change);
  (3) stored identities and the "id-" routing gate apply whatever the current config
  says, so a group switched off keeps both; (4) one control socket per (host, port,
  account, group, key id) and a `whoami` check of the forced command before a master is
  used; (5) identity rows are routed from Postgres in shadow mode, and an identity group
  needs dsn + shadow/enforce + registration configured; (6) bounded identity reads; (7)
  scripts/cluster in the runtime fingerprint and a head-copy hash check on deploy.
  Operational rollback to v0.3.66 is a checklist (SUPERADMIN_GUIDE section 5), not just
  the additive schema.
- **Review of 725fbdc (2026-10-15, four residuals, all fixed):** (1) an unconfirmed
  identity registration never enters the operational registry, a group-bound row never
  displaces a non-identity row for the same job + model, and stop/replace/log ownership
  is decided by PBS whenever identities are involved; (2) per-job worker key
  HMAC(group secret, claim) enforced by SGLang (passed through the environment + an
  in-memory --api-key shim, never a command line), proven on the live port by readiness
  and by the gateway's confirmation (401 without / 200 with), and sent by the proxy
  instead of the client's token; identity groups are limited to single-node SGLang text
  models; (3) an unreadable database keeps identity workers as last known and the
  mirror never deletes their rows; (4) a switched-off group's secret keeps registering
  its running workers. Rollback checklist gains a freeze step before draining.
- **Review of f2cc64f (2026-10-15, six residuals, all fixed):** (1) the proxy strips every
  client credential header (Authorization, x-api-key) for identity workers; (2) workers
  send the registration secret through a 0600 header file, never curl's argv (worker.pbs,
  all jobs; worker_multi.pbs -- course-101's launcher -- still does the old thing: owner
  decision, not changed here); (3) the gateway no longer discloses the worker key to
  check a listener: the JOB proves listener ownership on the node from the kernel socket
  tables (the port's LISTEN socket is an fd of its own server process tree) before its
  readiness probe and every 10 s, and the gateway only checks "401 without a key";
  (4) group-bound DB rows keyed by registration until confirmed, confirmation state per
  registration; (5) one side-effect-free admission view for refresh and the read-only
  preflight (unconfirmed -> unknown in both); (6) identity groups never split (admission
  and the forced command's --no-split).
- **Review of fb36069 (2026-10-15, five residuals; 2-5 fixed, 1 open for the owner):**
  (2) identity rows are de-duplicated by registration and, when the database was read,
  come only from that read: a cached "ready" copy can no longer outlive a row that now
  says "stopped" (or is gone) during an SSH outage; (3) refresh() and the read-only
  preflight share ONE composition (`_compose_registry`: source selection, failure
  handling, dedup, admission), so shadow mode and a database outage decide alike in both;
  (4) an unconfirmed registration's issue names its group and is additive: it matters
  only where that group's workers count, and it never turns a met ceiling into
  "unknown" (non-additive issues -- last-known rows, a failed file scrape -- still do);
  (5) worker.pbs rewrites the registration header from the current secret before every
  registration, and the forced command refuses `registration-secret --rotate` while the
  group has unfinished jobs (their worker keys derive from the current secret).
  **(1) is open:** if the server dies, a co-tenant on the same node that wins its port
  before the job's next listener check receives the worker key and requests. The check
  runs every 10 s, but that is a polling interval, not a bound: other work in the loop
  and registration propagation add delay. Options: A per-job TLS with the certificate
  pinned in the registration (closes it; slips the weekend); B exclusive nodes for
  identity groups (`place=excl`; closes it at a capacity cost, admission must count
  whole nodes); C accept it for an explicitly accepted INTERNAL pilot only -- synthetic
  prompts, a temporary restricted token, no worker sharing with other groups, cleanup
  immediately afterwards -- and require A before any real tenant traffic.
  **Owner decision 2026-10-16: C accepted** for the pilot-v040 internal pilot only, on
  those conditions: synthetic prompts; one temporary member token for pilot-v040 (no
  other group's workers, issued for the pilot and revoked straight after -- revocation
  still follows the double-confirmation rule); pilot-v040 shares no workers with any
  group (no `shares_workers_with` either way); cleanup = stop its jobs, remove the group
  and the key line. A (pinned per-job TLS) is required before any real tenant traffic.
- **Review of 97a2974 (2026-10-16, three residuals, all fixed):** (1) an unreadable
  database before the first snapshot read as complete and allowed the boot: every group
  whose workers exist only as Postgres rows (any group with a registration secret) now
  gets an issue during an outage -- "last known" (non-additive) when its rows are
  carried, else "unknown" (additive: unseen rows could only add, so a met ceiling stays
  refused); groups without a secret are unaffected; (2) rotation verifies every job
  qselect lists from that job's own record: a failed qstat, an unreadable reply or a
  reply without that job refuses the rotation; (3) submit and rotation are serialized by
  a lock in the account's state dir (a submit reads the secret, derives the worker key
  and qsubs under it), and a submit must carry the fingerprint of the caller's copy of
  the secret (HMAC(secret, "llmgw-secret-fingerprint"), 64 bits; reveals nothing usable):
  the forced command refuses before qsub when it is not the current secret. So after a
  rotation each gateway -- GATEWAY_HOST and the standby alike -- can submit only once it holds
  the new copy, and the gateway caches the worker key derived from exactly the copy the
  forced command accepted.

## 3d. Global registration secret rotation (plan, revised 2026-10-16; nothing applied)

**Why.** The GLOBAL registration secret (`[gateway] worker_registration_secret_file`)
has been visible in compute-node process lists: every pre-v0.4.0 worker.pbs job passes it
in curl's argv on each heartbeat, and worker_multi.pbs (course-101's launcher) still does. In
registry_mode enforce a self-registered non-identity row is authoritative, so a holder of
the secret could register a forged endpoint for an admin worker. Group (identity) secrets
are not affected: v0.4.0 jobs send them through a 0600 header file.

**Rules.** Never rotate in place: a running job re-reads its secret FILE, and an old
launcher would then expose the new value too. The old secret is NOT accepted after the
cutover, for any job: a previous-secret window, even bound to job ids, lets its holder
impersonate an allowed job and supply its own endpoint (review of 97a2974). Jobs started
before the cutover are discovered through the trusted path instead -- their registry
JSON on shared storage, written by the job as the gateway's own account and read over the admin
SSH path (the enforce hybrid already uses it for any job the database does not know).
Never restart course-101 for this.

0. **Prerequisite -- DONE in v0.4.0 (owner-approved 2026-10-16):** worker_multi.pbs
   sends the secret through a 0600 header file, exactly as worker.pbs does (same request,
   same endpoint; only curl's argv changes), and switches its `set -x` trace off around
   it -- the trace had been writing the secret into the job's PBS output file on every
   registration (<gateway-checkout>/logs/pbs of the gateway account; the home is 0700,
   so only that account and root can read them, and the gateway's log viewer serves the
   server logs, not these), so those older job logs hold the current global secret at
   rest until it is rotated (archive them with the old secret file; never delete). Takes effect at course-101's next natural job start; the running job
   is untouched. No other code change is needed.
1. **Before the cutover:** list the running gateway jobs (`qselect` + LLMGW_SUBMITTED_BY)
   and check each has its shared storage registry JSON and that the shadow compare shows no gap
   for it (the shared storage entry and the database row describe the same endpoint).
2. **Cutover (owner window):** create the new secret under a NEW versioned name (e.g.
   `worker-registration.v2.secret`, 0600, written straight from `secrets` to the file,
   never printed) on the NFS home and the standby; point
   `worker_registration_secret_file` at it (parse before writing; reload); then delete
   the source=self rows of the jobs listed in step 1 (`delete from workers where
   source = 'self' and reg_file in (...)`), so the hybrid serves them from shared storage. Their
   heartbeats now get 401 (non-fatal by design; expect log lines until they end). New
   jobs get the v2 path.
3. **Verify:** v2 accepted for a new job; the old secret refused (curl -H @file; values
   never in argv or output); every listed job still routable (from shared storage); /health
   `hybrid_fs` rises by the number of listed jobs and falls as they end.
4. **Close:** when the listed jobs have ended (course-101's on its own schedule), ARCHIVE the
   old file (archive dir, 0600; never delete) and record the dates in the vault.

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
| v0.3.56 | generation stabilization: capability metadata on /v1/models; unsupported operations (LTX-2.3 and native-video image-to-video) refused with 400 before any boot/upload/submit; LTX-2.3 fixed 8-step schedule explicit, effective parameters + notes on submit; poll media_type sniffed from bytes; /health runtime fingerprint (code at start, runtime on disk, restart_pending); ops skew script on fingerprints; bundled client on metadata | low-moderate: two requests that previously 'worked' now 400 (LTX-2.3 I2V ran the wrong model; native-video I2V dropped the image); all other paths unchanged, 19 new tests (16 fail on v0.3.55) |
| v0.3.57 | access and evidence fixes: video poll/content authenticate + resolve aliases under the token ACL + group-scoped worker (native polling was open to anonymous callers); advertised video defaults = submitted (wan 97 frames); /health fingerprint_error + checkout_sha, version-skew UNKNOWN (exit 3) on a failed measurement; client reports the saved file's media type; CI Postgres job runs lease + registration tests, no skips | low: an unauthenticated or out-of-scope native poll now gets 401/403/404 as submit does; every bundled client already sends its token; 21 new tests (14 of the 20 access/default/fingerprint tests fail on v0.3.56) |
| v0.3.58 | /health bounded: never waits on the cluster (SSH master from a 15 s background probe, duplicates from the last registry snapshot, ages under `cluster`); repr in two blank error log lines; a cancelled SSH check kills and reaps its child. Incident 2026-09-26: an unresponsive head made /health outlive the watchdog (5 restarts) and the failover probe (standby promoted 16 min) | low: /health reads cached state; same fields plus `cluster` and loop `ssh_probe`; 5 new tests (4 fail on v0.3.57, the reap test on 6021373) |
| v0.3.59 | read-only admission preflight `GET /v1/admin/capacity` (the submit path's own verdict: shape, project cap/use, node constraints, suitable nodes, sources with timestamps); every check allowed / refused / unknown -- a failed, empty, unparseable or stale read is unknown, never a refusal nor verified capacity; unknown submits in every mode and is counted separately (owner decision 2026-09-28); every capacity consumer evaluates the submit's own group (default group for none); registry failures and incomplete registry reads unknown for the models they may affect (not a stale refusal, not a 500); preflight free of refresh side effects; malformed nested PBS values unknown; an unknown replacement proceeds; a 0 start deadline reported as no backstop (external review of afce998, six findings); board shows the unknown count | low: warn mode in production, so submits are unchanged except that unknowns are now counted and an unknown no longer blocks a replacement; 49 new tests (all fail on v0.3.58; the review tests also on afce998 / 96bf68c); parser replayed against live PBS output |
| v0.3.60 | enforce readiness (review of live v0.3.59): admission evaluates the launcher's 2 x 4 split and passes the chosen shape to worker_submit.sh; queued-boot deadline as a background sweep over marked gateway jobs (LLMGW_SUBMITTED_BY), timed by PBS qtime, cancellations counted only when confirmed; registry verdict decides on every issue; per-group opt-out ([gateway] admission_opt_out_groups: never refused by enforce, never swept) | low-moderate: warn mode unchanged except that more gateway boots queued past 300 s are now cancelled (any path, incl. course-101's future boots whose request went away); launcher gains an env marker; 16 new tests (all fail on v0.3.59) incl. the real launcher in dry-run; course-101 opted out at deploy |
| v0.3.61 | preflight answers for the named group: a superadmin asking about a group that neither serves nor routes the model gets refused/not_served (that group's 404), not the superadmin's own default-group boot | low: preflight reporting only; submits unchanged; 1 new test (fails on v0.3.60) |
| v0.3.63 | replacement-loop storm fix (renumbered from 0.3.62 — the parallel release track holds that number; incident 2026-10-07; 80 duplicate cohost submits 10-03..07): the workers upsert refreshes started_at / walltime_seconds on conflict (a requeued job kept its pre-requeue start in the DB; in enforce mode the loop read an already-past expiry); the pre-walltime loop defers to find_inflight_job so a successor already queued behind a scheduler limit is never duplicated; a failed or raising in-flight query stays tolerant (proceed, never freeze replacements) | low: upsert adds two guarded CASEs; one extra PBS query per near-walltime model per tick; 5 new loop tests + a PG-gated requeue test (the loop tests fail on v0.3.61) |
| v0.4.0 | shared cluster tree + head sync, per-group SSH master, forced-command shell, key CLI, per-group registration secret; pilot `pilot-v040` as cluster-support (section 3b) | medium: touches submit and registration paths; pilot-gated |

Rollback for either: deploy the previous tag; the config switches default to today's behaviour.
