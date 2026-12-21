# Operations

Day-to-day commands for running, deploying, monitoring, and troubleshooting
the gateway.

## Production hosts

| Role | Host | Reachable at | Service |
|---|---|---|---|
| Primary (active) | GATEWAY_HOST | `https://<gateway-host>:8443` (Tailscale) and `https://<gateway-host>:8443` (campus) | `systemctl --user llm-gateway` |
| Secondary (passive) | STANDBY_HOST (workstation) | `http://127.0.0.1:8080` (loopback only) | `systemctl --user llm-gateway` |
| Cluster head | HEAD_NODE (HEAD_NODE_IP) | SSH via `CLUSTER_USER@HEAD_NODE_IP` | sshd + pbs server |

The primary owns worker submission. The secondary refuses to submit (`passive=true`)
but can route to workers the primary spawned, by reading the same shared storage registry.

## Service lifecycle

### Start / stop / restart — blue-green instances (v0.3.22)

The gateway runs as one of two systemd instances, `llm-gateway@a` or
`llm-gateway@b`, that share the listening port through `SO_REUSEPORT`. A code
deploy, a config edit that needs a process restart, or a TLS cert rotation is a
**hand-over**, not a restart: the idle instance starts beside the live one, binds
the port only once its own startup (schema, Postgres writer, SSH master) has
succeeded, is probed, and only then does the old instance stop accepting and
drain what it already holds (up to `graceful_shutdown_seconds`, default 300 s).
Clients never see a refused connection; a stream that is running on the old
instance finishes there. Model workers are separate PBS jobs and are never
touched by any of this. Both instances reuse the same SSH ControlMaster (the
unit uses `KillMode=process` precisely so the old instance's exit does not kill
it).

```bash
CTL=<gateway-checkout>/scripts/ops/llm-gateway-ctl
$CTL status      # which instance is active/enabled, listeners on the port, who answers /health
$CTL handover    # zero-downtime restart onto the idle instance (what the deploy cron runs)
$CTL recover     # what the watchdog runs when /health is dead: restart the active instance
$CTL active      # a | b | legacy | none

# Primary: same commands over ssh
ssh CLUSTER_USER@GATEWAY_IP '<gateway-checkout>/scripts/ops/llm-gateway-ctl handover'
```

Wherever an older section below says `systemctl --user restart llm-gateway`,
read `llm-gateway-ctl handover`. A plain `systemctl --user restart llm-gateway@a`
still works and is what `recover` does — it is a real restart with a gap.
`/health.process` shows `instance`, `pid` and `draining`; during a hand-over
two pids answer for up to five minutes. Config keys: `[gateway] reuse_port`
(default true) and `graceful_shutdown_seconds` (default 300; the unit's
`TimeoutStopSec=330` must stay above it). Unit file:
`gateway/systemd/llm-gateway@.service` (install into `~/.config/systemd/user/`).

### Live log tailing

```bash
ssh CLUSTER_USER@GATEWAY_IP 'journalctl --user-unit llm-gateway -f --no-pager'
```

If journalctl complains about permissions, the user isn't in the
`systemd-journal` group — fall back to reading from the systemd unit's
stdout target directly (or add yourself to the group).

### Health check (from any client)

```bash
curl --cacert ~/.config/llm-gateway/tls.crt https://<gateway-host>:8443/health
# {"status":"ok","ssh_master":true,"version":"0.2.0"}
```

`ssh_master:false` → the gateway can't reach the cluster. Investigate the
SSH master from the gateway host (see "Debugging" below).

## Code deploy

**Source of truth (2026-09-06):** the bare origin
`ssh://CLUSTER_USER@HEAD_NODE_IP/SHARED_STORAGE/git/llm-gateway.git`
on the the GPU cluster head, mirrored to the private GitHub `<your-org>/llm-gateway`. Push to both
(`git push origin && git push github`). The workstation checkout is a clone like any
other — it is no longer what GATEWAY_HOST pulls from.

**Shared ownership (2026-09-06).** The bare origin is group-owned by
`PBS_PROJECT_GROUP` (setgid dirs, `core.sharedRepository=group`), so both
`CLUSTER_USER` and the `cluster-support` service account can push, tag and deploy.
Any additional account must run
`git config --global --add safe.directory /SHARED_STORAGE/git/llm-gateway.git`
once, or git refuses the repo as "dubious ownership". Intended split: `cluster-support`
runs *services* (gateway, worker submission, Postgres — once IT provisions it on
GATEWAY_HOST); people do *admin* actions (token issue/revoke) under their own accounts so
the `.audit` trail stays attributable. State snapshots and DB backups are never
group-readable — they contain tokens and the TLS key.

**Postgres mirror (Phase 1, v0.3.6).** The gateway dual-writes usage rows, token
records + the append-only audit trail, and the worker registry to Postgres when
`[postgres].dsn` is set in `config.toml`. Files/SQLite remain authoritative; the
mirror is a durable copy behind a non-blocking queue (status on `/health.postgres`
and `llm_gateway_postgres_*` on `/metrics`). Schema (`gateway/llm_gateway/db/schema.sql`)
is applied idempotently at startup. Rules: the app role must NOT hold `TRUNCATE`
on `token_audit` (row triggers block UPDATE/DELETE, not TRUNCATE); backups and the
replica are separate things (a replica replicates deletes); on GATEWAY_HOST Postgres runs as a
rootless podman container, which needs a subuid/subgid range for the service user —
a one-time root action:
```bash
sudo usermod --add-subuids 100000-165535 --add-subgids 100000-165535 CLUSTER_USER   # and cluster-support
sudo -u CLUSTER_USER podman system migrate
```
**Update 2026-09-06 — no root needed after all.** Postgres runs on GATEWAY_HOST under
**unprivileged Apptainer** (`~/apptainer`, `containers/postgres.def` →
`postgres-16.sif`, entrypoint bypassed) as user unit `llmgw-postgres.service`;
data `~/pgdata` (700), socket `~/pgrun`, listening on 127.0.0.1 + Tailscale.
Roles: `postgres` (SU), `llmgw` (app), `replicator`; passwords in
`~/.config/llm-gateway/pg-*.pw` (600). `pg_hba` is least-privilege with a final
reject. Replica: STANDBY_HOST docker `llmgw-pg-replica` (read-only, async, slot
`standby_slot`); the standby gateway mirrors to the PRIMARY over Tailscale.
Backups: `scripts/ops/llmgw-pg-backup` nightly 03:30 → head
`/SHARED_STORAGE/…/backups/pg/` (owner-only, keep 14). Drill:
`scripts/chaos/drill_pg_primary_loss.sh` (run against the standby; production
only in a change window). **Production mirror ON since v0.3.7 (2026-09-07).** `/health.postgres` on GATEWAY_HOST
must read `enabled: true, connected: true`. Tools (run on GATEWAY_HOST, in the venv):
`gateway-admin pg-backfill` and `gateway-admin
pg-parity` (exit 1 on mismatch). Nightly: backup 03:30, parity 03:35 — check
`~/.local/log/llmgw-pg-parity.log` for `PARITY OK`. **`pg-backfill` is idempotent but
not harmless:** it copies every local row Postgres lacks into the ledger, including rows
that never were requests (2026-11-03: a test run wrote 28 synthetic rows into the
standby's live usage.db). Review the rows first and get the owner's approval
(`PRIORITY_HISTORY_READINESS.md`, repair steps); `pg-mirror-gaps` lists only the 6 h
scoring window, the backfill takes all of them. **usage.db** keeps its WAL while a
gateway runs (v0.8.0, one long-lived writer): copy it only with
`sqlite3 usage.db ".backup COPY"`, never with `cp`, and never move or replace it under a
running gateway. **Token mirror repair (token-sync, 2026-11).** `tokens.json` and its
`.audit` stay authoritative. `gateway-admin` token changes made directly on a host do not
reach Postgres, and the live queue can drop writes; the gateway's token reconciler
(`[postgres] token_reconcile`, configured primary only, every 60 s) converges Postgres to the
file. In `observe` (the default) it only reports on `/health.postgres.token_reconcile`. In `on`
(needs `token_audit_since`, a whole second in the past; otherwise it runs as `observe` with
`ConfigError`) it upserts token rows (a revocation in Postgres is never cleared,
a prefix's hash is never replaced), delivers audit lines dated from the cutoff, and re-applies a
Postgres revocation to a restored `tokens.json` (logged as `revoke_reapplied`). Audit lines
before the cutoff are delivered only by `gateway-admin pg-audit-reconcile`: dry run first
(lists the missing lines and the file's sha256), then
`--apply --expect N --file-sha256 HEX --reason TEXT`, which appends one `audit_reconcile`
provenance line and inserts all lines in one transaction. Rows in `token_audit` without a
`src_hash` suspend all audit delivery until resolved. `purge-revoked` now keeps any revocation
Postgres does not hold yet (same prefix and hash) and refuses when Postgres is unreachable.
Token mutations and `pg-backfill`/`pg-audit-reconcile` are refused on a configured standby
(a promoted standby may change tokens, with a warning: Postgres never sees them).
`pg-backfill` no longer imports audit lines. `pg-parity` compares tokens and audit lines by
identity and names each difference (prefixes, field names, line numbers; never hashes).
In `on`, a direct CLI change reaches Postgres within about 90 s plus the pass time (30 s audit
grace, 60 s poll). **Which config `gateway-admin` reads (after v0.8.10):** one file, `--config`, else
`$LLM_GATEWAY_CONFIG`, else `~/.config/llm-gateway/config.toml`; never `./config.toml`
implicitly (a stale dev copy in `gateway/` on both hosts was read first up to v0.8.10 and
defeated the standby guard from that directory: on v0.8.10 always pass `--config`). A missing
or invalid explicit config, or an unparseable canonical one, is refused (exit 2). **Parity under
load:** counts, maximum ids and checksums are separate queries, so a line can differ for a
moment while requests are in flight; run it again (read-only) before diagnosing. A difference
that persists needs row-level review, never an automatic backfill.
**Never run the DB test
suite against the primary** — it truncates; use the loopback throwaway
(`docker llmgw-pg-test`, :5433). **On a host with a live `~/.config/llm-gateway`** (the
standby, any gateway host) run tests only through the launcher: from `gateway/`,
`../scripts/dev/pytest-isolated -q tests`: it masks the config directory and `~/.ssh` with bubblewrap (v0.8.1). Secrets go to psql via `\set` on stdin or
`PGPASSWORD`, never in `-c` strings (they echo on error).

**The pull script lives in the repo** at `scripts/ops/llm-gateway-pull` (installed copy:
GATEWAY_HOST `~/.local/bin/llm-gateway-pull`, cron `*/5`). It is host-local at runtime, so a
rebuilt host must reinstall it from the repo — it carries the deploy-on-tag logic,
the path-scoped checkout, the `requirements.lock` → `pip install` step (new
dependencies are installed BEFORE the restart; without it a new import fails the
health check and rolls back), and the restart trigger (`gateway/llm_gateway/` +
`pyproject.toml` only). Keep the two copies identical; `diff` them after any edit.

**Submit leases (Phase 2, v0.3.9) — shadow mode.** Cold-boot dedup is moving from
the shared storage `<served>.submitting` marker to a Postgres CAS lease. `[postgres].submit_lease_mode`
(default `shadow` when a DSN is set): markers stay authoritative; leases are taken
alongside and any disagreement is counted on `/health.submit_leases` and logged.
A `submit lease DENIED … in shadow mode` ERROR line means the marker path was about
to allow a duplicate boot — that is the evidence for flipping to `enforce`. Do not
flip until disagreements are zero over a window AND `scripts/chaos/` split-brain
drill passes. In enforce, a DB outage falls back to markers (counted as `fallbacks`).

**Duplicate-boot guards (v0.3.13).** A cold boot for group G only submits when no
ready worker exists for the served name in G *or its consented sharing providers*, and
no live forward to such a worker exists whose PBS job is still alive. A forward whose
owner group is missing from the loaded config counts as shareable (refuse to double
up on unknown ownership). The file scrape reports per-file read failures as
`/health.registry.read_errors` and a `registry: could not read <file>` WARNING; the
last-known entry is carried forward for that cycle. A rising `read_errors` with no
duplicates is the guard working; a `submitting new worker` line for a served name
that already has a live worker is a bug — capture the log and the registry stats.
`bad_chunks` counts scrape chunks discarded as malformed or jobid-less (v0.3.14) —
the same rule: nothing that drops registry evidence is silent.

**Standby config mirror.** The workstation's `groups/` and `tokens.json` are a one-minute
`rsync --delete --backup` mirror of GATEWAY_HOST's (`llm-gateway-sync.timer`). Edit on GATEWAY_HOST only;
stage files under `staging/` (gitignored), never under `groups/` on the workstation.

**Tier aliases (v0.3.20).** `gateway-admin.toml [serving.tiers]` is the single place a tier's
model is named; consumer groups say `routed_tiers = [...]` and get their `<group>-<tier>`
aliases and route-only targets derived. Swapping a tier = one line there, applied with
`llmgw-apply-groups`. Details and the swap procedure: `docs/runbooks/model-swap.md`.

**Model swap / multi-file config change (v0.3.18).** Follow `docs/runbooks/model-swap.md`:
warm (`POST /v1/workers/boot`, superadmin) → canary on a private alias → flip all files as
ONE reload with `scripts/ops/llmgw-apply-groups` (validates the whole config, uses
`groups/.hold` to pause the reload loop) → retire the old model via `routed_models`
before its worker goes away. `/health.aliases` shows what every alias resolves to right
now; `/health.config_hold` shows a paused reload; the reload log line lists alias changes.

**Offboarding a group (v0.3.13 guard side effect).** A live forward whose owner group
is no longer in `groups/` counts as *shareable* for the duplicate-boot guard, and the
retry lookup routes to it. So deleting a group file while its workers still run means
other groups keep being routed to those workers, and cannot boot their own for that
served name, until the workers exit. Order of operations: `qdel` the group's workers
(let idle/exit traps clean the registry), *then* remove or rename the group file.

**Worker self-registration (Phase 2, v0.3.10) — shadow mode.** Every `write_registry`
in `pbs/worker.pbs` now also POSTs the same JSON to `[gateway].registration_url`
(`/v1/workers/register`) with the bearer read from `[gateway].worker_registration_secret_file`.
The secret is a 0600 file that must exist at the SAME path on GATEWAY_HOST (local home, read by
the gateway) and in the cluster NFS home (read by the job) — it is passed to the job
as a PATH, never a value (`qstat -f` shows the PBS environment to other users). The
worker's curl MUST use `--no-alpn` (GOTCHAS #36). Rows land in Postgres `workers`
with `source='self'`; the gateway's refresh() compares them against the file scrape
(`/health.registry`: agree/disagree/last_diff; `fs_only` = workers on shared storage that have
not self-registered — legacy boots — and must be 0 before enforce). `registry_mode = enforce` makes the
DB the registry and takes the read off the SSH ControlMaster (R1) — flip only after a
shadow window with zero disagreements. Registration failures never affect the worker.
Worker-launch files (`pbs/worker.pbs`, `scripts/worker_submit.sh`) reach the head via
`scripts/deploy.sh`, not the tag.

**GATEWAY_HOST deploys on TAG, not on commit.** `~/.local/bin/llm-gateway-pull` (5-min cron)
fetches tags from origin and deploys the newest `v*` tag (version sort). Untagged
commits never reach production. The path-scoped checkout, `groups/`/`tokens.json`
exclusion, restart-only-on-`gateway/`+`models/`, and 60 s health-check rollback are
unchanged from the 2026-08-19 design — only "what is AFTER" changed.

```bash
# ship: CI green on the mirror → tag → push the tag (GATEWAY_HOST picks it up within 5 min)
git tag -a v0.3.2 -m "what changed" && git push origin v0.3.2 && git push github v0.3.2
# roll back: tag the previous good commit with a HIGHER version, or delete the bad
# tag on origin (git push origin :refs/tags/vX.Y.Z) — the script re-resolves next tick
# force now instead of waiting:  ssh GATEWAY_HOST 'bash ~/.local/bin/llm-gateway-pull'
```

**Editing `groups/*.toml` or `models/*.toml` by hand: parse before you write.** A file
that fails to parse is now kept at its last valid version (v0.3.12) with an ERROR in the
log — but for 11 minutes on 2026-09-07 an unparsed edit unloaded the `gateway-admin` group.
Prefer the admin API (`update_group_serving`, which validates); otherwise
`python3 -c 'import tomllib,sys; tomllib.loads(open(sys.argv[1]).read())' FILE` before `mv`.

**Model / group config changes need NO gateway restart (v0.3.3).** The gateway
polls `models/*.toml` and `groups/*.toml` every 5 s (`[gateway].config_reload_seconds`)
and reloads in place; the log line is `config reloaded without restart: {...}`.
A model TOML still reaches GATEWAY_HOST only via a **tag** (it is git-owned), but landing it
no longer bounces the process — the pull script restarts on `gateway/` changes only.
Group TOMLs are edited directly on GATEWAY_HOST and take effect within ~5 s. A reload that
would produce zero entries from a non-empty dir keeps the previous table and logs
an ERROR — one bad edit cannot wipe the fleet.

`scripts/deploy.sh` still rsyncs worker-launch files to the the GPU cluster head (its copy is
NOT a git checkout). GATEWAY_HOST is a git pull target, NOT an rsync target.

> **Two propagation paths — a model TOML change can silently land halfway.**
> The head node (`HEAD_NODE_IP`) is rsync-only, NOT a git checkout; GATEWAY_HOST pulls via
> the 5-min `llm-gateway-pull` (fetch + reset). Field families propagate
> differently:
> - **Gateway-side fields** (`[model].*`, `benchmark_gen_kwargs`,
>   `reasoning_effort_default`) are read by the gateway on GATEWAY_HOST → a commit +
>   GATEWAY_HOST pull updates them.
> - **Worker-launch fields** (`[backend].*`, `[backend_args].*` —
>   container/container_home, tensor_parallel_size, max_model_len,
>   kv_cache_dtype, gpu_memory_utilization — and `[pbs].*` — queue, walltime,
>   nodes, gpus_per_node, ncpus, project) are read by `worker_submit.sh` on the
>   HEAD, and update ONLY by `bash scripts/deploy.sh` (manual rsync).
>
> A commit + GATEWAY_HOST pull touching only worker-launch fields looks complete but
> isn't: the head keeps the old TOML until `deploy.sh` runs (its copy was 11
> days stale as of 2026-08-27). Run `deploy.sh` for any worker-launch change.

```bash
# 1. Code + gateway-side fields -> GATEWAY_HOST (commit first; then wait for the 5-min
#    pull, or force it — the pull restarts the gateway)
ssh CLUSTER_USER@GATEWAY_IP 'bash ~/.local/bin/llm-gateway-pull'

# 2. Worker-launch files -> head (worker_submit.sh + the model TOMLs it reads)
bash <gateway-checkout>/scripts/deploy.sh --check   # read-only diff
bash <gateway-checkout>/scripts/deploy.sh           # live (head only)

# GATEWAY_HOST is NEVER rsync'd; deploy.sh is scoped to models/ scripts/ pbs/ containers/
# (no --delete) and refuses on gitignored-but-present state.
```

If `pyproject.toml` changed (new dep), also:

```bash
ssh CLUSTER_USER@GATEWAY_IP 'cd <gateway-checkout>/gateway && ~/.local/bin/uv pip install -e .'
cd <gateway-checkout>/gateway && ~/.local/bin/uv pip install -e .
# then restart both as above
```

## File hygiene / asset locations

Logs and temporary assets have a canonical home — nothing should accumulate at
`~/` (home root) or the `llm-gateway/` project root.

| asset type | location |
|---|---|
| worker logs (`worker_*.vllm.log`, `sglang_*.log`, `vllm_*.log`, `.rank*`, `.pbsdsh`) | `logs/workers/` |
| PBS job output (`*.o*`, `*.e*`, `*.OU`, `*.ou`, `*.out`, `*.rank*`) | `logs/pbs/` |
| model TOMLs | `models/` |
| PBS submit scripts | `pbs/` |
| shell scripts | `scripts/` |
| gateway/backend code | `gateway/llm_gateway/` |
| container defs | `containers/` |
| test media / throwaway assets | `archive/assets/` |

Worker-launch scripts (`worker_submit.sh`, `worker.pbs`, `_backends/*.sh`) route
all logs to `logs/pbs/` + `logs/workers/` using `$LLM_GATEWAY_HOME` (not the
cwd-dependent `$PBS_O_WORKDIR`), so new jobs keep the roots clean on their own.

Deploy only via the two official paths (commit + pull for code; `deploy.sh` for
head worker files) — never hand-copy files flat to the head, which recreates the
legacy-flat mess. Leftovers go to the project root's `archive/`
(`archive/flat/`, `archive/assets/`, `archive/misc/`), never the tree root.

Retention is undecided: logs and `archive/` contents are **kept for now** (they
may still be useful) — do not delete until a prune policy is chosen.

## Onboarding a new user

```bash
# 1. Issue a token (workstation, primary token store)
gateway-admin issue --user alice --label alice-laptop
# → prints the plaintext token ONCE — save it now

# 2. Push the updated tokens.json to the secondary (one-time, until shared-state lands)
scp ~/.config/llm-gateway/tokens.json \
    CLUSTER_USER@GATEWAY_IP:~/.config/llm-gateway/tokens.json
ssh CLUSTER_USER@GATEWAY_IP 'systemctl --user restart llm-gateway'
# (gateway hot-reloads tokens.json on mtime/inode/size change; restart is belt-and-braces)

# 3. Send the user three things, securely:
#    - the bearer token (Signal / scp / encrypted email)
#    - ~/.config/llm-gateway/tls.crt (cert is public, but verify integrity)
#    - admin/USER_ONBOARDING.md (the doc tells them what to do)
```

## Revoke

```bash
gateway-admin revoke --user alice                 # revoke ALL of alice's tokens
gateway-admin revoke --prefix lgw_abcdef          # revoke one specific token by prefix
gateway-admin list --all -v                       # see active + revoked tokens

# Sync to secondary
scp ~/.config/llm-gateway/tokens.json \
    CLUSTER_USER@GATEWAY_IP:~/.config/llm-gateway/tokens.json
ssh CLUSTER_USER@GATEWAY_IP 'systemctl --user restart llm-gateway'
```

Revocation takes effect within one request on the primary (mtime+inode+size
fingerprint reload). The secondary needs the file pushed + a restart to see
the new state.

## Failover

When the primary is unreachable:

```bash
# 1. Confirm secondary is up
curl http://127.0.0.1:8080/health      # if you're on STANDBY_HOST
# or just rely on systemctl status

# 2. Flip secondary out of passive mode
sed -i 's/^passive   = true/passive   = false/' ~/.config/llm-gateway/config.toml
systemctl --user restart llm-gateway

# 3. Point clients at the secondary (which is loopback by default — you may
#    want to also flip its bind to a remotely-reachable address). If you want
#    the secondary to take campus/Tailscale traffic too, also:
sed -i 's|^bind_host = .*|bind_host = "0.0.0.0"|' ~/.config/llm-gateway/config.toml
sed -i 's|^bind_port = .*|bind_port = 8443|' ~/.config/llm-gateway/config.toml
# Add the TLS + security blocks identical to the primary's; restart.
```

Failback: reverse the above on the secondary once the primary is healthy.

## Worker lifecycle ops

```bash
# What workers does the gateway see right now?
TOK=…
curl --cacert ~/.config/llm-gateway/tls.crt -H "Authorization: Bearer $TOK" \
     https://<gateway-host>:8443/v1/workers | python3 -m json.tool

# PBS view (from the the GPU cluster head)
ssh CLUSTER_USER@HEAD_NODE_IP 'source /etc/profile; module load pbs; qstat -u CLUSTER_USER'

# Manually stop a worker
ssh CLUSTER_USER@HEAD_NODE_IP 'bash <gateway-checkout>/scripts/worker_stop.sh <jobid>'

# Stop ALL workers I own
ssh CLUSTER_USER@HEAD_NODE_IP 'bash <gateway-checkout>/scripts/worker_stop.sh --all'

# Manually submit a worker (gateway will discover it via registry refresh)
ssh CLUSTER_USER@HEAD_NODE_IP \
  'bash <gateway-checkout>/scripts/worker_submit.sh \
     <gateway-checkout>/models/glm-5.2.toml --idle-minutes 30'
```

## Benchmark

```bash
export LLM_GATEWAY_TOKEN=lgw_…
python3 <gateway-checkout>/scripts/bench_backend.py \
  --base-url https://<gateway-host>:8443 \
  --model glm-5.2 \
  --concurrent-k 4 \
  --out /tmp/bench-sglang.json
```

Compare against vLLM with `--model glm-5.2-vllm`. The bench disables
thinking (`chat_template_kwargs.enable_thinking=False`) so decode rate
isn't inflated by reasoning padding. Sets `stream_options.include_usage=true`
because SGLang otherwise omits the usage block in streams (see GOTCHAS #24).

## Debugging

### Gateway is up but `/health` reports `ssh_master: false`

The ControlMaster died. The gateway's `ensure_alive()` self-heal should fix
this on the next request, but you can force it:

```bash
ssh CLUSTER_USER@GATEWAY_IP 'systemctl --user restart llm-gateway'
```

If the master *still* fails, check stale sockets and inbound SSH:

```bash
ssh CLUSTER_USER@GATEWAY_IP 'ls -la /tmp/llm-gateway-master.sock; \
                              ssh -o BatchMode=yes CLUSTER_USER@HEAD_NODE_IP hostname'
```

A "WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!" means the the GPU cluster head's
host key rotated — refresh the known_hosts:

```bash
ssh CLUSTER_USER@GATEWAY_IP \
  'ssh-keygen -R HEAD_NODE_IP && ssh-keyscan -H HEAD_NODE_IP >> ~/.ssh/known_hosts'
```

### A request hangs

Check whether the gateway is in cold-start (a worker is booting) vs stuck:

```bash
curl --cacert ~/.config/llm-gateway/tls.crt \
     -H "Authorization: Bearer $TOK" \
     https://<gateway-host>:8443/v1/workers | python3 -m json.tool
```

- `state=pending` → cold start in progress; SGLang on warm caches is ~3 min,
  cold (first ever boot) ~10 min. Wait or kill via `worker_stop.sh`.
- `state=ready` but request still hangs → either the SSH forward is broken
  (look for "forward open" / "forward cancel" in gateway logs) or the upstream
  vLLM/SGLang itself is wedged (check the worker's vllm.log on the cluster):

```bash
ssh CLUSTER_USER@HEAD_NODE_IP 'tail -100 ~/worker_<jobid>.vllm.log'
```

### A worker died early ("state=failed")

```bash
ssh CLUSTER_USER@HEAD_NODE_IP \
  'tail -200 ~/worker_<jobid>.vllm.log | grep -E "ERROR|Traceback|RuntimeError" | head -40'
```

Common patterns to look for:
- `Worker_TP<N> ERROR: torch._inductor.graph._compile_to_module` — the
  glm_moe_dsa torch.compile deadlock on vLLM. Make sure `enforce_eager=true`
  in the model TOML (or env `ENFORCE_EAGER=1` if you're qsubbing manually).
  See [GOTCHAS.md](GOTCHAS.md) #16.
- `RuntimeError: vLLM CUTLASS FP8 MoE backend is disabled` — leave
  `--moe-backend` unset, don't force `cutlass`. See GOTCHAS #16.
- `Failed to infer device type` — you ran the apptainer probe on a CPU node;
  use a GPU node or skip the probe.

### Allowlist blocking a legitimate client

```bash
ssh CLUSTER_USER@GATEWAY_IP \
  'journalctl --user-unit llm-gateway -n 100 --no-pager | grep "denied"'
```

The denied line will show the offending IP. Either:
- add the user's subnet to `[security].allowlist_cidrs` in
  `~/.config/llm-gateway/config.toml` and restart, OR
- ask the user to connect via Tailscale instead.

### Token reload not taking effect

If `gateway-admin revoke` reports success but the gateway still accepts the
old token: the TokenStore reload uses `(mtime_ns, inode, size)` fingerprint.
The atomic `tmp + replace()` rename should always change the inode, so
this is unlikely. Confirm by hand:

```bash
gateway-admin list --all -v | head -20
# does the token in question show "REVOKED <ts>"?
# Yes → the file is correct; restart the gateway to force a reload:
systemctl --user restart llm-gateway
```

## Certificate management

```bash
# View current cert
ssh CLUSTER_USER@GATEWAY_IP \
  'openssl x509 -in ~/.config/llm-gateway/tls.crt -noout -dates -ext subjectAltName'

# Generate a new cert (e.g. adding a new IP/hostname to the SAN list)
ssh CLUSTER_USER@GATEWAY_IP \
  'cd ~/.config/llm-gateway && \
   openssl req -x509 -newkey rsa:4096 -nodes -days 3650 -sha256 \
     -keyout tls.key.new -out tls.crt.new \
     -subj "/CN=llm-gateway" \
     -addext "subjectAltName=IP:GATEWAY_IP,IP:GATEWAY_IP,IP:NEW_IP,IP:127.0.0.1,DNS:GATEWAY_HOST,DNS:localhost"
   mv tls.crt.new tls.crt
   mv tls.key.new tls.key
   chmod 0600 tls.key; chmod 0644 tls.crt'

ssh CLUSTER_USER@GATEWAY_IP 'systemctl --user restart llm-gateway'

# Pull the new cert to the workstation so clients here can validate
scp CLUSTER_USER@GATEWAY_IP:~/.config/llm-gateway/tls.crt \
    ~/.config/llm-gateway/tls.crt

# Distribute to each user (see USER_ONBOARDING.md)
```

**Use RSA-4096 + SHA-256, not ED25519** — Bun's TLS stack (OpenCode) rejects
ED25519 self-signed certs. See [GOTCHAS.md](GOTCHAS.md) #28.

## Cluster-side housekeeping

```bash
# Stale workers (job exited but registry file lingered — should be rare)
ssh CLUSTER_USER@HEAD_NODE_IP 'ls <gateway-checkout>/state/workers/'

# Manually remove a stale registry file
ssh CLUSTER_USER@HEAD_NODE_IP 'rm <gateway-checkout>/state/workers/<jobid>.json'

# Rebuild a container (e.g. new SGLang release)
ssh CLUSTER_USER@HEAD_NODE_IP \
  'SGLANG_VERSION=vX.Y.Z-cuNNN bash <gateway-checkout>/containers/build_sglang_sif.sh home'
# Then bump min_version in the model TOML and restart workers
```

## Perpetual providers: crash-reboot and replica routing (v0.3.26–27)

`[serving] crash_reboot = true` in a group TOML (requires that group's
`perpetual` list) makes the replacement loop re-boot any perpetual served name
that has no live worker the group may use — after `crash_reboot_grace_seconds`
(120) and at most `crash_reboot_max_per_hour` (2) times per model, after which
it logs an ERROR and leaves it down for a human. Enabled on `gateway-admin` for the
three tier workers. `/health.crash_reboot` shows `groups`, `missing` (seconds),
`booting`, `reboots`, `suppressed`, `failed`. Off by default: course-101 and every
group that does not opt in behave exactly as before.

When several ready workers exist for one served name (a deliberate second
replica, or an accidental duplicate), requests go to the one with the fewest
in-flight requests, ties to the newest; a worker inside the replacement lead
of its walltime is skipped while another exists. Extra workers get their own
tunnels (`/v1/workers.replica_forwards`); `/health.routing` shows `inflight`
per job and the pick counters. With one worker per model nothing changes.

## Catalogue and worker scripts: git is the source of truth (v0.3.30)

Three copies of `pbs/`, `models/` and `scripts/` exist: this repo, GATEWAY_HOST's
checkout (deployed by tag), and the head's working copy at
`/home/CLUSTER_USER/llm-gateway`, which is what PBS jobs actually run and
read. Since v0.3.30 the deploy script also copies every **tracked** file under
those three paths to the head and propagates git deletions there
(`scripts/ops/llm-gateway-head-sync.sh`). Untracked files on the head (owner
scratch jobs under `pbs/`, experiments under `models/`) are never touched.
`scripts/ops/llmgw-drift` runs nightly at 03:40 on GATEWAY_HOST (log
`~/.local/log/llmgw-drift.log`) and fails on any tracked file that is missing
or different on the head; extra top-level `models/*.toml` on the head are
listed but do not fail — the gateway never loads them.

Rules that follow from this:

- **A model file change is: apply tool, then commit, then tag.**
  `llmgw-apply-groups` validates and hot-reloads; the commit is what makes the
  change survive the next deploy (on 2026-09-11 a tag silently restored a
  hand-deleted `kimi-k3.toml` on GATEWAY_HOST). Retire a model by moving its file to
  `models/_retired/` (kept, never loaded) in the same commit.
- **Worker script changes ship as a tag.** They are live on the head only
  after the deploy copies them; a hand-edit there is drift and will be
  overwritten by the next tag.
- **Swap or retire workers through the gateway**, not `qsub`/`qdel` by hand:
  `POST /v1/workers/boot`, `DELETE /v1/workers/{jobid}` and, to reboot a live
  worker without a gap, `POST /v1/admin/workers/{jobid}/replace` (v0.3.43,
  make-before-break; see SUPERADMIN_GUIDE "Worker lifecycle" and
  `docs/runbooks/model-swap.md`). They hold the submit marker and lease and
  leave an audit line; a hand boot only works because self-registration and
  least-request routing happen to cover it.
- **Never commit on GATEWAY_HOST.** It is a deploy target: the pull script checks out
  owned paths and moves HEAD with `reset --soft`, and a `pre-commit` hook there
  refuses every commit with a pointer to this rule. Commit on the workstation
  checkout, push to origin and GitHub, tag to deploy. `git status` on GATEWAY_HOST may
  still list a few index ghosts under `models/` (experiment files once staged
  there); they are harmless and never deployed.
- **A failed deploy holds itself.** The rollback writes
  `~/.config/llm-gateway/deploy-hold`; ticks skip until origin's newest tag
  resolves to a different commit. Fix or retag on origin to release.

## Configuration changes

Both gateway hosts read `~/.config/llm-gateway/config.toml`. Edit, restart:

```bash
# Primary
ssh CLUSTER_USER@GATEWAY_IP \
  'vim ~/.config/llm-gateway/config.toml && systemctl --user restart llm-gateway'

# Secondary
vim ~/.config/llm-gateway/config.toml && systemctl --user restart llm-gateway
```

Full config reference: [CONFIGURATION.md](CONFIGURATION.md).

## Monitoring

There's no Prometheus / Grafana wired up — logs only, per the original
project charter. Useful spot checks:

```bash
# How many requests have hit the primary today?
ssh CLUSTER_USER@GATEWAY_IP \
  'journalctl --user-unit llm-gateway --since today | grep "proxy POST" | wc -l'

# Active forwards
TOK=…
curl --cacert ~/.config/llm-gateway/tls.crt -H "Authorization: Bearer $TOK" \
     https://<gateway-host>:8443/v1/workers | jq .forwards
```

vLLM/SGLang expose Prometheus metrics on their port (`/metrics`). The
gateway forwards `/v1/...` only; for raw metrics you'd SSH-cat the worker
through the gateway's ssh master:

```bash
ssh CLUSTER_USER@HEAD_NODE_IP \
  'curl -s http://<worker_host>:<worker_port>/metrics' | grep '^vllm:' | head -20
```
