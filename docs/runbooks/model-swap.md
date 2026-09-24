# Model swap runbook — retarget an alias or change a model without dropping sessions

Applies to: moving a tier alias (`default-group-large`, `lab-b-medium`, …) to a new served
name, replacing a model's launch TOML, or any config change touching more than one
file. Written 2026-09-08 for the case where **the operator's own session runs on the
alias being swapped** (e.g. an agent on `default-group-large`). Mechanisms: v0.3.15
`routed_models`, v0.3.17 route-only gauges, v0.3.18 hold marker + `/health.aliases`
+ `POST /v1/workers/boot` + `scripts/ops/llmgw-apply-groups`.

## The checklist (final, 2026-09-08 — after two duplicate boots and one half-applied swap)

```
0. LOOK      /health → aliases view + route_only.gaps + config_hold on GATEWAY_HOST (the alias
             view is the `aliases` field INSIDE /health; a literal /health.aliases URL 404s).
             Nothing null on aliases you rely on.
1. WARM      POST /v1/workers/boot {"model": NEW, "group": "gateway-admin"}  → wait for a ready jobid.
             (NEW must be in gateway-admin's `models`; add to `perpetual` if it should stay up.)
2. CANARY    gateway-admin.toml: "gateway-admin-<tier>-next" = NEW  → run YOUR session on it for a few turns.
3. FLIP      (v0.3.20 tiers) ONE file: in gateway-admin.toml change the tier line under [serving.tiers],
             e.g.  large = "glm-5.4"   — every consumer with routed_tiers (default-group, lab-b, lab-a)
             and gateway-admin's own tier:* aliases follow in the same reload. Keep OLD in gateway-admin
             `models`/`perpetual` for now. Stage under staging/<date>/ (never groups/):
             scripts/ops/llmgw-apply-groups GATEWAY_HOST /home/CLUSTER_USER/llm-gateway staging/<date>/gateway-admin.toml
             (Groups with hand-written aliases naming the model still need their own file in the batch.)
             → one reload line listing the alias changes; /health.aliases shows NEW + jobid; gaps empty.
             Standby follows by itself (one-minute mirror). Do NOT touch the standby's groups/.
4. RETIRE    gateway-admin.toml: move OLD from `models`+`perpetual` → `routed_models`. (Nothing can boot it
             now: not users, not the replacement loop, not the boot endpoint.) Wait ≥1 h clean.
5. DRAIN     let OLD idle out, or DELETE /v1/workers/<jobid>. Only after that remove OLD from
             routed_models / delete its TOML (under .hold if other files move with it).
ROLLBACK     any time before 5: re-apply the previous files (groups/_bak/*.bak-<ts>) with the same script.
```

Why each line exists: 1 prevents the post-flip cold boot (59010/59510 class); 3 prevents the
half-applied config (lab-a 2026-09-08, 4 h of 503s) and the alias-dropped-by-loader 404;
4 prevents the replacement loop or a raw-name request re-spawning the retired model; the
canary catches request-shape 400s while users are still on OLD. The boot endpoint and the
cold path both respect routed_models, and the submit guard corroborates every boot against
PBS, so two operators or a stale registry view cannot produce a duplicate during the swap.

### Tiers (v0.3.20) — how the one-line swap works
Provider (`gateway-admin.toml`):
```toml
[serving.tiers]
large  = "glm-5.3"                       # a list = ordered candidates: alias -> first, all routable
medium = "deepseek-v4-flash-vision-exp"
small  = "qwen3.8-27b-fp8"
[serving.aliases]
"default-group-large" = "tier:large"              # provider's own names reference the tier
```
Consumers: `routed_tiers = ["large", "medium", "small"]` (aliases `<group>-<tier>`) or
`routed_tiers = { medium = "default-group-medium" }` for custom names; `routed_models` and the
aliases are DERIVED at load through the consented sharing link (`tier_provider` only if a
group has several providers with tiers). Explicit concrete aliases always win over derived
ones — which is also how a group opts out of a tier swap. Loader-validated, hot-reload,
and the reload log names every alias that moved.

## Why sessions survive (and when they don't)

A session is a series of requests carrying an **alias**. Aliases resolve per request;
in-flight streams keep the forward they captured while the old worker drains. So a
swap is invisible to a session **iff** three invariants hold:

1. **The new target has a ready worker before any alias points at it** — otherwise the
   first request after the flip is a 4-min cold boot on someone's project.
2. **Every file of the swap lands in one reload** — the reload loop applies whatever
   changed in a 5-s tick; two files straddling a tick = a half-applied config. The
   fatal variant: removing the old model from `models` before the alias moves makes
   the loader drop the alias ("resolves nowhere") → the session gets 404s.
3. **Nothing can boot the old model after the flip** — the replacement loop re-spawns a
   `perpetual` model near walltime; a raw-name request from a launch-if-none group
   cold-boots it. Both must be switched off *before* the old worker is retired.

The invariants are enforced by: the boot endpoint (1), `.hold` + validating apply (2),
`routed_models` as the retire switch (3).

## Protocol

### 0. Look before touching
```bash
G=https://127.0.0.1:8443
ssh GATEWAY_HOST "curl -sk $G/health" | python3 -c 'import sys,json;d=json.load(sys.stdin);print(json.dumps({"aliases":d["aliases"],"gaps":d["route_only"]["gaps"],"hold":d["config_hold"]},indent=1))'
```
Every alias shows `served`, the `jobid` it resolves to now, the `owner` group, and
`boot` policy. `jobid: null` on an alias you are about to rely on = stop.

### 1. Warm the new target (as the owner group, superadmin token)
```bash
curl -sk -X POST $G/v1/workers/boot -H "Authorization: Bearer $ADMIN" \
     -H 'Content-Type: application/json' -d '{"model":"<new-served>","group":"gateway-admin"}'
# 200 {"status":"ready",...} or 202 {"status":"booting"}; poll /health.aliases (or GET /v1/workers)
```
The endpoint refuses a model that is route-only for the boot group (so a retire
switch cannot be undone by accident) and is superadmin-only. The new model must be
listed under the owner group's `models` (and `perpetual` if it should stay up).

### 2. Canary on a private alias (the step that protects the operator session)
Add `"gateway-admin-large-next" = "<new-served>"` to `gateway-admin.toml` (single file,
plain hot-reload is fine). Point *your own* session at it for a few turns. This
catches the real session-killer — request fields the new backend rejects (reasoning
params, `chat_template_kwargs`, tool schemas) — while every user is still on the old
model. If it 400s, fix the per-model request normaliser first; do not flip.

### 3. Flip — all files, one reload
Stage the files (provider alias + every consumer alias; **keep the old served name
in `models`/`perpetual` at this step**):
```bash
mkdir -p staging/swap-<date>; scp 'GATEWAY_HOST:<gateway-checkout>/groups/{gateway-admin,default-group,lab-b}.toml' staging/swap-<date>/
# edit the aliases in the staged copies, nothing else. NEVER stage under groups/ on the
# workstation: llm-gateway-sync.timer mirrors GATEWAY_HOST's groups/ here every minute with
# rsync --delete (found 2026-09-08 — it silently removed groups/_staged/).
scripts/ops/llmgw-apply-groups GATEWAY_HOST /home/CLUSTER_USER/llm-gateway staging/swap-<date>/*.toml
```
The script loads the *whole* resulting config with the real loader (abort on any
warning for a touched group or an alias that resolves nowhere), then on the host:
`.hold` → backups → atomic `mv` of every file → hold released → **one** reload line
that names the alias changes, e.g.
`aliases: ["default-group:default-group-large 'glm-5.3' -> 'glm-5.4', ...]`. The standby needs
nothing: `llm-gateway-sync.timer` on the workstation mirrors GATEWAY_HOST's `groups/` (and
`tokens.json`) every minute with `rsync --delete --backup`, `.hold` included, so the
standby follows within ~60 s and reloads once. (If that timer is ever disabled, apply
the same files there with the same script and `localhost`.)

Verify: `/health.aliases` shows the new `served` + a `jobid`; usage rows for the alias
carry the new jobid; the operator session's next turn simply lands on the new model.

### 4. Retire the old model — in this order
1. Owner group: move `<old-served>` from `models`/`perpetual` to `routed_models`
   (single-file edit, hot-reload). Existing traffic still routes to the running
   worker; **no group can cold-boot it and the replacement loop will not re-spawn it.**
   `POST /v1/workers/boot` now refuses it too.
2. Wait out the rollback window (recommend ≥ 1 h of clean usage on the new alias).
3. Let the old worker idle out, or `DELETE /v1/workers/<jobid>` / `qdel`.
4. Only then remove `<old-served>` from `routed_models` and, if the model is gone for
   good, its TOML (`models/` change reloads groups too — do it under `.hold` if
   other files move with it).

### Rollback (any time before step 4.3)
Flip the aliases back with `llmgw-apply-groups` (the old worker is still up, so it is
instant) or `mv` the `_bak/*.bak-<ts>` copies back under `.hold`. Nothing else to undo.

## Gotchas
- `.hold` left behind = reloads silently paused. `/health.config_hold` shows it; the
  log says `reload HELD` once and `reload hold released` when cleared. The script
  removes it on every exit path; if a host reboots mid-apply, `rm groups/.hold`.
- Alias names are per group (`lab-b-large` ≠ `default-group-large`); `default-group.toml` reserves
  `default-group-small = ""`. Change every consumer's alias, not just the provider's.
- The standby's `groups/` is a one-minute mirror of GATEWAY_HOST's (`llm-gateway-sync.timer`,
  rsync `--delete`): edit only on GATEWAY_HOST; anything you park under the workstation's
  `groups/` disappears on the next tick. Stage under `staging/` (gitignored).
- Consumers are route-only for tier models (since 2026-09-07): they never boot, so a
  gap between "old worker gone" and "new worker ready" is a 503 for them, visible on
  `/health.route_only.gaps`. Step 1 before step 3 avoids the gap entirely.
- The client harness must send the alias, not a resolved served name, and cache no
  routing. an internal agent/Claude Code do; check anything custom.

---
