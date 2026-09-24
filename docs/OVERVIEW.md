# llm-gateway — overview

Last updated: 2026-07-07

## What it is

The llm-gateway turns an idle-capable HPC GPU cluster (25 nodes × 8
NVIDIA H200) into a multi-tenant, OpenAI-compatible inference service. Models
are not served 24/7: a lightweight always-on gateway submits a PBS batch job
the moment a request arrives for a cold model, streams keep-alive comments
while the worker boots (~2–10 min depending on model size), proxies traffic
while the model is warm, and lets the job exit after a configurable idle
window so the GPUs return to the batch pool. Consumers are ordinary
OpenAI/Anthropic clients — Claude Code, OpenCode, Open WebUI, curl, any SDK —
pointed at the gateway URL with a bearer token.

The flagship deployment serves GLM-5.2 (753B, FP8, 8×H200, 512K context via
FP8 KV cache) alongside smaller models (gemma-4-31b, qwen3.5-9b/27b) that can
**co-host on a single H200**, two model servers sharing one GPU's HBM.

## Architecture

```
 clients (Claude Code / OpenCode / Open WebUI / curl)
    │  HTTPS + bearer token
    ▼
 gateway (FastAPI, active/passive HA pair)          ── /admin console
    │  one multiplexed SSH ControlMaster connection
    ▼
 cluster head node ── qsub / qstat / qdel
    │                        │
    │              PBS job: worker.pbs (one model)
    │              or worker_multi.pbs (N models, one GPU)
    │                        │ SGLang / vLLM in Apptainer containers
    ▼                        ▼
 shared registry (shared storage)  ◄── worker writes {host, port, state, group,
 *.json per served model      idle, walltime}; gateway ssh-cats it and
                              opens dynamic -L port forwards
```

Everything between gateway and cluster rides a single multiplexed SSH
connection — job control, registry reads, and all inference traffic (dynamic
local forwards) — so no new ports are opened anywhere. Two gateways (an
active primary and a passive secondary) read the same shared registry;
cross-gateway *submit markers* on the shared filesystem prevent duplicate
boots, and either gateway can route to any live worker.

Workers are self-sufficient: each job writes its own registry entry, stamps
`last_activity` from its serving metrics (running/queued requests + generated
tokens, so long streams are never mistaken for idle), and exits on its own
when idle exceeds the timeout — a dead gateway can never strand GPUs. A
reaper on the gateway cleans registry entries orphaned by force-deleted jobs.

## Features

**Multi-tenancy & auth.** Per-user hashed bearer tokens carry a group and a
role (owner/member). Groups are TOML-defined tenants with their own PBS
project code (billing), queue, SSH keypair, model list, and monthly token
budget. Owners administer only their own group; owners of the admin group see
everything.

**Serving policy — admin adjustable.** Each group's owner sets, from the
browser: idle timeout (0 = never), per-job walltime (validated against queue
ceilings), placement (`cohost` = one PBS job hosts all the group's models on
a shared GPU; `separate` = one job per model), and per-model **perpetual**
mode — the job never idles out and the gateway boots a successor ~15 minutes
before every walltime cliff, keeping the model up indefinitely across job
boundaries. Settings persist to the group TOML and apply on the next boot.

**Usage tracking.** Every proxied request is metered (prompt / completion /
cached tokens, latency, status) into SQLite, attributed to user × group ×
model, regardless of wire format (OpenAI JSON, OpenAI SSE, Anthropic
streaming). Month-to-date totals roll up against group budgets.

**Admin console.** The gateway serves a self-contained single-page console at
`/admin`: group budgets, usage rollups (by user/model/day), token
issue/revoke (plaintext shown exactly once), serving-policy editor, and live
workers with one-click early stop. The same operations exist as a CLI
(`gateway-admin`) and REST endpoints.

**Resilience.** Pre-walltime replacement with connection draining; automatic
2×4-GPU split submission when no full 8-GPU node is free; self-healing SSH
master; TLS with a self-signed multi-SAN cert plus IP allowlisting for campus
exposure; idle backstops on both sides.

**Crash / restart recovery.** All worker state lives in the shared shared storage
registry, so a restarted gateway re-discovers every running PBS job on its
first request — no in-memory state to lose. Port forwards are rebuilt on
demand; in-flight submit markers TTL-expire; both gateway units run with
`Restart=always` and systemd linger, so they come back on host reboot without
a login.

**HA auto-failover.** Active primary on GATEWAY_HOST
(`https://<gateway-host>:8443`), warm standby on STANDBY_HOST
(`https://<standby-host>:8443`, campus `STANDBY_IP`). The standby polls the
primary's `/health`; if the primary is down ≥90 s it self-promotes (starts
accepting cold boots), and auto-demotes ~120 s after the primary returns.
Cross-gateway submit markers make the brief dual-active overlap safe. A
one-minute sync timer pulls `tokens.json` + `groups/` from the primary
(paused while promoted), so the same bearer tokens and serving policies work
on both. Clients trust both gateways with one file:
`~/.config/llm-gateway/gateway-certs.pem` (both certs concatenated).

**Frontends.** Open WebUI provides the end-user chat experience with a model
picker (switching models mid-conversation transparently boots or reuses
workers). Claude Code and OpenCode integrate via environment configuration;
the gateway also exposes Anthropic's `/v1/messages` surface natively.

## Layout

| Piece | Path |
|---|---|
| Gateway (FastAPI package) | `gateway/llm_gateway/` |
| Model definitions | `models/*.toml` (weights on `/MODEL_STORE/llm-models/`) |
| Group/tenant definitions | `groups/*.toml` |
| PBS job scripts + backend launchers | `pbs/`, `pbs/_backends/{sglang,vllm}.sh` |
| Submit / deploy / staging scripts | `scripts/` |
| Extension plan (phases D–F) | `docs/EXTENSION_PLAN.md` |
