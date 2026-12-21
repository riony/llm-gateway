# llm-gateway

**On-demand vLLM and SGLang inference for PBS-scheduled GPU clusters.**

llm-gateway turns a batch-scheduled GPU cluster into a self-service,
OpenAI-compatible inference service. It runs in production on a
university HPC centre's 200-GPU NVIDIA H200 cluster, serving research
groups, teaching and the operations team's own tooling.

## The problem

HPC clusters are built around batch jobs, not always-on services.
Researchers want to reach large open-weight models through a standard
API; the scheduler wants every GPU accounted for as a job; and a small
operations team cannot hand out admin access or run inference servers
by hand.

## What it does

- **OpenAI- and Anthropic-compatible API.** Chat, completions,
  responses, embeddings and `/v1/messages`, plus image generation,
  video generation and audio transcription routes for media models.
  Existing clients work unchanged.
- **On-demand workers.** A request for a model that is not running
  submits a PBS job that starts an SGLang, vLLM, vLLM-Omni, ComfyUI or
  ASR worker inside an Apptainer container. Idle workers are reaped so
  their GPUs return to the pool. The repository ships 41 model
  definitions.
- **Admission control.** A boot is refused up front when no node can
  take the job, and a boot that stays queued past its deadline is
  cancelled with `qdel` instead of being left in the scheduler.
- **Delegated access control.** Per-user bearer tokens are stored
  hashed. Group owners issue tokens for their own members, each group
  has its own model policy and optional monthly token budget, and
  operators see across all groups.
- **Verified worker replacement.** A replacement worker boots beside
  the old one, passes bounded synthetic checks in quarantine, and only
  takes traffic after an operator accepts it.
- **Accounting and visibility.** A per-gateway SQLite usage ledger with
  an optional Postgres mirror, per-user usage views and CSV export, a
  read-only member portal, an admin console and Prometheus metrics.
- **Optional features, off by default:** a passive standby gateway that
  promotes itself when the active one stops answering, per-job worker
  keys, per-user request priority by decaying usage, and a
  self-registration scheme with per-account concurrency slots and a
  guard against models that write request content to disk.

## Stack

Python and FastAPI; SGLang, vLLM and ComfyUI workers in Apptainer;
PBS Pro scheduling; SQLite with an optional Postgres mirror; NVIDIA H200
8-GPU nodes over InfiniBand. Developed for a university HPC cluster;
all site-specific values are placeholders (see `.env.example`).

## Architecture

```
clients --HTTPS--> gateway (FastAPI: TLS, tokens, routing, usage ledger)
                      |  one persistent SSH ControlMaster to the head node
                      v
                 scheduler head --qsub--> worker job (Apptainer: SGLang, vLLM, vLLM-Omni, ComfyUI, ASR)
                      ^                          | registers host:port in the shared registry
                      +-------- forwards <-------+
```

- **Gateway** (`gateway/llm_gateway/`): request authentication and roles,
  model catalogue and group policy, worker lifecycle (boot, ready, idle
  reap, verified replace), proxying and streaming, usage accounting
  (SQLite with an optional Postgres mirror), admin API and console,
  member portal, Prometheus metrics.
- **Workers** (`pbs/`, `containers/`): one generic PBS job script that
  reads a model TOML and launches the backend inside an Apptainer image;
  backend shims live under `pbs/_backends/`.
- **Models** (`models/*.toml`): one file per served model with its
  backend, resources, engine flags and idle timeout.
- **Operations** (`scripts/`, `docs/`): weight staging, deployment,
  health checks, TLS renewal, evaluation harnesses and runbooks.

Full description: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md),
[docs/OVERVIEW.md](docs/OVERVIEW.md), and the design history in
[docs/PHASE_HISTORY.md](docs/PHASE_HISTORY.md).

## Repository layout

```
llm-gateway/
├── gateway/            FastAPI gateway package, tests, systemd units, config.example.toml
├── models/             served-model definitions (TOML)
├── pbs/                worker job script, backend shims, container build jobs
├── containers/         Apptainer definitions and build scripts
├── scripts/            staging, deploy, doctor, ops tools, probes, evaluation harnesses
├── admin/              gateway-admin CLI reference, end-user onboarding
├── docs/               architecture, configuration, operations, guides, gotchas, plans
├── .env.example        every environment-specific value, with dummy defaults
└── LICENSE             Apache-2.0
```

Placeholders such as `HEAD_NODE`, `CLUSTER_USER`, `PBS_PROJECT`,
`SCHEDULER_QUEUE`, `SHARED_STORAGE`, `MODEL_STORE`, `CHECKOUT_ROOT` and
`<gateway-host>` appear throughout; `.env.example` lists them all.
Replace them for your cluster.

## Installation

Prerequisites: a PBS Pro cluster with GPU nodes and Apptainer, an SSH
login to its head node, a shared filesystem visible from the head and
the compute nodes, and a host (VM or workstation) that can reach the
head over SSH and that clients can reach over HTTPS.

```bash
# 1. Gateway host: install the package
git clone https://github.com/<your-org>/llm-gateway.git && cd llm-gateway/gateway
python3 -m venv .venv && .venv/bin/pip install -r requirements.lock && .venv/bin/pip install -e .

# 2. Configure
cp config.example.toml ~/.config/llm-gateway/config.toml    # then edit: head node, user, paths, TLS
cp ../.env.example ../.env                                    # values used by scripts/

# 3. Cluster head: build a backend container and stage weights (PBS jobs)
ssh CLUSTER_USER@HEAD_NODE 'bash llm-gateway/containers/build_sglang_sif.sh home'
ssh CLUSTER_USER@HEAD_NODE 'bash llm-gateway/scripts/stage_model.sh llm-gateway/models/glm-5.2.toml'

# 4. Issue a token and start the gateway
gateway-admin issue --user you --label admin --role owner
systemctl --user enable --now llm-gateway        # unit in gateway/systemd/
```

Configuration reference: [docs/CONFIGURATION.md](docs/CONFIGURATION.md).
Operations: [docs/OPERATIONS.md](docs/OPERATIONS.md). Before debugging
anything, run `scripts/doctor.sh`.

## Usage

```bash
curl --cacert ~/.config/llm-gateway/tls.crt -H "Authorization: Bearer $LLMGW_TOKEN" \
     https://<gateway-host>:8443/v1/models

curl --cacert ~/.config/llm-gateway/tls.crt -H "Authorization: Bearer $LLMGW_TOKEN" \
     -H "Content-Type: application/json" -X POST https://<gateway-host>:8443/v1/chat/completions \
     -d '{"model": "glm-5.2", "messages": [{"role": "user", "content": "Hello"}]}'
```

The first request for an idle model boots a worker, which takes a few
minutes; later requests go to the running worker. Any OpenAI-compatible
client works: see [docs/STUDENT_GUIDE.md](docs/STUDENT_GUIDE.md) for end
users, [docs/INSTRUCTOR_GUIDE.md](docs/INSTRUCTOR_GUIDE.md) for group
admins, [docs/SUPERADMIN_GUIDE.md](docs/SUPERADMIN_GUIDE.md) for
operators and [docs/CLIENT_APPS.md](docs/CLIENT_APPS.md) for client
setup.

## Documentation index

| Question | See |
|---|---|
| How is the system put together? | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) |
| Every config setting | [docs/CONFIGURATION.md](docs/CONFIGURATION.md) |
| Day-to-day operations (restart, debug, failover) | [docs/OPERATIONS.md](docs/OPERATIONS.md) |
| Footguns we hit, and the fixes | [docs/GOTCHAS.md](docs/GOTCHAS.md) |
| Why decisions were made | [docs/PHASE_HISTORY.md](docs/PHASE_HISTORY.md) |
| Backend choice (SGLang or vLLM) | [docs/BACKEND_COMPARISON.md](docs/BACKEND_COMPARISON.md) |
| Replacing a worker safely | [docs/REPLACEMENT_VERIFICATION.md](docs/REPLACEMENT_VERIFICATION.md) |
| Request priority | [docs/REQUEST_PRIORITY.md](docs/REQUEST_PRIORITY.md) |
| What was deferred | [docs/FUTURE_WORK.md](docs/FUTURE_WORK.md) |
| `gateway-admin` CLI | [admin/README.md](admin/README.md) |
| Onboarding an end user | [admin/USER_ONBOARDING.md](admin/USER_ONBOARDING.md) |

## License

Apache-2.0; see [LICENSE](LICENSE).
