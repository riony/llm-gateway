# B3 content no-persistence configuration guard

Status: built on `feature/b3-content-guards` (from v0.6.5), review fixes applied; integrated on v0.6.8 with B4 as
`feature/b34-on-v068` (2026-10-27, review passed at `3a92bdf`); v0.7.0 release candidate
(the internal v0.7.0 release notes). Not tagged or deployed. Ships with the scheme disabled. Source: the internal user-platform plan, an internal plan
(activation step 2), reviewer requirements 2026-10-23.

## 1. What it guarantees, and what it cannot

A model that opens routes to free-scheme accounts (`[gateway] scheme_routes`, B2.2) is refused
to the scheme while its EFFECTIVE launch configuration enables an option that writes request or
response content, token ids, or KV / GPU memory to disk or off the host. It is a guard on
configuration only. Compute-node swap and crash dumps are outside it and stay disclosed in the
AUP (plan section 11a); so does engine behaviour that needs no option, such as an engine logging
its scheduler state when it crashes (to the job's log on `/home`).

## 2. Options (measured in the deployed images, 2026-10-23)

| class | SGLang 0.5.18 and qwen38 (identical ServerArgs) | vLLM 0.31 |
|---|---|---|
| request / output logging | `--log-requests`, `--log-requests-target`, `--log-level(-http) debug` | `--enable-log-requests`, `--enable-log-outputs`, `--log-level debug`, `--middleware` (any) |
| dumps | `--crash-dump-folder`, `--debug-tensor-dump-output-folder`, `--debug-tensor-dump-input-file`, `--msprobe-dump-config`, `--spec-trace-dir` | |
| persistent / remote KV | `--hicache-storage-backend(-extra-config)`, `--enable-lmcache`, `--lmcache-config-file`, `--enable-flexkv`, `--flexkv-config-file`, `--disaggregation-mode` other than `null`, `--disaggregation-transfer-backend` | `--kv-transfer-config` unless the connector keeps KV in host memory (`OffloadingConnector`, `SimpleCPUOffloadConnector`) with reviewed keys only, `--kv-offloading-backend` other than `native` |
| KV events, traces | `--kv-events-config`, `--enable-trace`, `--otlp-traces-endpoint` | `--kv-events-config`, `--otlp-traces-endpoint`, `--collect-detailed-traces`, `--enable-trace-replay` |
| options from a file | | `--config` (a YAML of further options) |

Matching follows the engines' parsers, not the spelling: `_` equals `-`, `--a=b`, vLLM's dotted
`--a.key`, and any abbreviation of a guarded flag (argparse accepts a unique prefix) is refused.
Any appearance of a guarded flag counts as on: vLLM's parser turns `--enable-log-requests false`
into true (the word goes to an unused positional). Allowed: HiCache host memory (`enable_hicache`,
ratio, write policy), the launcher's LMCache CPU pool (`enable_kv_offload`), native CPU KV
offload, `--log-level info`, profilers, metrics files. Neither launcher adds a listed option.

`sglang_env` is an allowlist for scheme-open models. worker.pbs exports each pair in the
launcher's own shell before the engine command is built, so a pair can set launcher variables
(`CUSTOM_ARGS`, `MOE_BACKEND`, `VLLM_SERVED_ALIASES`, `APPTAINERENV_*`, ...) as well as engine
environment. Only reviewed names with a value pattern pass (`READY_TIMEOUT_S`, digits); any
other name refuses the model until it is reviewed and added to `SCHEME_ENV_ALLOWED`. Names known
to log or dump (SGLang / CUDA core dumps, `VLLM_LOGGING_*`, `VLLM_DEBUG_*`, `LMCACHE_*`) are
reported with their reason.

## 3. Effective launch

For each scheme-open model, every provider group the scheme reaches (the scheme group's
consented `shares_workers_with` partners that list the model as bootable) is checked with its
launch TOML (the provider's `toml_overrides` entry, else the model TOML), read two ways:

- as `pbs/worker.pbs` reads it: its awk `toml_section_get` (reproduced in `launcher_get`; a
  value runs to the next `"` with no TOML unescaping, and a section ends only at `[<letter>`),
  `custom_args` split as bash splits the unquoted `${CUSTOM_ARGS}` (quotes are literal, words
  with pathname-expansion characters are refused), `sglang_env` split on commas as worker.pbs
  splits it. Tests run worker.pbs's own reader and parsing, extracted from the file, against
  the reproduction;
- with tomllib, merged with the provider's `model_overrides`. Those overrides are not consumed
  on the node today (`overrides.py`); they are checked so they never become a bypass when
  launch profiles make them live.

The union is judged, and a launch where the two readers disagree on `custom_args` or
`sglang_env` is refused. Without a consented provider the model TOML alone is checked. Groups
the scheme does not reach (course-101) never count. An unreadable launch TOML, or a guard failure,
refuses the model (fail closed).

## 4. Effect and timing

- Recomputed at the end of every groups load: startup, hot reload (a models change reloads
  groups too) and admin group edits, and at every reload tick whose launch-file fingerprint
  moved (a provider's `toml_overrides` file lives in a subdirectory or outside `models/`, where
  the directory fingerprints do not look). A change that makes a model reachable or unsafe is
  seen at once, in both directions.
- Never refuses a configuration and never touches legacy tenants or course-101: only free-scheme
  requests to a listed model get 503 `scheme_content_unsafe` (after the B2.2 route policy).
  The reasons go to the log and `/health` `scheme_content_guard`, not to the caller.
- Limitation: a worker keeps the options it was launched with. A model made safe by an edit
  still has its earlier workers; replace them before opening it to the scheme. Scheme traffic
  needs priority-scheduling workers (B2.2), which are launched at the pilot, after the edit.

- The guard reads the gateway's copy of each launch TOML; workers read the cluster copy under
  the head checkout. The deploy sync and the nightly drift check keep them equal; a drift
  between them is not seen here.
- Review of bcc59db (2026-10-23) found the first version judged a model of the launch rather
  than the launcher's reading of it (env pairs setting launcher variables, shlex vs bash
  splitting, reader divergence, parser abbreviations, vLLM's off values, unlisted exporters,
  toml_overrides edits missed at reload); all are covered by tests that fail on that version.

## 5. Boundaries kept

No `ulimit -c 0` in `pbs/worker.pbs` (deferred by the owner), no GPU-node swap change,
`pbs/worker_multi.pbs` (course-101) untouched.
