"""Config loading for the LLM gateway.

Reads a single TOML file (path passed via env LLM_GATEWAY_CONFIG or via the
--config CLI flag, falling back to ./config.toml then ~/.config/llm-gateway/
config.toml). Also scans the model TOML directory and builds a name → spec
map keyed by both [model].name and [gateway].served_model_name.
"""
from __future__ import annotations

import json
import logging
import os
import re
import socket
import tomllib
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from .priority import PrioritySettings, parse_settings
from .scheme import SchemeSettings, parse_settings as parse_scheme_settings
from .slots import SlotSettings, parse_settings as parse_slot_settings
from .workerauth import WorkerAuthSettings, parse_settings as parse_worker_auth
from .verification import Settings as VerificationSettings, parse_settings as parse_verification
from .verification import APPROVAL_RANGE as _APPROVAL_RANGE, TIMEOUT_RANGE as _TIMEOUT_RANGE

log = logging.getLogger("llm_gateway.config")


@dataclass(frozen=True)
class ModelSpec:
    """Subset of a model TOML the gateway actually consults."""
    name: str                # [model].name
    served_name: str         # [gateway].served_model_name
    toml_path: Path          # absolute path; passed to worker_submit.sh
    idle_minutes: int = 20
    # [pbs].walltime converted to seconds. Used by the pre-walltime
    # replacement loop to spawn a successor worker before the cliff.
    walltime_seconds: int = 0
    # Model type: "text" (default), "image_gen", "video_gen",
    # "image_gen_native", "video_gen_native"
    # "image_gen"/"video_gen" → ComfyUI translation bridge
    # "image_gen_native"/"video_gen_native" → native OpenAI-compatible
    #   backend (vLLM-Omni, SGLang Diffusion) proxied directly
    model_type: str = "text"
    # Backend name from [backend].name in TOML (vllm, sglang, comfyui, hunyuanimage)
    backend_name: str = ""
    # Server-side default reasoning_effort for /v1/chat/completions, injected
    # into requests that don't set it themselves. Read from [model].reasoning_effort_default
    # (or [backend_args].reasoning_effort_default). Empty = no injection (pass-through).
    #   GLM-5.2: "max" (template-baked); DSV4-Flash: "max" (card uses max effort);
    #   Kimi: uses low/high/max;  Qwen3.8: xhigh/medium/low.
    # A fixed default makes client behavior reproducible regardless of what each
    # caller sends. It is NOT a benchmark-score lever by itself — the 2026-08-27
    # gsm8k gap was an until=[] stop-collision, not effort (verified by probe).
    reasoning_effort_default: str = ""
    # Server-side default for chat_template_kwargs.thinking on /v1/chat/completions,
    # injected when the client sends NO thinking kwarg. DeepSeek-V4 / GLM reasoning
    # parsers key off `thinking` (NOT enable_thinking, which is a silent no-op):
    # without it raw API callers get CoT inlined into content with reasoning_tokens=0.
    # Explicit client kwargs (thinking OR enable_thinking) are never clobbered.
    thinking_default: bool = False
    # v0.5.14 per-model replacement timing, from the model TOML's [gateway] section; None =
    # the gateway-wide value. A model that boots for hours (the medium tier, READY_TIMEOUT_S
    # 10800) needs a longer readiness deadline and renewal lead than the rest of its group,
    # without changing anyone else's. Never applied to course-101 (WorkerRegistry._timing_spec).
    cold_start_max_seconds: int | None = None
    replacement_lead_seconds: int | None = None
    verification_timeout_seconds: int | None = None
    verification_approval_seconds: int | None = None
    # B2.2 (docs/B2_PRIORITY.md section 1): the generation routes open to free-scheme accounts
    # on this model, from the model TOML's [gateway] scheme_routes; empty = closed to the
    # scheme. A property of the model's engine image (docs/B2_ENGINE_CONTRACT.md 3.1/3.2).
    scheme_routes: tuple = ()
    # v0.9.2: may a 1 x 8-GPU launch of this model fall back to the launcher's 2 x 4 split when no
    # whole node is free? [gateway] split_launch = false keeps it single-node: the submit is then
    # refused (enforce) or queued rather than launched in a shape never validated for the model
    # (glm-5.3 has only ever run on one node; Package A, 2026-12-14).
    split_launch: bool = True


@dataclass(frozen=True)
class GroupSpec:
    """A project group: WHO submits (cluster account/key), WHAT it bills
    (pbs_project), WHERE it runs (queue), and WHICH models it serves.

    Centre-managed fields ([group], [cluster]) come from groups/*.toml on
    the gateway host; owners edit [serving] via the admin API (phase D).
    """
    name: str
    pbs_project: str
    queue: str
    ssh_user: str
    ssh_key: str                       # "" = gateway's default identity
    models: tuple[str, ...] = ()       # served names this group offers
    perpetual: tuple[str, ...] = ()    # subset of models kept warm 24/7
    # Phase 3a (v0.3.26): when true, the replacement loop re-boots any of this
    # group's `perpetual` models that has NO live worker (crash, exit 137,
    # qdel, lost successor) as this group, after crash_reboot_grace_seconds,
    # capped at crash_reboot_max_per_hour per served name. Default false =
    # today's behaviour (a crashed perpetual stays down until a request or an
    # admin boot) — groups that opt nothing in are untouched.
    crash_reboot: bool = False
    # v0.3.40: hard ceiling on LIVE workers (own + consented groups) per served name.
    # 1 = the owner's "one live worker per model" rule; set 2 for a canary window.
    max_workers_per_model: int = 1
    idle_timeout_minutes: int = 60     # 0 = never idle out (perpetual jobs)
    walltime: str = ""                 # per-job walltime override (HH:MM:SS);
                                       # "" = each model TOML's [pbs] value
    placement: str = "separate"        # "cohost"  = one PBS job hosts ALL the
                                       #             group's models on shared GPUs
                                       # "separate" = one job per model
    max_monthly_tokens: int = 0        # 0 = unlimited
    # [group] serving_locked = true: the centre manages this group's [serving] section,
    # model overrides and HF token; its own owners and admins get 403 on those writes
    # (superadmin still may). For consumer groups that only route to another group's
    # workers and must not be able to add bootable models.
    serving_locked: bool = False
    toml_path: Path | None = None
    # v3: per-model backend argument overrides (group TOML [serving.model_overrides.<model>])
    # Keys are served_model_name; values are dicts of backend_arg → value.
    # At submit time these are merged over the model TOML's [backend_args].
    # Special key "custom_args" is a free-text string appended verbatim to
    # the backend launcher command.
    model_overrides: dict[str, dict] = field(default_factory=dict)
    # v6: per-model launcher TOML override (group TOML [serving.toml_overrides]).
    # Keys are served_model_name; value is a RELATIVE path (under the repo root)
    # to the TOML worker_submit.sh should launch from. Needed for cohost groups
    # where the launch config differs from the dedicated config: worker_multi.pbs
    # reads gpu_memory_utilization / kv_cache_dtype straight from the launch TOML
    # (it does NOT consume the gateway's args-JSON), so a cohost group must point
    # at cohost-pinned TOMLs (e.g. models/course-101/*.toml), not the base models/*.toml
    # with dedicated fractions. Without this, the replacement loop re-submits at
    # walltime expiry with the base TOMLs and OOMs the shared GPU (course-101 outage
    # 2026-09-03 → 2026-09-06: base 0.85+0.70+0.50 on one H200).
    toml_overrides: dict[str, str] = field(default_factory=dict)
    # Optional path to a per-group HuggingFace token file on the cluster.
    # When set, worker.pbs exports HF_TOKEN from this file before launching
    # the backend container, enabling download of gated models.
    # Empty string = use the gateway-wide default token (if any).
    hf_token_file: str = ""
    # v4: floating tier aliases (alias -> target served name). Group-scoped:
    # the same alias may resolve to different models in different groups.
    # Empty target "" = reserved (declared, intentionally unmapped).
    aliases: dict[str, str] = field(default_factory=dict)
    # v4: cross-group worker sharing (R5). Directional consent:
    #   shared_with          = groups THIS group lets use its workers (provider)
    #   shares_workers_with  = groups whose workers THIS group may use (consumer)
    # A link is live only when both sides declare it (directional, non-transitive,
    # one hop). Consent-only since v0.3.15: the provider pbs_project-match guard
    # was dropped. Billing already follows the worker's OWNER (a consumer riding
    # shared workers never bills its own project), so consent is the only
    # invariant. The old match forced a self-hosting consumer group to duplicate
    # the provider's billing project — two groups + two tokens per member.
    shared_with: tuple[str, ...] = ()
    shares_workers_with: tuple[str, ...] = ()
    # v7 (v0.3.15): route-only shared models. Models listed here may be
    # RESOLVED by this group's aliases and routed to a consented provider's
    # live workers, but this group may NEVER boot them (no cold start billed
    # to this group's pbs_project — the provider's replacement gap is the
    # consumer's 503, not the consumer's GPU hours). Distinct from `models`
    # (bootable, self-hosted) — routed_models entries MUST NOT also appear
    # in `models`, `perpetual`, `queue_overrides`, `walltime_overrides`, or
    # `toml_overrides` (those key off bootable membership).
    routed_models: tuple[str, ...] = ()
    # v8 (v0.3.20) PROVIDER-OWNED TIERS. A provider declares the tier targets ONCE:
    #   [serving.tiers]  large = "glm-5.3"   medium = ["dsv4-flash-vision", "dsv4-flash"]
    # (a list = ordered candidates; aliases resolve to the FIRST, every entry becomes
    # routable). Consumers opt in instead of naming models:
    #   routed_tiers = ["large", "medium"]            -> aliases <group>-<tier>
    #   routed_tiers = { medium = "default-group-medium" }     -> custom alias names
    #   tier_provider = "gateway-admin"                  (optional; default = the one
    #                                                  consented provider with tiers)
    # Any group's explicit alias may also say  "default-group-large" = "tier:large".
    # Resolution happens AFTER all files are parsed (load_groups -> _resolve_tiers),
    # so a swap is ONE line in the provider file; consumers' aliases + routed_models
    # follow through the consent link. Explicit aliases always win over derived ones.
    tiers: dict[str, tuple[str, ...]] = field(default_factory=dict)
    routed_tiers: dict[str, str] = field(default_factory=dict)      # tier -> alias name
    tier_provider: str = ""
    tier_refs: dict[str, str] = field(default_factory=dict)         # alias -> tier (unresolved "tier:x")
    # v5: per-model queue override (served name -> queue). A model listed here is
    # submitted to `queue` instead of `group.queue`. Only meaningful for
    # placement="separate" — a cohost job is ONE PBS job / ONE queue, so an
    # override there is structurally impossible and is rejected at parse. Values
    # must be in allowed_queues; keys must be served names in `models`.
    queue_overrides: dict[str, str] = field(default_factory=dict)
    # v5.1: per-model walltime override (served name -> walltime). Same shape
    # and restrictions as queue_overrides (separate placement only, key ∈
    # models). Each value is clamped against the EFFECTIVE queue's ceiling
    # (allowed_queues[effective_queue(mname)].max_walltime), so a model moved
    # to SCHEDULER_QUEUE_DEDICATED can be granted a 60d walltime without bumping the shared model
    # TOML (which consumer groups on SCHEDULER_QUEUE would then over-request and get
    # rejected by PBS with no gateway guard).
    walltime_overrides: dict[str, str] = field(default_factory=dict)
    # v0.4.0 per-group submit identity. "admin" (default) = today's behaviour: jobs are
    # submitted as the gateway's own cluster account. "identity" = this group's jobs are
    # submitted and cancelled as `ssh_user` with `ssh_key`, a key the cluster pins to ONE
    # forced command (scripts/cluster/llmgw-submit-shell) bound to this group, account,
    # project and model list. Validated at parse (see _validate_identity_group).
    submit_mode: str = "admin"
    # Gateway-side copy of this group's worker registration secret (0600). A worker
    # registering with it is bound to THIS group; "" = <ssh_key>.regsecret.
    registration_secret_file: str = ""

    @property
    def uses_identity(self) -> bool:
        return self.submit_mode == "identity"

    def effective_queue(self, served_name: str) -> str:
        """The queue a model actually submits to: its per-model override if set,
        else the group default. Single authority for queue resolution."""
        return self.queue_overrides.get(served_name, self.queue)


@dataclass
class GatewayConfig:
    # -- bind ---------------------------------------------------------------
    bind_host: str = "127.0.0.1"
    bind_port: int = 8080
    # v0.3.22 blue-green restarts: the gateway opens its own listening socket
    # with SO_REUSEPORT so a successor instance (llm-gateway@b) can bind beside
    # the running one (llm-gateway@a); the old instance then stops accepting and
    # drains in-flight requests for up to graceful_shutdown_seconds before it
    # exits. Set reuse_port=false only for a single-instance dev box.
    reuse_port: bool = True
    graceful_shutdown_seconds: int = 300
    # Handover readiness (docs/HANDOVER_READINESS.md): a successor listens only after its
    # startup, and while another instance serves the port it also waits for its priority
    # history: auto = when readiness is in force (enforce with models, or the scheme), always,
    # never. llm-gateway-ctl bounds the wait and reads <instance_status_dir>/<instance>.json.
    handover_wait: str = "auto"
    instance_status_dir: str = "~/.config/llm-gateway/instances"

    # -- cluster (SSH ControlMaster target) --------------------------------
    cluster_user: str = "svc-llmgw"
    cluster_host: str = "HEAD_NODE_IP"   # HEAD_NODE (head moved off .4 2026-08-20)
    cluster_ssh_port: int = 22
    cluster_llm_gateway_home: str = "/home/CLUSTER_USER/llm-gateway"
    cluster_registry_dir: str = "/home/CLUSTER_USER/llm-gateway/state/workers"

    # ssh ControlMaster paths/options
    ssh_master_path: str = "/tmp/llm-gateway-master.sock"
    # 'yes' = master never expires on its own (gateway owns the lifecycle and
    # ssh.ensure_alive() self-heals if the connection drops). Avoids needing
    # a keepalive cron when traffic gaps exceed the previous 30m window.
    ssh_persist: str = "yes"
    # v0.3.65 ([cluster] ssh_config_file): when set, every ssh the gateway runs gets
    # `-F <file>`, so ssh reads ONLY that file, not /etc/ssh/ssh_config and its
    # Includes. Needed where the gateway's sandbox (a user unit with ProtectSystem=
    # strict runs in a user namespace mapping only the user's uid) makes root-owned
    # system files look owned by nobody: OpenSSH 10.2 then refuses
    # /etc/ssh/ssh_config.d/*.conf and exits 255 before connecting (STANDBY_HOST standby
    # after the 2026-10-02 Ubuntu 26.04.1 upgrade). Empty = ssh's normal config.
    ssh_config_file: str = ""

    # -- model discovery ---------------------------------------------------
    models_dir: Path = Path(__file__).resolve().parent.parent.parent / "models"
    models: dict[str, ModelSpec] = field(default_factory=dict)

    # -- group discovery (multi-tenancy, v2) --------------------------------
    groups_dir: Path = Path(__file__).resolve().parent.parent.parent / "groups"
    groups: dict[str, GroupSpec] = field(default_factory=dict)
    default_group: str = "gateway-admin"    # v1 tokens / unscoped requests
    # Queues a group TOML may name, with per-queue walltime ceilings the
    # perpetual/replacement logic consults. SCHEDULER_QUEUE_DEDICATED is pre-declared so the
    # centre can flip groups onto it with a TOML edit when it lands.
    allowed_queues: dict[str, dict] = field(default_factory=lambda: {
        "SCHEDULER_QUEUE":  {"max_walltime": "336:00:00"},
        "SCHEDULER_QUEUE_DEDICATED": {"max_walltime": "1440:00:00"},
    })

    # -- auth --------------------------------------------------------------
    bearer_tokens: list[str] = field(default_factory=list)   # dev plaintext list
    # v0.3.45: anonymous access only when explicitly allowed AND no credentials of
    # any kind are configured. Default false: no store and no dev tokens -> 401.
    allow_anonymous: bool = False
    tokens_file: Path | None = None                          # hashed JSON store
    token_store: "TokenStore | None" = None                  # lazy-loaded

    # -- timeouts ----------------------------------------------------------
    cold_start_max_seconds: int = 1500       # how long we wait for a worker to become ready
    # Largest multipart upload the audio route accepts (POST /v1/audio/transcriptions);
    # held in memory per request, so size it against gateway-a's RAM. The MERaLiON sidecar's
    # own cap is 512 MB. Over the limit -> 413. [gateway] audio_max_upload_mb.
    audio_max_upload_mb: int = 200
    # v0.3.40 admission control: before a cold-boot submit, check the project's GPU cap,
    # free GPUs in the queue and the per-model worker ceiling. "warn" logs what would be
    # refused; "enforce" refuses (503, no job created); "off" skips the checks.
    admission_control: str = "warn"
    # A submitted job still queued after this many seconds is qdel'd and the boot fails
    # (503): the caller has timed out anyway, and a queued worker is worse than none.
    boot_start_deadline_seconds: int = 300
    # v0.3.60 per-group opt-out ([gateway] admission_opt_out_groups = ["course-101"]): an
    # opted-out group is never REFUSED by enforce (its would-be refusals are logged and
    # counted, as in warn), and the background queued-boot sweep never cancels its jobs.
    # The request-path deadline it has always had (v0.3.40) still applies.
    admission_opt_out_groups: tuple = ()
    # v0.3.64 request priority ([priority] section; see priority.py). Absent = off.
    priority: PrioritySettings = field(default_factory=PrioritySettings)
    # Phase B (B1) free scheme ([scheme] section; scheme.py). Absent = disabled: every
    # lgu_ token refused, no store reads, no portal registration.
    scheme: SchemeSettings = field(default_factory=SchemeSettings)
    # Phase B (B2.1): account-wide concurrency slots for scheme accounts ([scheme] concurrency)
    slots: SlotSettings = field(default_factory=SlotSettings)
    # Phase B (B3): served name -> reasons its effective launch would persist content
    # (content_guard.violations); free-scheme requests to these models are refused.
    scheme_content_violations: dict = field(default_factory=dict)
    # Phase B (B2a) per-job worker keys ([worker_auth]; workerauth.py). Absent = no keyed
    # launches; keyed workers already running are still served (if secret_file is set).
    worker_auth: WorkerAuthSettings = field(default_factory=WorkerAuthSettings)
    replacement_verification: VerificationSettings = field(default_factory=VerificationSettings)
    registry_cache_seconds: int = 5          # cache TTL for ssh-cat'd registry
    # Hot-reload poll for models/*.toml + groups/*.toml (Phase 0). 0 = off.
    # Fingerprint compare only; a full parse happens only when a file moved.
    config_reload_seconds: int = 5
    # Phase 1: Postgres mirror DSN (postgresql://user:pass@host:port/db). Empty = disabled.
    postgres_dsn: str = ""
    postgres_queue_max: int = 10_000
    # Token-sync repair (2026-11): the token reconciler (token_reconcile.py). "off" | "observe"
    # (read-only report, the default) | "on". "on" also needs token_audit_since (an ISO-8601
    # instant in the past): audit lines from then on are delivered; earlier lines are the
    # historical backlog, delivered only by `gateway-admin pg-audit-reconcile`.
    postgres_token_reconcile: str = "observe"
    postgres_token_audit_since: str = ""
    # Phase 2: submit leases. "off" = markers only; "shadow" = markers authoritative,
    # leases taken alongside and disagreements counted (default when a DSN is set);
    # "enforce" = leases authoritative, markers still written for old-gateway compat.
    submit_lease_mode: str = "shadow"
    # Phase 2: worker self-registration. Workers POST their registry record to
    # /v1/workers/register with the secret in this file (never in the PBS env —
    # qstat -f shows Variable_List to other users; a file path is safe).
    # registry_mode: "off" = file scrape only; "shadow" = scrape authoritative,
    # self-registered rows compared and disagreements counted; "enforce" = the
    # DB is the registry, scrape only as fallback.
    worker_registration_secret_file: str = ""
    registry_mode: str = "shadow"
    registration_url: str = ""          # what the worker POSTs to, e.g. https://<gateway-host>:8443/v1/workers/register
    # v0.4.2 portal foundation: where the read-only portal keeps its browser sessions
    # (SQLite, 0600). "" = ~/.config/llm-gateway/portal-sessions.db.
    portal_sessions_db: str = ""
    keepalive_interval_seconds: int = 5      # SSE keepalive cadence
    upstream_request_timeout: int = 600      # httpx total timeout per upstream request

    # -- pre-walltime replacement -----------------------------------------
    # Background task in WorkerRegistry polls every replacement_check_interval
    # seconds; for any ready worker whose remaining walltime is less than
    # replacement_lead_seconds, submits a successor so the next request
    # after the cliff hands off cleanly (no 7-10 min cold-boot stall).
    # Set replacement_lead_seconds to 0 to disable.
    replacement_check_interval_seconds: int = 60
    replacement_lead_seconds: int = 900      # 15 min default
    # Phase 3a crash-reboot of perpetual providers (per-group opt-in, see
    # GroupSpec.crash_reboot). A served name must be missing for the grace
    # period before it is re-booted (lets a walltime successor register), and
    # a model that keeps dying is re-booted at most max_per_hour times.
    crash_reboot_grace_seconds: int = 120
    crash_reboot_max_per_hour: int = 2

    # -- HA failover -------------------------------------------------------
    # passive=True: gateway never submits new workers. It only ROUTES to
    # workers already in the shared registry. Use on the secondary in an
    # active/passive HA pair so two gateways don't race to qsub for the same
    # served_name on first request. Failover = flip to false on secondary
    # after the primary dies.
    passive: bool = False

    # -- gateway identity (used for cross-gateway submission deduplication) -
    # Persists into the shared submission-marker so other gateways can
    # tell which one owns an in-flight submit. Auto-derived from hostname+pid
    # if unset in TOML.
    gateway_id: str = ""

    # -- TLS termination (Phase 6) ----------------------------------------
    # When both are set, uvicorn terminates TLS using the given files.
    # Designed for a self-signed multi-SAN cert distributed once to users
    # (see admin/USER_ONBOARDING.md). Absent → plain HTTP (workstation/dev).
    tls_cert_file: Path | None = None
    tls_key_file: Path | None = None

    # -- IP allowlist (Phase 6) -------------------------------------------
    # Comma-separated CIDR strings. Empty → no IP-level filtering (default).
    # Bearer auth still applies; this is defense-in-depth so unknown sources
    # don't even get to the auth header parse.
    allowlist_cidrs: list[str] = field(default_factory=list)

    # -- dynamic forward port allocation -----------------------------------
    forward_port_low: int = 39000
    forward_port_high: int = 39999

    # -- HA auto-failover ([failover], standby side only) -------------------
    # When set on a passive gateway, a background loop polls the peer's
    # /health. Peer down for promote_after_seconds → this gateway PROMOTES
    # itself (passive=False at runtime) and starts submitting workers. Peer
    # healthy again for demote_after_seconds → auto-DEMOTE back to passive
    # (only if the promotion was automatic; a hand-configured active gateway
    # never demotes itself). Empty peer_health_url disables the loop.
    failover_peer_health_url: str = ""
    # v0.3.44 ([gateway] peer_health_urls): the OTHER gateways' /health URLs. A worker
    # replacement waits for their in-flight requests on the predecessor to reach zero
    # before qdel. failover_peer_health_url is included automatically when set.
    peer_health_urls: list = field(default_factory=list)
    failover_promote_after_seconds: int = 90
    failover_demote_after_seconds: int = 120
    failover_check_interval_seconds: int = 10
    # Role file consumed by the state-sync timer (skip pulls while promoted
    # so admin changes made during a failover window aren't clobbered).
    failover_role_file: Path = field(
        default_factory=lambda: Path.home() / ".config/llm-gateway/role")

    # ------------------------------------------------------------------
    # Hot reload (Phase 0, 2026-09-06). Both loaders build a FRESH dict and
    # swap the attribute, instead of clear()-then-fill. On a single-threaded
    # event loop the old form was not actually observable mid-reload (no
    # await inside), but the swap is defence in depth and makes the
    # "keep the old table on total failure" guard possible.
    # ------------------------------------------------------------------
    @staticmethod
    def _dir_fingerprint(d: Path) -> tuple:
        """Change detector for a config dir: (name, mtime_ns, size, inode) of
        every *.toml. Same idea as TokenStore's fingerprint — mtime alone has
        filesystem-granularity races; inode changes on atomic replace."""
        if not d.exists():
            return ()
        out = []
        for p in sorted(d.glob("*.toml")):
            try:
                st = p.stat()
                out.append((p.name, st.st_mtime_ns, st.st_size, st.st_ino))
            except OSError:
                out.append((p.name, -1, -1, -1))
        return tuple(out)

    def load_models(self) -> None:
        """Scan models_dir for *.toml and (atomically) replace self.models."""
        new: dict = {}
        if self.models_dir.exists():
            for p in sorted(self.models_dir.glob("*.toml")):
                try:
                    spec = _parse_model_toml(p)
                except Exception as e:
                    # Same rule as groups: a broken edit keeps the last valid spec.
                    prev = self.models.get(p.stem)
                    if prev is not None:
                        log.error(f"[config] model {p.name} INVALID ({e}) — keeping the previously loaded version")
                        new[prev.name] = prev
                        if prev.served_name and prev.served_name != prev.name:
                            new[prev.served_name] = prev
                    else:
                        log.warning(f"[config] skipping {p.name}: {e}")
                    continue
                new[spec.name] = spec
                if spec.served_name and spec.served_name != spec.name:
                    new[spec.served_name] = spec
        # Guard: a reload that would EMPTY a previously non-empty table while
        # TOML files still exist means every file failed to parse (or the dir
        # is unreadable). Keep serving the old table rather than wiping the
        # fleet on one bad edit or a transient NFS stall.
        if not new and self.models and any(self.models_dir.glob("*.toml")):
            log.error("[config] models reload produced 0 specs from a non-empty dir "
                      "— keeping the previous %d entries", len(self.models))
            return
        self.models = new
        self._models_fp = self._dir_fingerprint(self.models_dir)

    def load_groups(self) -> None:
        """Scan groups_dir for *.toml and (atomically) replace self.groups.

        A group naming a queue outside allowed_queues, or a model with no
        matching ModelSpec, is loaded with a warning — the offending model
        is dropped, an offending queue falls back to SCHEDULER_QUEUE — so one bad
        TOML can't take the gateway down.
        """
        new: dict = {}
        if self.groups_dir.exists():
            for p in sorted(self.groups_dir.glob("*.toml")):
                try:
                    spec = _parse_group_toml(p, self)
                except Exception as e:
                    # A file that FAILS TO PARSE must not silently unload a group
                    # that was valid a second ago (2026-09-07: a bad edit to
                    # gateway-admin.toml dropped the production group for 12 min).
                    # Keep the previous spec for that group and say so loudly;
                    # only a group with no prior valid spec is skipped.
                    prev = self.groups.get(p.stem)
                    if prev is not None:
                        log.error(f"[config] group {p.name} INVALID ({e}) — keeping the previously loaded "
                                  f"version; fix the file")
                        new[prev.name] = prev
                    else:
                        log.warning(f"[config] skipping group {p.name}: {e}")
                    continue
                new[spec.name] = spec
        if not new and self.groups and any(self.groups_dir.glob("*.toml")):
            log.error("[config] groups reload produced 0 groups from a non-empty dir "
                      "— keeping the previous %d entries", len(self.groups))
            return
        self._resolve_tiers(new)
        self.groups = new
        self._validate_group_sharing()
        self._groups_fp = self._dir_fingerprint(self.groups_dir)
        self.recompute_content_guard()

    def recompute_content_guard(self) -> None:
        """B3: which scheme-open models would persist content as launched now. Runs at the
        end of every groups load -- startup, hot reload (a models change reloads groups too)
        and admin group edits -- and when a launch file it read changes (reload_if_changed),
        so a change that makes a model reachable or unsafe is seen at once. Never raises: a
        guard failure marks every scheme-open model unsafe."""
        from . import content_guard
        try:
            self._content_guard_fp = content_guard.fingerprint(self)
            found = content_guard.violations(self)
        except Exception as e:
            self._content_guard_fp = None
            log.error("[config] content guard failed (%s); every scheme-open model is refused to the scheme", e)
            found = {m: [f"content guard failed: {type(e).__name__}"]
                     for m, s in self.models.items() if getattr(s, "scheme_routes", ())}
        for m, why in sorted(found.items()):
            if self.scheme_content_violations.get(m) != why:
                log.error("[config] scheme access to %s REFUSED: its launch would persist content: %s",
                          m, "; ".join(why))
        self.scheme_content_violations = found

    @staticmethod
    def _tier_provider_for(g: "GroupSpec", groups: dict) -> "GroupSpec | None":
        """The group whose `tiers` table `g` reads: itself if it declares tiers,
        else `tier_provider`, else the single consented shares_workers_with partner
        that declares tiers. Consent is checked here too (provider.shared_with)."""
        if g.tiers:
            return g
        if g.tier_provider:
            prov = groups.get(g.tier_provider)
            if prov is None or not prov.tiers:
                log.warning(f"[config] group {g.name}: tier_provider {g.tier_provider!r} unknown or has no tiers")
                return None
            if g.name not in prov.shared_with or g.tier_provider not in g.shares_workers_with:
                log.warning(f"[config] group {g.name}: tier_provider {g.tier_provider!r} not a consented "
                            "sharing link (needs shared_with + shares_workers_with); ignored")
                return None
            return prov
        cands = [groups[t] for t in g.shares_workers_with
                 if t in groups and groups[t].tiers and g.name in groups[t].shared_with]
        if len(cands) == 1:
            return cands[0]
        if len(cands) > 1:
            log.warning(f"[config] group {g.name}: several consented providers declare tiers "
                        f"({[c.name for c in cands]}); set tier_provider")
        return None

    def _resolve_tiers(self, groups: dict) -> None:
        """v8: turn `routed_tiers` and `tier:<name>` alias values into concrete
        aliases + routed_models using the provider's `tiers` table. Runs after every
        file is parsed so provider/consumer order does not matter. Explicit concrete
        aliases win over derived ones. A provider's own tier aliases must point at
        models it can boot; a consumer's derived targets become route-only."""
        for gname, g in list(groups.items()):
            if not g.routed_tiers and not g.tier_refs:
                continue
            prov = self._tier_provider_for(g, groups)
            if prov is None:
                log.warning(f"[config] group {gname}: no tier provider resolvable; "
                            f"routed_tiers {list(g.routed_tiers)} / tier aliases {list(g.tier_refs)} dropped")
                continue
            aliases = dict(g.aliases)
            routed = list(g.routed_models)
            wanted: list[tuple[str, str]] = [(a, t) for t, a in g.routed_tiers.items()] + list(g.tier_refs.items())
            for alias, tier in wanted:
                targets = prov.tiers.get(tier)
                if not targets:
                    log.warning(f"[config] group {gname}: tier {tier!r} not declared by provider {prov.name}; "
                                f"alias {alias!r} dropped")
                    continue
                if alias in aliases and alias not in g.tier_refs:
                    log.warning(f"[config] group {gname}: explicit alias {alias!r} wins over derived tier alias")
                    continue
                if prov is g:
                    if targets[0] not in g.models:
                        log.warning(f"[config] group {gname}: tier {tier!r} primary {targets[0]!r} is not in this "
                                    "provider's `models` — it could not boot it; alias dropped")
                        continue
                    missing = [t for t in targets if t not in g.models]
                    if missing:
                        log.warning(f"[config] group {gname}: tier {tier!r} candidates {missing} not bootable here")
                    aliases[alias] = targets[0]
                else:
                    for t in targets:
                        if t in g.models or t in g.perpetual:
                            log.warning(f"[config] group {gname}: tier target {t!r} is also in this group's "
                                        "models/perpetual; keeping it bootable, not route-only")
                        elif t not in routed:
                            routed.append(t)
                    aliases[alias] = targets[0]
            groups[gname] = dataclasses.replace(g, aliases=aliases, routed_models=tuple(routed))

    def reload_if_changed(self) -> dict:
        """Reload models/ and groups/ if their fingerprints moved. Returns a
        summary dict ({} when nothing changed) suitable for logging. Groups
        depend on models (a group's model list is validated against
        self.models), so a models change reloads BOTH."""
        summary: dict = {}
        # MODEL-SWAP HOLD (v0.3.18): while `<groups_dir>/.hold` exists nothing is
        # reloaded, so a multi-file change (provider + consumer aliases, a model
        # TOML) lands in ONE reload instead of straddling a tick. The apply
        # script creates it, installs every file, then removes it. Never left
        # behind: /health.config_hold shows it and the log says so once.
        if (self.groups_dir / ".hold").exists():
            if not getattr(self, "_hold_logged", False):
                log.warning("[config] reload HELD: %s/.hold present (multi-file apply in progress)", self.groups_dir)
                self._hold_logged = True
            return summary
        if getattr(self, "_hold_logged", False):
            log.warning("[config] reload hold released")
            self._hold_logged = False
        aliases_before = self._alias_map()
        mfp = self._dir_fingerprint(self.models_dir)
        gfp = self._dir_fingerprint(self.groups_dir)
        if mfp != getattr(self, "_models_fp", None):
            before = set(self.models)
            self.load_models()
            after = set(self.models)
            summary["models"] = {"added": sorted(after - before),
                                 "removed": sorted(before - after),
                                 "total": len(after)}
            # Served names that vanished while a worker may still be running
            # under them are the one hazardous case — say so loudly.
            if before - after:
                log.warning("[config] model names no longer defined after reload: %s "
                            "— any running worker registered under them is now "
                            "unroutable until the TOML returns", sorted(before - after))
            self.load_groups()            # groups validate against models
            summary["groups"] = {"total": len(self.groups), "reason": "models changed"}
        elif gfp != getattr(self, "_groups_fp", None):
            before = set(self.groups)
            self.load_groups()
            summary["groups"] = {"added": sorted(set(self.groups) - before),
                                 "removed": sorted(before - set(self.groups)),
                                 "total": len(self.groups)}
        if not summary:
            # B3: a launch file the guard read changed where neither fingerprint looks (a
            # provider's toml_overrides file in a subdirectory or outside models/)
            from . import content_guard
            try:
                changed = content_guard.fingerprint(self) != getattr(self, "_content_guard_fp", None)
            except Exception:
                changed = True
            if changed:
                self.recompute_content_guard()
                summary["content_guard"] = {"reason": "launch file changed",
                                            "unsafe": sorted(self.scheme_content_violations)}
        if summary:
            diff = self._alias_diff(aliases_before, self._alias_map())
            if diff:
                summary["aliases"] = diff     # the swap-relevant part of a reload, in the log line
        return summary

    def _alias_map(self) -> dict[tuple[str, str], str]:
        return {(g, a): t for g, spec in self.groups.items() for a, t in spec.aliases.items()}

    @staticmethod
    def _alias_diff(before: dict, after: dict) -> list[str]:
        out = []
        for key in sorted(set(before) | set(after)):
            b, a = before.get(key), after.get(key)
            if b == a:
                continue
            g, alias = key
            if b is None:
                out.append(f"{g}:{alias} added -> {a!r}")
            elif a is None:
                out.append(f"{g}:{alias} removed (was {b!r})")
            else:
                out.append(f"{g}:{alias} {b!r} -> {a!r}")
        return out

    def _validate_group_sharing(self) -> None:
        """Cross-group sharing (R5): enforce directional consent.

        A link (provider `shared_with` ← consumer `shares_workers_with`) is live
        only when BOTH sides declare it. Non-transitive: we only ever consider
        one hop (a consumer's own `shares_workers_with` list), never a provider's
        list of *its* providers. This pass only WARNS about dangling references;
        the actual enforcement is re-applied at call time in
        `shared_worker_groups()`, which drops any link that is not
        bidirectionally consented, so a bad TOML can never misroute access even
        if the warning here was missed.

        The historical pbs_project-match guard was dropped in v0.3.15: it was
        operator defense-in-depth, not a billing mechanism — a shared worker
        always bills its OWNER's project (the --project flag on the submit), so
        a consumer riding shared workers never bills its own project. The match
        forced a self-hosting consumer to duplicate the provider's billing
        project in a second group (two tokens per member).
        """
        for name, spec in self.groups.items():
            for target in spec.shares_workers_with:
                other = self.groups.get(target)
                if other is None:
                    log.warning(f"[config] group {name}: shares_workers_with {target!r} "
                          "unknown; ignored")
                    continue
                if name not in other.shared_with:
                    log.warning(f"[config] group {name}: shares_workers_with {target!r} "
                          f"not consented by {target} (missing shared_with); ignored")
                    continue

    def identity_groups(self) -> dict:
        """v0.4.0: groups that submit as their own cluster account (name -> GroupSpec)."""
        return {n: g for n, g in (self.groups or {}).items() if getattr(g, "uses_identity", False)}

    def identity_accounts(self) -> list[str]:
        """Cluster accounts other than the gateway's own whose jobs the gateway owns
        (sorted, de-duplicated). Empty = no identity group = v0.3.66 behaviour."""
        return sorted({g.ssh_user for g in self.identity_groups().values()})

    def shared_worker_groups(self, group: str | None) -> set[str]:
        """The set of group labels whose workers `group` may use: itself plus any
        consented `shares_workers_with` partners (directional, one hop, validated)."""
        if not group:
            return set()
        spec = self.groups.get(group)
        if spec is None:
            return {group}
        reachable = {group}
        for target in spec.shares_workers_with:
            other = self.groups.get(target)
            if other is not None and group in other.shared_with:
                reachable.add(target)
        return reachable

    def group_for(self, name: str | None) -> "GroupSpec | None":
        """Resolve a group by name, falling back to the default group."""
        if name and name in self.groups:
            return self.groups[name]
        return self.groups.get(self.default_group)

    def load_token_store(self) -> None:
        """Initialize the hashed TokenStore (creates file 0600 if missing)."""
        if not self.tokens_file:
            return
        # Local import to avoid circular dep at module-load time.
        from .tokens import TokenStore
        self.token_store = TokenStore(Path(self.tokens_file).expanduser())


def _parse_model_toml(path: Path) -> ModelSpec:
    raw = tomllib.loads(path.read_text())
    name = raw["model"]["name"]
    served = raw.get("gateway", {}).get("served_model_name", name)
    idle = int(raw.get("gateway", {}).get("idle_timeout_minutes", 20))
    walltime_str = raw.get("pbs", {}).get("walltime", "")
    walltime_seconds = _parse_walltime(walltime_str)
    model_type = raw.get("model", {}).get("model_type", "text")
    backend_name = raw.get("backend", {}).get("name", "")
    # server-side reasoning_effort default: prefer [model], fall back to
    # [backend_args] (where GLM's aspirational value already sits). Free-text
    # so Kimi low/high/max and Qwen xhigh/medium/low both work.
    re_default = raw.get("model", {}).get("reasoning_effort_default",
                    raw.get("backend_args", {}).get("reasoning_effort_default", ""))
    # thinking_default: [model] only (D3, 2026-08-16). bool — absent = False.
    th_default = raw.get("model", {}).get("thinking_default", False)
    timing = _model_timing_overrides(raw.get("gateway", {}))
    scheme_routes = _scheme_routes(raw.get("gateway", {}))
    return ModelSpec(
        name=name,
        served_name=served,
        toml_path=path.resolve(),
        idle_minutes=idle,
        walltime_seconds=walltime_seconds,
        model_type=model_type,
        backend_name=backend_name,
        reasoning_effort_default=str(re_default or ""),
        thinking_default=bool(th_default),
        scheme_routes=scheme_routes,
        split_launch=_split_launch(raw.get("gateway", {})),
        **timing,
    )


# [gateway] key -> inclusive bounds (seconds). An out-of-range or non-integer value makes the
# TOML invalid, and load_models keeps the previously loaded version of that model.
_MODEL_TIMING_BOUNDS = {
    "cold_start_max_seconds": (60, 86400),
    "replacement_lead_seconds": (60, 7 * 86400),
    "verification_timeout_seconds": _TIMEOUT_RANGE,
    "verification_approval_seconds": _APPROVAL_RANGE,
}


def _split_launch(gw: dict) -> bool:
    v = gw.get("split_launch", True)
    if type(v) is not bool:
        raise ValueError(f"[gateway] split_launch must be true or false (got {v!r})")
    return v


def _model_timing_overrides(gw: dict) -> dict:
    out = {}
    for key, (lo, hi) in _MODEL_TIMING_BOUNDS.items():
        if key not in gw:
            continue
        v = gw[key]
        if type(v) is not int or not lo <= v <= hi:
            raise ValueError(f"[gateway] {key} must be an integer {lo}..{hi} (got {v!r})")
        out[key] = v
    return out


# B2.2: generation routes a model may open to the free scheme. Anything else in the list makes
# the TOML invalid (load_models keeps the previously loaded version): a typo never opens or
# silently drops a route.
SCHEME_ROUTE_NAMES = ("v1/chat/completions", "v1/completions", "v1/responses", "v1/messages", "v1/embeddings")


def _scheme_routes(gw: dict) -> tuple:
    v = gw.get("scheme_routes")
    if v is None:
        return ()
    if not isinstance(v, list) or not all(isinstance(x, str) and x in SCHEME_ROUTE_NAMES for x in v):
        raise ValueError(f"[gateway] scheme_routes must be a list drawn from {list(SCHEME_ROUTE_NAMES)} (got {v!r})")
    return tuple(dict.fromkeys(v))


def _parse_group_toml(path: Path, cfg: "GatewayConfig") -> GroupSpec:
    raw = tomllib.loads(path.read_text())
    g = raw.get("group", {})
    c = raw.get("cluster", {})
    s = raw.get("serving", {})

    name = g["name"]
    if not name.replace("-", "").replace("_", "").isalnum():
        raise ValueError(f"group name {name!r} must be alphanumeric/-/_")
    pbs_project = g.get("pbs_project", "")
    if not pbs_project:
        raise ValueError("group.pbs_project is required")

    queue = g.get("queue", "SCHEDULER_QUEUE")
    if queue not in cfg.allowed_queues:
        log.warning(f"[config] group {name}: queue {queue!r} not in allowed_queues "
              f"{sorted(cfg.allowed_queues)}; falling back to SCHEDULER_QUEUE")
        queue = "SCHEDULER_QUEUE"

    models = tuple(s.get("models", []))
    known = tuple(m for m in models if m in cfg.models)
    for m in models:
        if m not in cfg.models:
            log.warning(f"[config] group {name}: model {m!r} has no TOML in models_dir; dropped")

    perpetual = tuple(m for m in s.get("perpetual", []) if m in known)
    crash_reboot = bool(s.get("crash_reboot", False))
    if crash_reboot and not perpetual:
        log.warning(f"[config] group {name}: crash_reboot=true but no `perpetual` models; ignored")
        crash_reboot = False

    placement = s.get("placement", "separate")
    if placement not in ("cohost", "separate"):
        log.warning(f"[config] group {name}: placement {placement!r} unknown; using separate")
        placement = "separate"

    walltime = str(s.get("walltime", "")).strip()
    if walltime:
        wt_s = _parse_walltime(walltime)
        ceiling = _parse_walltime(cfg.allowed_queues[queue]["max_walltime"])
        if wt_s <= 0:
            log.warning(f"[config] group {name}: walltime {walltime!r} malformed; ignoring")
            walltime = ""
        elif ceiling and wt_s > ceiling:
            log.warning(f"[config] group {name}: walltime {walltime} exceeds {queue} "
                  f"ceiling {cfg.allowed_queues[queue]['max_walltime']}; clamping")
            walltime = cfg.allowed_queues[queue]["max_walltime"]

    ssh_key = c.get("ssh_key", "")
    if ssh_key:
        ssh_key = str(Path(ssh_key).expanduser())

    # v3: per-model backend argument overrides
    # TOML layout: [serving.model_overrides."glm-5.2"] with key=value pairs
    model_overrides: dict[str, dict] = {}
    mo_raw = s.get("model_overrides", {})
    if isinstance(mo_raw, dict):
        for model_name, overrides in mo_raw.items():
            if isinstance(overrides, dict) and model_name in known:
                # Filter to known backend_arg keys + custom_args
                filtered = {}
                for k, v in overrides.items():
                    filtered[k] = v
                model_overrides[model_name] = filtered

    # v7 (v0.3.15): route-only shared models. Entries must be known served
    # names and must NOT collide with the bootable lists (models/perpetual) —
    # a model in both would be ambiguous at the boot decision, so the
    # routed_models entry is dropped (the `models` entry stays authoritative).
    # Parsed BEFORE aliases so the alias guard can accept routed targets.
    routed_models_list: list[str] = []
    for m in s.get("routed_models", []):
        if not isinstance(m, str) or m not in cfg.models:
            log.warning(f"[config] group {name}: routed_models entry {m!r} "
                  "unknown model; dropped")
            continue
        if m in known:
            log.warning(f"[config] group {name}: routed_models entry {m!r} is "
                  "also in `models` — a bootable model cannot be route-only; "
                  "dropped from routed_models")
            continue
        if m in perpetual:
            log.warning(f"[config] group {name}: routed_models entry {m!r} is "
                  "also in `perpetual` — dropping from routed_models")
            continue
        routed_models_list.append(m)
    routed_models = tuple(routed_models_list)

    # v4: floating tier aliases (alias -> target served name).
    # Guard: no alias chain (target must be a concrete served name), no shadow
    # of a real served name, no duplicate keys (TOML last-wins is too silent),
    # empty target = reserved (kept, not offered), target must be in cfg.models
    # and in the group's own `known` models.
    # v8 tiers (provider side): tier -> ordered served names, all must be known models.
    tiers: dict[str, tuple[str, ...]] = {}
    tiers_raw = s.get("tiers", {})
    if isinstance(tiers_raw, dict):
        for tname, tv in tiers_raw.items():
            vals = [tv] if isinstance(tv, str) else (tv if isinstance(tv, list) else None)
            if vals is None or not all(isinstance(v, str) for v in vals):
                log.warning(f"[config] group {name}: tier {tname!r} must be a served name or a list; dropped")
                continue
            good = [v for v in vals if v in cfg.models]
            for v in vals:
                if v not in cfg.models:
                    log.warning(f"[config] group {name}: tier {tname!r} target {v!r} unknown model; dropped")
            if good:
                tiers[tname] = tuple(good)
    # v8 routed_tiers (consumer side): list -> "<group>-<tier>", table -> custom alias names.
    routed_tiers: dict[str, str] = {}
    rt_raw = s.get("routed_tiers", [])
    if isinstance(rt_raw, list):
        routed_tiers = {t: f"{name}-{t}" for t in rt_raw if isinstance(t, str)}
    elif isinstance(rt_raw, dict):
        routed_tiers = {t: a for t, a in rt_raw.items() if isinstance(t, str) and isinstance(a, str) and a}
    tier_provider = str(s.get("tier_provider", "") or "")
    tier_refs: dict[str, str] = {}

    aliases: dict[str, str] = {}
    alias_raw = s.get("aliases", {})
    if isinstance(alias_raw, dict):
        # NOTE: duplicate alias keys cannot reach this loop — tomllib already
        # raises TOMLDecodeError "Cannot overwrite a value" and fails the whole
        # group TOML (fail-closed). So no in-loop dedup guard is needed.
        for alias_key, target in alias_raw.items():
            if not isinstance(alias_key, str) or not isinstance(target, str):
                log.warning(f"[config] group {name}: alias {alias_key!r} not str; dropped")
                continue
            tgt = target.strip()
            if tgt == "":            # reserved (R8)
                aliases[alias_key] = ""
                continue
            if tgt.startswith("tier:"):          # v8: resolved after all groups load
                if alias_key in cfg.models:
                    log.warning(f"[config] group {name}: alias {alias_key!r} shadows a served name; dropped")
                    continue
                tier_refs[alias_key] = tgt[5:].strip()
                continue
            if alias_key in cfg.models:
                # no-shadow: alias key must not collide with a real served name
                log.warning(f"[config] group {name}: alias {alias_key!r} shadows a served "
                      f"name; dropped")
                continue
            if tgt not in cfg.models:
                log.warning(f"[config] group {name}: alias {alias_key!r} -> {tgt!r} "
                      f"unknown model; dropped")
                continue
            if tgt not in known and tgt not in routed_models:
                log.warning(f"[config] group {name}: alias {alias_key!r} -> {tgt!r} "
                      "not in group models or routed_models; dropped")
                continue
            aliases[alias_key] = tgt

    # v4: cross-group sharing (R5). Directional consent is validated post-load
    # (in load_groups) so forward/backward links can be cross-checked; here we
    # just parse the two lists and drop self-links + unknown groups later.
    shared_with = tuple(x for x in s.get("shared_with", []) if x != name)
    shares_workers_with = tuple(x for x in s.get("shares_workers_with", [])
                                if x != name)

    # v5: per-model queue override (served name -> queue). Validate: key must be
    # a served name in `known`, value in allowed_queues, and placement != cohost
    # (one job / one queue — an override there would silently no-op).
    queue_overrides: dict[str, str] = {}
    qo_raw = s.get("queue_overrides", {})
    if isinstance(qo_raw, dict):
        for mname, q in qo_raw.items():
            if not isinstance(mname, str) or not isinstance(q, str):
                log.warning(f"[config] group {name}: queue_override {mname!r} not "
                      f"str->str; dropped")
                continue
            if mname not in known:
                log.warning(f"[config] group {name}: queue_override {mname!r} not in "
                      f"group models; dropped")
                continue
            if placement == "cohost":
                log.warning(f"[config] group {name}: queue_override {mname!r} ignored — "
                      f"cohost is single-queue; dropped")
                continue
            if q not in cfg.allowed_queues:
                log.warning(f"[config] group {name}: queue_override {mname!r} -> {q!r} "
                      f"not in allowed_queues {sorted(cfg.allowed_queues)}; dropped")
                continue
            queue_overrides[mname] = q

    # v5.1: per-model walltime override. Mirrors queue_overrides, but each value
    # is clamped against the EFFECTIVE queue's ceiling (queue_overrides.get
    # (mname, queue)), not the group default — so a SCHEDULER_QUEUE_DEDICATED model gets a 60d
    # walltime while its SCHEDULER_QUEUE siblings keep the model TOML default.
    walltime_overrides: dict[str, str] = {}
    wo_raw = s.get("walltime_overrides", {})
    if isinstance(wo_raw, dict):
        for mname, wt in wo_raw.items():
            if not isinstance(mname, str) or not isinstance(wt, str):
                log.warning(f"[config] group {name}: walltime_override {mname!r} not "
                      f"str->str; dropped")
                continue
            if mname not in known:
                log.warning(f"[config] group {name}: walltime_override {mname!r} not in "
                      f"group models; dropped")
                continue
            if placement == "cohost":
                log.warning(f"[config] group {name}: walltime_override {mname!r} "
                      f"ignored — cohost is single-walled; dropped")
                continue
            eff_q = queue_overrides.get(mname, queue)
            ceiling = _parse_walltime(cfg.allowed_queues[eff_q]["max_walltime"])
            wt_s = _parse_walltime(wt)
            if wt_s <= 0:
                log.warning(f"[config] group {name}: walltime_override {mname!r} -> "
                      f"{wt!r} malformed; dropped")
                continue
            if ceiling and wt_s > ceiling:
                log.warning(f"[config] group {name}: walltime_override {mname!r} {wt} "
                      f"exceeds {eff_q} ceiling "
                      f"{cfg.allowed_queues[eff_q]['max_walltime']}; clamping")
                wt = cfg.allowed_queues[eff_q]["max_walltime"]
            walltime_overrides[mname] = wt

    # v6: per-model launcher TOML override (served name -> relative TOML path).
    # Values are repo-relative (e.g. "models/course-101/gemma-3-12b.toml"); resolved
    # against the repo root (models_dir.parent) at parse time and dropped with a
    # warning when the file is missing (a typo would otherwise silently launch
    # the dedicated config and OOM a cohost, the 2026-09-03 course-101 failure mode).
    toml_overrides: dict[str, str] = {}
    to_raw = s.get("toml_overrides", {})
    if isinstance(to_raw, dict):
        repo_root = cfg.models_dir.parent
        for mname, rel in to_raw.items():
            if not isinstance(mname, str) or not isinstance(rel, str):
                log.warning(f"[config] group {name}: toml_override {mname!r} not str->str; dropped")
                continue
            if mname not in known:
                log.warning(f"[config] group {name}: toml_override {mname!r} not in "
                      f"group models; dropped")
                continue
            resolved = (repo_root / rel).resolve()
            if not resolved.is_file():
                log.warning(f"[config] group {name}: toml_override {mname!r} -> {rel!r} "
                      f"file not found at {resolved}; dropped")
                continue
            toml_overrides[mname] = str(resolved)

    submit_mode = str(c.get("submit_mode", "admin") or "admin")
    reg_secret = ""
    if submit_mode == "identity":
        reg_secret = _validate_identity_group(
            name, cfg, ssh_user=str(c.get("ssh_user", "") or ""), ssh_key=ssh_key, placement=placement,
            model_overrides=model_overrides, toml_overrides=toml_overrides,
            hf_token_file=str(c.get("hf_token_file", "") or ""), queue_overrides=queue_overrides,
            reg_secret=str(c.get("registration_secret_file", "") or ""), models_for_check=known)
    elif submit_mode != "admin":
        raise ValueError(f"[cluster] submit_mode must be \"admin\" or \"identity\" (got {submit_mode!r})")
    elif ssh_key:
        # A group switched back to "admin" keeps registering its outstanding identity
        # workers with its own secret until they end (review of 725fbdc, finding 4).
        reg_secret = (str(Path(str(c.get("registration_secret_file"))).expanduser())
                      if c.get("registration_secret_file") else ssh_key + ".regsecret")

    return GroupSpec(
        name=name,
        pbs_project=pbs_project,
        queue=queue,
        ssh_user=c.get("ssh_user", ""),
        ssh_key=ssh_key,
        submit_mode=submit_mode,
        registration_secret_file=reg_secret,
        models=known,
        perpetual=perpetual,
        crash_reboot=crash_reboot,
        max_workers_per_model=max(1, int(s.get("max_workers_per_model", 1))),
        idle_timeout_minutes=int(s.get("idle_timeout_minutes", 60)),
        walltime=walltime,
        placement=placement,
        max_monthly_tokens=int(g.get("max_monthly_tokens", 0)),
        serving_locked=_serving_locked(name, g),
        toml_path=path.resolve(),
        model_overrides=model_overrides,
        hf_token_file=c.get("hf_token_file", ""),
        aliases=aliases,
        shared_with=shared_with,
        shares_workers_with=shares_workers_with,
        queue_overrides=queue_overrides,
        walltime_overrides=walltime_overrides,
        toml_overrides=toml_overrides,
        routed_models=routed_models,
        tiers=tiers,
        routed_tiers=routed_tiers,
        tier_provider=tier_provider,
        tier_refs=tier_refs,
    )


_ACCOUNT_RE = re.compile(r"^[a-z_][a-z0-9._-]{0,31}$")


def _validate_identity_group(name: str, cfg: "GatewayConfig", *, ssh_user: str, ssh_key: str,
                             placement: str, model_overrides: dict, toml_overrides: dict,
                             hf_token_file: str, queue_overrides: dict, reg_secret: str,
                             models_for_check: tuple = ()) -> str:
    """v0.4.0: a group that submits as its own cluster account. Anything this release
    cannot carry through the forced command is refused at parse (the group is then
    skipped, or its previous valid spec kept) rather than silently submitted as the
    gateway's account. Returns the resolved registration-secret path."""
    def bad(why: str):
        raise ValueError(f"submit_mode = \"identity\": {why}")
    if not _ACCOUNT_RE.match(ssh_user):
        bad(f"[cluster] ssh_user {ssh_user!r} is not a valid account name")
    if ssh_user == cfg.cluster_user:
        bad(f"[cluster] ssh_user is the gateway's own account ({ssh_user}); that is submit_mode \"admin\"")
    if not ssh_key:
        bad("[cluster] ssh_key is required")
    if not Path(ssh_key).is_file() or not Path(ssh_key + ".pub").is_file():
        bad(f"[cluster] ssh_key {ssh_key} (and {ssh_key}.pub) must exist on this gateway host")
    if placement != "separate":
        bad("placement must be \"separate\" (cohost jobs are not supported for identity groups yet)")
    # Its workers exist only as self-registered Postgres rows (they cannot write the shared storage
    # registry): without the DB, a registry read of it and worker registration this
    # gateway could neither see, route to nor adopt them.
    if not getattr(cfg, "postgres_dsn", ""):
        bad("[postgres] dsn is required (identity workers register in Postgres only)")
    if getattr(cfg, "registry_mode", "off") not in ("shadow", "enforce"):
        bad("[postgres] registry_mode must be \"shadow\" or \"enforce\" (identity workers are read from Postgres)")
    if not getattr(cfg, "worker_registration_secret_file", "") or not getattr(cfg, "registration_url", ""):
        bad("[gateway] worker_registration_secret_file and registration_url are required")
    # v0.4.0 (review of 725fbdc): an identity worker enforces a per-job API key, which only
    # the single-node SGLang launch path carries (sglang.sh); anything else is refused here
    # rather than booted without it.
    for m in models_for_check:
        spec = cfg.models.get(m)
        if spec is None:
            continue
        if (spec.backend_name or "") != "sglang" or (spec.model_type or "text") != "text":
            bad(f"model {m!r}: identity groups serve single-node SGLang text models only "
                f"(backend {spec.backend_name!r}, type {spec.model_type!r})")
        try:
            nodes = int((tomllib.loads(Path(spec.toml_path).read_text()).get("pbs") or {}).get("nodes", 1) or 1)
        except (OSError, ValueError, tomllib.TOMLDecodeError):
            nodes = 0
        if nodes != 1:
            bad(f"model {m!r}: identity groups serve single-node models only ([pbs] nodes = {nodes})")
    for label, val in (("[serving.model_overrides]", model_overrides),
                       ("[serving.toml_overrides]", toml_overrides),
                       ("[serving.queue_overrides]", queue_overrides),
                       ("[cluster] hf_token_file", hf_token_file)):
        if val:
            bad(f"{label} is not supported for identity groups yet (the forced command "
                f"launches the model TOML as shipped)")
    return str(Path(reg_secret).expanduser()) if reg_secret else ssh_key + ".regsecret"


def perpetual_coupling_warnings(g: "GroupSpec", serving: dict) -> list[str]:
    """Non-fatal warnings when an alias repoint couples or decouples it from
    the group's perpetual set (plan §2.4, guard 6).

    Two hazards, both of which the `[serving]` edit can move in the SAME call
    (aliases and perpetual live together), so warn rather than block:

      * Repointing an alias AWAY from a target that stays in `perpetual`
        strands that model's warm worker — it keeps being pinned and renewed
        even though no alias (and possibly nothing) references it.
      * Repointing an alias TO a target that is NOT in `perpetual` means the
        first request cold-boots it (7-10 min stall) instead of finding it warm.

    `serving` is the exact dict `update_group_serving` accepts; only `aliases`
    and `perpetual` are consulted, with the group's current values filling any
    gaps. Pure — no mutation, no raised exceptions.
    """
    old_aliases = dict(g.aliases)
    new_aliases = dict(serving.get("aliases", g.aliases))
    new_perp = set(serving.get("perpetual", g.perpetual))
    warnings: list[str] = []
    for ak, new_tgt in new_aliases.items():
        new_tgt = (new_tgt or "").strip()
        old_tgt = (old_aliases.get(ak) or "").strip()
        if new_tgt == old_tgt:
            continue  # unchanged, or both reserved/empty
        if old_tgt and old_tgt in new_perp:
            warnings.append(
                f"alias {ak!r} repointed away from perpetual model {old_tgt!r}: "
                f"its warm worker is now stranded unless you also remove "
                f"{old_tgt!r} from [serving].perpetual")
        if new_tgt and new_tgt not in new_perp:
            warnings.append(
                f"alias {ak!r} now points to non-perpetual model {new_tgt!r}: "
                f"the first request will cold-boot it")
    return warnings


# [serving] keys update_group_serving() writes itself; every other key in the file is carried.
_SERVING_WRITER_KEYS = frozenset({
    "models", "perpetual", "placement", "idle_timeout_minutes", "walltime", "shared_with",
    "shares_workers_with", "aliases", "queue_overrides", "walltime_overrides", "model_overrides"})


def _aliases_to_write(g: "GroupSpec", raw: dict, serving: dict) -> dict:
    """The [serving.aliases] table to write. Not edited: the file's own table, so `tier:`
    references stay references and aliases derived from routed_tiers are not frozen into
    concrete ones. Edited: the caller's table, minus entries that only echo a derived alias,
    and with an unchanged `tier:` alias written back as the reference."""
    raw_al = raw.get("aliases", {})
    raw_al = {str(k): str(v) for k, v in raw_al.items()} if isinstance(raw_al, dict) else {}
    if "aliases" not in serving:
        return raw_al
    derived = set(g.routed_tiers.values()) - set(raw_al)
    out = {}
    for ak, tgt in dict(serving["aliases"]).items():
        if ak in derived and tgt == g.aliases.get(ak):
            continue
        if ak in g.tier_refs and tgt == g.aliases.get(ak) and ak in raw_al:
            tgt = raw_al[ak]
        out[ak] = tgt
    return out


def _serving_locked(name: str, g: dict) -> bool:
    """[group] serving_locked. Anything other than a TOML boolean locks (fail closed)."""
    v = g.get("serving_locked", False)
    if isinstance(v, bool):
        return v
    log.warning(f"[config] group {name}: serving_locked = {v!r} is not a boolean; treating the group as locked")
    return True


def update_group_serving(cfg: "GatewayConfig", name: str, serving: dict) -> "GroupSpec":
    """Rewrite the [serving] section of a group's TOML and hot-reload groups.

    `serving` may contain: models (list), perpetual (list), placement (str),
    idle_timeout_minutes (int), walltime (str, "" clears the override),
    aliases (dict[str,str] — alias -> target, "" = reserved), shared_with (list),
    shares_workers_with (list).
    Values are merged over the group's current settings; [group]/[cluster]
    sections (centre-managed) are left byte-for-byte untouched. Validation
    happens on reload via _parse_group_toml — same rules as boot.
    """
    g = cfg.groups.get(name)
    if g is None or g.toml_path is None:
        raise KeyError(f"unknown group {name!r}")
    # The file's own [serving] table. Keys this writer does not manage (routed_models,
    # routed_tiers, tiers, tier_provider, toml_overrides, crash_reboot,
    # max_workers_per_model, anything newer) are carried through from it unchanged:
    # the splice below replaces the whole section, so a key not re-emitted is deleted.
    raw = tomllib.loads(g.toml_path.read_text()).get("serving", {})
    raw_routed = [m for m in raw.get("routed_models", []) if isinstance(m, str)] \
        if isinstance(raw.get("routed_models", []), list) else []

    merged = {
        "models": list(serving.get("models", g.models)),
        "perpetual": list(serving.get("perpetual", g.perpetual)),
        "placement": serving.get("placement", g.placement),
        "idle_timeout_minutes": int(serving.get("idle_timeout_minutes",
                                                g.idle_timeout_minutes)),
        "walltime": serving.get("walltime", g.walltime),
        "aliases": _aliases_to_write(g, raw, serving),
        "shared_with": list(serving.get("shared_with", g.shared_with)),
        "shares_workers_with": list(serving.get("shares_workers_with",
                                                g.shares_workers_with)),
        "queue_overrides": dict(serving.get("queue_overrides",
                                            g.queue_overrides)),
        "walltime_overrides": dict(serving.get("walltime_overrides",
                                                g.walltime_overrides)),
    }
    if merged["placement"] not in ("cohost", "separate"):
        raise ValueError(f"placement must be cohost or separate")
    if merged["idle_timeout_minutes"] < 0:
        raise ValueError("idle_timeout_minutes must be >= 0 (0 = never)")
    wt = str(merged["walltime"]).strip()
    if wt:
        wt_s = _parse_walltime(wt)
        if wt_s <= 0:
            raise ValueError(f"walltime {wt!r} must be HH:MM:SS")
        ceiling = _parse_walltime(cfg.allowed_queues[g.queue]["max_walltime"])
        if ceiling and wt_s > ceiling:
            raise ValueError(
                f"walltime {wt} exceeds {g.queue} ceiling "
                f"{cfg.allowed_queues[g.queue]['max_walltime']}")
    unknown = [m for m in merged["models"] if m not in cfg.models]
    if unknown:
        raise ValueError(f"unknown model(s): {unknown}")
    bad_perp = [m for m in merged["perpetual"] if m not in merged["models"]]
    if bad_perp:
        raise ValueError(f"perpetual model(s) not in group models: {bad_perp}")
    # Alias guards mirror _parse_group_toml (no-shadow, target known+in-group,
    # no-chain). Empty target "" is reserved and kept.
    for ak, tgt in (merged["aliases"].items() if "aliases" in serving else ()):
        tgt = (tgt or "").strip()
        if tgt == "" or tgt.startswith("tier:"):
            continue
        if ak in cfg.models:
            raise ValueError(f"alias {ak!r} shadows a served name")
        if tgt not in cfg.models:
            raise ValueError(f"alias {ak!r} -> {tgt!r}: unknown model")
        if tgt not in merged["models"] and tgt not in raw_routed:
            raise ValueError(f"alias {ak!r} -> {tgt!r}: not in group models")
    # v5: per-model queue override — same guard shape as perpetual ⊆ models.
    bad_qo_name = [m for m in merged["queue_overrides"] if m not in merged["models"]]
    if bad_qo_name:
        raise ValueError(f"queue_override model(s) not in group models: {bad_qo_name}")
    bad_qo_queue = [q for q in merged["queue_overrides"].values()
                    if q not in cfg.allowed_queues]
    if bad_qo_queue:
        raise ValueError(f"queue_override queue(s) not in allowed_queues "
                         f"{sorted(cfg.allowed_queues)}: {bad_qo_queue}")
    if merged["placement"] == "cohost" and merged["queue_overrides"]:
        raise ValueError("queue_overrides are not allowed on a cohost group "
                         "(one PBS job = one queue)")
    bad_wo_name = [m for m in merged["walltime_overrides"]
                   if m not in merged["models"]]
    if bad_wo_name:
        raise ValueError(f"walltime_override model(s) not in group models: "
                         f"{bad_wo_name}")
    if merged["placement"] == "cohost" and merged["walltime_overrides"]:
        raise ValueError("walltime_overrides are not allowed on a cohost group "
                         "(one PBS job = one walltime)")
    for mname, wt in merged["walltime_overrides"].items():
        wt_s = _parse_walltime(str(wt))
        if wt_s <= 0:
            raise ValueError(f"walltime_override {mname!r} -> {wt!r} malformed")
        eff_q = merged["queue_overrides"].get(mname, g.queue)
        ceiling = _parse_walltime(cfg.allowed_queues[eff_q]["max_walltime"])
        if ceiling and wt_s > ceiling:
            raise ValueError(
                f"walltime_override {mname!r} {wt} exceeds {eff_q} ceiling "
                f"{cfg.allowed_queues[eff_q]['max_walltime']}")

    def _lit(v) -> str:
        if isinstance(v, bool):               # before int: str(True) is not TOML
            return "true" if v else "false"
        if isinstance(v, list):
            return "[" + ", ".join(json.dumps(x) for x in v) + "]"
        if isinstance(v, dict):
            # dict -> [serving.aliases] sub-table is emitted separately; not lit here
            return json.dumps(v)
        if isinstance(v, int):
            return str(v)
        return json.dumps(v)

    section = ["[serving]"]
    for k in ("models", "perpetual", "placement", "idle_timeout_minutes"):
        section.append(f"{k} = {_lit(merged[k])}")
    if wt:
        section.append(f"walltime = {_lit(wt)}")
    if merged["shared_with"]:
        section.append(f"shared_with = {_lit(list(merged['shared_with']))}")
    if merged["shares_workers_with"]:
        section.append(
            f"shares_workers_with = {_lit(list(merged['shares_workers_with']))}")
    carried = {k: v for k, v in raw.items() if k not in _SERVING_WRITER_KEYS}
    for k, v in carried.items():              # plain values first: they must precede any sub-table
        if not isinstance(v, dict):
            section.append(f"{k} = {_lit(v)}")
    if merged["aliases"]:
        # emit a [serving.aliases] sub-table so tomllib round-trips a dict
        section_aliases = ["[serving.aliases]"]
        for ak, tgt in merged["aliases"].items():
            section_aliases.append(f"{json.dumps(str(ak))} = {json.dumps(str(tgt))}")
        section.append("\n".join(section_aliases))
    if merged["queue_overrides"]:
        # v5: [serving.queue_overrides] sub-table (served name -> queue)
        section_qo = ["[serving.queue_overrides]"]
        for mname, q in merged["queue_overrides"].items():
            section_qo.append(f"{json.dumps(str(mname))} = {json.dumps(str(q))}")
        section.append("\n".join(section_qo))
    if merged["walltime_overrides"]:
        # v5.1: [serving.walltime_overrides] sub-table (served name -> walltime)
        section_wo = ["[serving.walltime_overrides]"]
        for mname, wt in merged["walltime_overrides"].items():
            section_wo.append(f"{json.dumps(str(mname))} = {json.dumps(str(wt))}")
        section.append("\n".join(section_wo))
    # RE-EMIT [serving.model_overrides.<model>] (DATA-LOSS FIX 2026-08-21).
    # The splice below deliberately consumes every [serving.*] sub-table so a
    # re-edit cannot duplicate [serving.aliases]. That means anything not
    # re-emitted here is DELETED. model_overrides is not part of `serving`'s
    # editable key set, so without this block an unrelated [serving] edit
    # (perpetual, idle_timeout, an alias) silently wiped a group's per-model
    # overrides — e.g. course-101's four cohost VRAM pins, whose loss would let
    # qwen3.6 boot at the dedicated 0.85 and starve its three co-tenants.
    # Carried through verbatim from the in-memory GroupSpec; `update_model_
    # overrides()` remains the only writer that changes them.
    for _mname, _ov in (g.model_overrides or {}).items():
        if not _ov:
            continue
        section.append(f"[serving.model_overrides.{json.dumps(str(_mname))}]")
        for _k, _v in _ov.items():
            section.append(f"{_k} = {_lit(_v)}")
    def _table(path: str, d: dict) -> None:
        section.append(f"[{path}]")
        for k, v in d.items():
            if not isinstance(v, dict):
                section.append(f"{json.dumps(str(k))} = {_lit(v)}")
        for k, v in d.items():
            if isinstance(v, dict):
                _table(f"{path}.{json.dumps(str(k))}", v)
    for k, v in carried.items():
        if isinstance(v, dict):
            _table(f"serving.{k}", v)
    section_text = "\n".join(section) + "\n"

    # Splice: replace the existing [serving] section INCLUDING any [serving.*]
    # sub-tables ([serving.aliases], [serving.model_overrides.<m>]) — up to the
    # next TOP-LEVEL section header or EOF. The negative lookahead (?!serving\.)
    # is what lets the match span sub-tables instead of stopping at the first
    # one and duplicating it on the next edit (BUG: a re-edit duplicated
    # [serving.aliases] -> tomllib "Cannot declare twice" -> group dropped).
    text = g.toml_path.read_text()
    m = re.search(r"(?ms)^\[serving\]\s*?\n.*?(?=^\[(?!serving\.)|\Z)", text)
    if m:
        text = text[: m.start()] + section_text + text[m.end():]
    else:
        text = text.rstrip("\n") + "\n\n" + section_text
    try:                                      # never replace the group file with text that does not parse
        new_serving = tomllib.loads(text).get("serving", {})
    except tomllib.TOMLDecodeError as e:
        raise ValueError(f"refusing to write {g.toml_path.name}: the edited file would not parse ({e})")
    lost = [k for k in carried if new_serving.get(k) != raw[k]]
    if lost:
        raise ValueError(f"refusing to write {g.toml_path.name}: unmanaged serving key(s) {lost} would change")
    tmp = g.toml_path.with_suffix(".toml.tmp")
    tmp.write_text(text)
    tmp.replace(g.toml_path)

    cfg.load_groups()
    return cfg.groups[name]


# ---- group CRUD (v3 — super-admin management) ------------------------------

_GROUP_TEMPLATE = """\
[group]
name         = {name}
pbs_project  = {pbs_project}
queue        = {queue}
max_monthly_tokens = {max_monthly_tokens}

[cluster]
ssh_user = {ssh_user}
ssh_key  = {ssh_key}
# Path to a file containing a HuggingFace token for downloading gated models.
# Leave empty to use the gateway-wide default token (secrets/hf_token).
# Superadmins can set per-group tokens via: gateway-admin set-hf-token <group>
hf_token_file = {hf_token_file}

[serving]
models    = {models_lit}
perpetual = []
placement = {placement}
idle_timeout_minutes = {idle_timeout_minutes}
"""


def _toml_lit(v) -> str:
    """Format a Python value as a TOML literal (used by both the group
    template builder and the regex-splice writers)."""
    if isinstance(v, list):
        return "[" + ", ".join(_toml_lit(x) for x in v) + "]"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return str(v)
    if v is None:
        return '""'
    return json.dumps(str(v))


def create_group(
    cfg: "GatewayConfig",
    name: str,
    *,
    pbs_project: str,
    queue: str = "SCHEDULER_QUEUE",
    ssh_user: str = "",
    ssh_key: str = "",
    max_monthly_tokens: int = 0,
    models: list[str] | None = None,
    idle_timeout_minutes: int = 60,
    walltime: str = "",
    placement: str = "separate",
    hf_token_file: str = "",
) -> "GroupSpec":
    """Create a new group TOML and hot-reload.

    Raises FileExistsError if the group already exists, ValueError on invalid
    name/queue/models.
    """
    if not name.replace("-", "").replace("_", "").isalnum():
        raise ValueError(f"group name {name!r} must be alphanumeric/-/_")
    if name in cfg.groups:
        raise FileExistsError(f"group {name!r} already exists")
    if queue not in cfg.allowed_queues:
        raise ValueError(f"queue {queue!r} not in allowed_queues "
                         f"{sorted(cfg.allowed_queues)}")
    unknown = [m for m in (models or []) if m not in cfg.models]
    if unknown:
        raise ValueError(f"unknown model(s): {unknown}")

    path = cfg.groups_dir / f"{name}.toml"
    content = _GROUP_TEMPLATE.format(
        name=json.dumps(name),
        pbs_project=json.dumps(pbs_project),
        queue=json.dumps(queue),
        max_monthly_tokens=max_monthly_tokens,
        ssh_user=json.dumps(ssh_user),
        ssh_key=json.dumps(ssh_key),
        models_lit=_toml_lit(models or []),
        placement=json.dumps(placement),
        idle_timeout_minutes=idle_timeout_minutes,
        hf_token_file=json.dumps(hf_token_file),
    )
    if walltime:
        content += f"walltime = {json.dumps(walltime)}\n"
    path.write_text(content)
    cfg.load_groups()
    return cfg.groups[name]


def update_group(
    cfg: "GatewayConfig",
    name: str,
    *,
    pbs_project: str | None = None,
    queue: str | None = None,
    ssh_user: str | None = None,
    ssh_key: str | None = None,
    max_monthly_tokens: int | None = None,
) -> "GroupSpec":
    """Update [group] / [cluster] fields of an existing group TOML.

    Only writes fields that are not None. The [serving] section is left
    untouched (owners edit that via update_group_serving). Hot-reloads after.
    """
    g = cfg.groups.get(name)
    if g is None or g.toml_path is None:
        raise KeyError(f"unknown group {name!r}")

    if queue is not None and queue not in cfg.allowed_queues:
        raise ValueError(f"queue {queue!r} not in allowed_queues "
                         f"{sorted(cfg.allowed_queues)}")

    text = g.toml_path.read_text()

    def _replace_in_section(section: str, key: str, value: str) -> None:
        """Replace or insert a key=value line within a [section]."""
        nonlocal text
        import re
        # Find the section
        sec_pat = re.compile(
            rf"(?m)^(\[{re.escape(section)}\]\s*\n)"
            rf"(.*?)(?=^\[[a-zA-Z]|\Z)",
            re.DOTALL,
        )
        m = sec_pat.search(text)
        if not m:
            # Section doesn't exist — append it
            text = text.rstrip("\n") + f"\n\n[{section}]\n{key} = {value}\n"
            return
        sec_body = m.group(2)
        line_pat = re.compile(
            rf"(?m)^(\s*{re.escape(key)}\s*=\s*)(.*)$"
        )
        if line_pat.search(sec_body):
            sec_body = line_pat.sub(rf"\g<1>{value}", sec_body)
        else:
            sec_body = sec_body.rstrip("\n") + f"\n{key} = {value}\n"
        text = text[:m.start(2)] + sec_body + text[m.end(2):]

    if pbs_project is not None:
        _replace_in_section("group", "pbs_project", json.dumps(pbs_project))
    if queue is not None:
        _replace_in_section("group", "queue", json.dumps(queue))
    if max_monthly_tokens is not None:
        _replace_in_section("group", "max_monthly_tokens", str(max_monthly_tokens))
    if ssh_user is not None:
        _replace_in_section("cluster", "ssh_user", json.dumps(ssh_user))
    if ssh_key is not None:
        _replace_in_section("cluster", "ssh_key", json.dumps(ssh_key))

    tmp = g.toml_path.with_suffix(".toml.tmp")
    tmp.write_text(text)
    tmp.replace(g.toml_path)
    cfg.load_groups()
    return cfg.groups[name]


def delete_group(cfg: "GatewayConfig", name: str) -> bool:
    """Delete a group's TOML file. Returns True if deleted.

    Raises KeyError if the group doesn't exist.
    Does NOT revoke tokens for the group — they simply stop resolving to
    a valid group after reload. The operator should revoke them separately.
    """
    g = cfg.groups.get(name)
    if g is None or g.toml_path is None:
        raise KeyError(f"unknown group {name!r}")
    if name == cfg.default_group:
        raise ValueError("cannot delete the default (admin) group")
    g.toml_path.unlink()
    cfg.load_groups()
    return True


def _write_toml(path: Path, data: dict) -> None:
    """Write a dict back to a TOML file, preserving basic formatting."""
    try:
        import tomli_w
        path.write_text(tomli_w.dumps(data))
    except ImportError:
        # Fallback: manual TOML writer (limited but sufficient for our schema)
        lines = []
        _write_toml_section(data, lines, prefix="")
        path.write_text("\n".join(lines) + "\n")


def _write_toml_section(d: dict, lines: list, prefix: str, indent: str = "") -> None:
    """Simple recursive TOML serializer for our group/model config schema."""
    scalars = {k: v for k, v in d.items() if not isinstance(v, (dict, list))}
    arrays = {k: v for k, v in d.items() if isinstance(v, list)}
    tables = {k: v for k, v in d.items() if isinstance(v, dict)}

    for k, v in scalars.items():
        lines.append(f"{indent}{k} = {_toml_value(v)}")
    for k, v in arrays.items():
        lines.append(f"{indent}{k} = [{', '.join(_toml_value(x) for x in v)}]")
    for k, v in tables.items():
        section_name = f"{prefix}.{k}" if prefix else k
        # Quote if contains special chars
        if not k.replace("_", "").replace("-", "").isalnum():
            section_name = f'{prefix}."{k}"' if prefix else f'"{k}"'
        lines.append(f"\n[{section_name}]")
        _write_toml_section(v, lines, prefix=section_name)


def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return str(v)
    if isinstance(v, str):
        import json
        return json.dumps(v)
    if v is None:
        return '""'
    return str(v)


def update_model_overrides(
    cfg: "GatewayConfig",
    group_name: str,
    model_name: str,
    overrides: dict,
) -> None:
    """Write/clear per-model backend arg overrides in a group's TOML.

    Uses regex-splice to preserve comments and other sections — same
    approach as update_group_serving. Only the [serving.model_overrides."<model>"]
    section is inserted/removed; everything else is byte-for-byte untouched.
    """
    gspec = cfg.groups.get(group_name)
    if not gspec or not gspec.toml_path:
        raise ValueError(f"group {group_name} not found")
    path = Path(gspec.toml_path)
    text = path.read_text()

    # Quote the model name for the TOML section header (handles dots, dashes)
    quoted_model = json.dumps(model_name)
    section_header = f'[serving.model_overrides.{quoted_model}]'

    # Remove any existing override section for this model
    # Match from the section header to the next section header or EOF
    pattern = re.compile(
        r'(?ms)^\[serving\.model_overrides\.' + re.escape(quoted_model) + r'\]\s*?\n.*?(?=^\[|\Z)'
    )
    text = pattern.sub('', text)

    if overrides:
        # Build the new section
        lines = [section_header]
        for k, v in overrides.items():
            lines.append(f"{k} = {_toml_lit(v)}")
        section_text = "\n".join(lines) + "\n"

        # Find where to insert: after the [serving] section, or at EOF
        # First try to find [serving.model_overrides] parent sections
        # and insert after the last one. Otherwise insert after [serving].
        # If no [serving] section at all, append at end.
        serving_match = re.search(r'(?ms)^\[serving\]\s*?\n.*?(?=^\[|\Z)', text)
        if serving_match:
            # Find the end of the [serving] section (and any existing model_overrides subsections)
            insert_pos = serving_match.end()
            # Look for existing model_overrides subsections after [serving]
            mo_pattern = re.compile(r'(?ms)^\[serving\.model_overrides\..*?\]\s*?\n.*?(?=^\[|\Z)')
            last_mo = None
            for m in mo_pattern.finditer(text):
                last_mo = m
            if last_mo:
                insert_pos = last_mo.end()
            # Insert the new section
            text = text[:insert_pos].rstrip('\n') + '\n\n' + section_text + text[insert_pos:]
        else:
            # No [serving] section — just append
            text = text.rstrip('\n') + '\n\n' + section_text

    # Clean up any double blank lines we might have introduced
    text = re.sub(r'\n{3,}', '\n\n', text)

    # Atomic write
    tmp = path.with_suffix('.toml.tmp')
    tmp.write_text(text)
    tmp.replace(path)

    cfg.load_groups()
    import logging
    logging.getLogger(__name__).info(
        "updated model overrides for %s/%s: %s", group_name, model_name, overrides or "cleared")


def update_group_hf_token(
    cfg: "GatewayConfig",
    group_name: str,
    token_file: str,
) -> None:
    """Set or clear the hf_token_file path in a group's [cluster] section.

    Uses regex-splice to preserve comments and other sections.
    """
    gspec = cfg.groups.get(group_name)
    if not gspec or not gspec.toml_path:
        raise ValueError(f"group {group_name} not found")
    path = Path(gspec.toml_path)
    text = path.read_text()

    line = f"hf_token_file = {json.dumps(token_file)}"

    # Try to replace existing hf_token_file line
    m = re.search(r'(?m)^hf_token_file\s*=\s*.*$', text)
    if m:
        text = text[:m.start()] + line + text[m.end():]
    else:
        # Insert as the first key under [cluster] — preserves the blank line
        # separating [cluster] from the next section (end-of-section insert
        # would eat it). If no [cluster] section exists, append a new one.
        cluster_hdr = re.search(r'(?m)^\[cluster\][^\n]*\n', text)
        if cluster_hdr:
            insert_pos = cluster_hdr.end()
            text = text[:insert_pos] + line + '\n' + text[insert_pos:]
        else:
            text = text.rstrip('\n') + '\n\n[cluster]\n' + line + '\n'

    tmp = path.with_suffix('.toml.tmp')
    tmp.write_text(text)
    tmp.replace(path)
    cfg.load_groups()


def merge_backend_args(
    cfg: "GatewayConfig",
    model_toml_path: Path,
    group: "GroupSpec | None",
    served_name: str,
) -> dict:
    """Read a model TOML's [backend_args], merge group overrides on top.

    Returns a dict suitable for writing as JSON to the args file that
    worker.pbs / the backend launcher reads. The special key "_custom_args"
    holds any free-text custom arguments from the group override.
    """
    import tomllib
    raw = tomllib.loads(model_toml_path.read_text())
    base = dict(raw.get("backend_args", {}))
    if group and served_name in group.model_overrides:
        overrides = group.model_overrides[served_name]
        custom = ""
        for k, v in overrides.items():
            if k == "custom_args":
                custom = str(v)
            else:
                base[k] = v
        if custom:
            base["_custom_args"] = custom
    return base


def _parse_walltime(spec: str) -> int:
    """Parse PBS walltime "HH:MM:SS" -> seconds. Empty/invalid -> 0."""
    if not spec:
        return 0
    parts = spec.split(":")
    try:
        if len(parts) == 3:
            h, m, s = (int(x) for x in parts)
            return h * 3600 + m * 60 + s
        if len(parts) == 2:
            m, s = (int(x) for x in parts)
            return m * 60 + s
        return int(spec)
    except ValueError:
        return 0


def load(path: str | None = None) -> GatewayConfig:
    """Load the gateway config.

    Resolution order:
      1. explicit `path` argument
      2. $LLM_GATEWAY_CONFIG
      3. ./config.toml
      4. ~/.config/llm-gateway/config.toml
    Any missing file is tolerated (defaults are used).
    """
    cfg = GatewayConfig()
    candidates = [
        path,
        os.environ.get("LLM_GATEWAY_CONFIG"),
        "./config.toml",
        str(Path.home() / ".config" / "llm-gateway" / "config.toml"),
    ]
    chosen = next((c for c in candidates if c and Path(c).exists()), None)

    if chosen:
        raw = tomllib.loads(Path(chosen).read_text())
        _apply(cfg, raw)
        log.info(f"[config] loaded {chosen}")
    else:
        log.warning("[config] no config file found; using defaults")

    # Auto-derive gateway_id if the TOML didn't set one explicitly.
    if not cfg.gateway_id:
        cfg.gateway_id = f"{socket.gethostname()}.{os.getpid()}"

    cfg.load_models()
    cfg.load_groups()
    cfg.load_token_store()
    return cfg


def _apply(cfg: GatewayConfig, raw: dict) -> None:
    """Overlay a parsed TOML dict onto cfg. Unknown keys are ignored."""
    g = raw.get("gateway", {})
    cfg.bind_host = g.get("bind_host", cfg.bind_host)
    cfg.bind_port = int(g.get("bind_port", cfg.bind_port))
    cfg.reuse_port = bool(g.get("reuse_port", cfg.reuse_port))
    cfg.graceful_shutdown_seconds = max(0, int(g.get("graceful_shutdown_seconds", cfg.graceful_shutdown_seconds)))
    cfg.handover_wait = str(g.get("handover_wait", cfg.handover_wait)).strip().lower()
    if cfg.handover_wait not in ("auto", "always", "never"):
        log.warning(f"[config] handover_wait {cfg.handover_wait!r} unknown; using auto")
        cfg.handover_wait = "auto"
    cfg.instance_status_dir = str(g.get("instance_status_dir", cfg.instance_status_dir))
    cfg.passive = bool(g.get("passive", cfg.passive))
    cfg.cold_start_max_seconds = int(g.get("cold_start_max_seconds", cfg.cold_start_max_seconds))
    cfg.audio_max_upload_mb = max(1, int(g.get("audio_max_upload_mb", cfg.audio_max_upload_mb)))
    cfg.admission_control = str(g.get("admission_control", cfg.admission_control)).strip().lower()
    if cfg.admission_control not in ("off", "warn", "enforce"):
        log.warning(f"[config] admission_control {cfg.admission_control!r} unknown; using warn")
        cfg.admission_control = "warn"
    cfg.boot_start_deadline_seconds = max(0, int(g.get("boot_start_deadline_seconds", cfg.boot_start_deadline_seconds)))
    _oo = g.get("admission_opt_out_groups", list(cfg.admission_opt_out_groups))
    if isinstance(_oo, str):
        _oo = [_oo]
    if not isinstance(_oo, list) or not all(isinstance(x, str) and x.strip() for x in _oo):
        log.warning("[config] admission_opt_out_groups must be a list of group names; ignored")
        _oo = []
    cfg.admission_opt_out_groups = tuple(sorted({x.strip() for x in _oo}))
    cfg.priority = parse_settings(raw.get("priority"))
    cfg.scheme = parse_scheme_settings(raw.get("scheme"))
    cfg.slots = parse_slot_settings(raw.get("scheme"))
    cfg.worker_auth = parse_worker_auth(raw.get("worker_auth"))
    cfg.replacement_verification = parse_verification(raw.get("replacement_verification"))
    _peers = g.get("peer_health_urls", cfg.peer_health_urls)
    cfg.peer_health_urls = [str(u).strip() for u in (_peers if isinstance(_peers, list) else [_peers]) if str(u).strip()]
    cfg.registry_cache_seconds = int(g.get("registry_cache_seconds", cfg.registry_cache_seconds))
    cfg.config_reload_seconds = int(g.get("config_reload_seconds", cfg.config_reload_seconds))
    pg = raw.get("postgres", {})
    cfg.postgres_dsn = str(pg.get("dsn", cfg.postgres_dsn) or "")
    cfg.postgres_queue_max = int(pg.get("queue_max", cfg.postgres_queue_max))
    cfg.postgres_token_reconcile = str(pg.get("token_reconcile", cfg.postgres_token_reconcile) or "observe").strip().lower()
    if cfg.postgres_token_reconcile not in ("off", "observe", "on"):
        raise ValueError('[postgres] token_reconcile must be "off", "observe" or "on"')
    cfg.postgres_token_audit_since = str(pg.get("token_audit_since", cfg.postgres_token_audit_since) or "").strip()
    cfg.registry_mode = str(pg.get("registry_mode", cfg.registry_mode)).strip().lower()
    if cfg.registry_mode not in ("off", "shadow", "enforce"):
        log.warning(f"[config] registry_mode {cfg.registry_mode!r} unknown; using shadow")
        cfg.registry_mode = "shadow"
    cfg.submit_lease_mode = str(pg.get("submit_lease_mode", cfg.submit_lease_mode)).strip().lower()
    if cfg.submit_lease_mode not in ("off", "shadow", "enforce"):
        log.warning(f"[config] submit_lease_mode {cfg.submit_lease_mode!r} unknown; using shadow")
        cfg.submit_lease_mode = "shadow"
    cfg.keepalive_interval_seconds = int(g.get("keepalive_interval_seconds", cfg.keepalive_interval_seconds))
    cfg.upstream_request_timeout = int(g.get("upstream_request_timeout", cfg.upstream_request_timeout))
    cfg.forward_port_low = int(g.get("forward_port_low", cfg.forward_port_low))
    cfg.forward_port_high = int(g.get("forward_port_high", cfg.forward_port_high))
    cfg.worker_registration_secret_file = str(g.get("worker_registration_secret_file", cfg.worker_registration_secret_file) or "")
    cfg.registration_url = str(g.get("registration_url", cfg.registration_url) or "")
    cfg.portal_sessions_db = str(g.get("portal_sessions_db", cfg.portal_sessions_db) or "")
    if "gateway_id" in g:
        cfg.gateway_id = str(g["gateway_id"])
    cfg.replacement_check_interval_seconds = int(
        g.get("replacement_check_interval_seconds", cfg.replacement_check_interval_seconds))
    cfg.replacement_lead_seconds = int(
        g.get("replacement_lead_seconds", cfg.replacement_lead_seconds))
    cfg.crash_reboot_grace_seconds = max(0, int(
        g.get("crash_reboot_grace_seconds", cfg.crash_reboot_grace_seconds)))
    cfg.crash_reboot_max_per_hour = max(0, int(
        g.get("crash_reboot_max_per_hour", cfg.crash_reboot_max_per_hour)))

    c = raw.get("cluster", {})
    cfg.cluster_user = c.get("user", cfg.cluster_user)
    cfg.cluster_host = c.get("host", cfg.cluster_host)
    cfg.cluster_ssh_port = int(c.get("ssh_port", cfg.cluster_ssh_port))
    cfg.cluster_llm_gateway_home = c.get("llm_gateway_home", cfg.cluster_llm_gateway_home)
    cfg.cluster_registry_dir = c.get("registry_dir", cfg.cluster_registry_dir)
    cfg.ssh_master_path = c.get("ssh_master_path", cfg.ssh_master_path)
    cfg.ssh_persist = c.get("ssh_persist", cfg.ssh_persist)
    cfg.ssh_config_file = os.path.expanduser(str(c.get("ssh_config_file", cfg.ssh_config_file) or "").strip())

    m = raw.get("models", {})
    if "dir" in m:
        cfg.models_dir = Path(m["dir"]).expanduser().resolve()

    grp = raw.get("groups", {})
    if "dir" in grp:
        cfg.groups_dir = Path(grp["dir"]).expanduser().resolve()

    f = raw.get("failover", {})
    cfg.failover_peer_health_url = f.get("peer_health_url", cfg.failover_peer_health_url)
    cfg.failover_promote_after_seconds = int(
        f.get("promote_after_seconds", cfg.failover_promote_after_seconds))
    cfg.failover_demote_after_seconds = int(
        f.get("demote_after_seconds", cfg.failover_demote_after_seconds))
    cfg.failover_check_interval_seconds = int(
        f.get("check_interval_seconds", cfg.failover_check_interval_seconds))
    if "default" in grp:
        cfg.default_group = str(grp["default"])
    if "allowed_queues" in grp:
        # TOML: [groups.allowed_queues.SCHEDULER_QUEUE] max_walltime = "336:00:00"
        cfg.allowed_queues = dict(grp["allowed_queues"])

    a = raw.get("auth", {})
    if "tokens" in a:
        cfg.bearer_tokens = list(a["tokens"])
    if "tokens_file" in a:
        cfg.tokens_file = Path(a["tokens_file"]).expanduser()
    cfg.allow_anonymous = bool(a.get("allow_anonymous", cfg.allow_anonymous))

    t = raw.get("tls", {})
    if "cert_file" in t:
        cfg.tls_cert_file = Path(t["cert_file"]).expanduser()
    if "key_file" in t:
        cfg.tls_key_file = Path(t["key_file"]).expanduser()

    sec = raw.get("security", {})
    if "allowlist_cidrs" in sec:
        cfg.allowlist_cidrs = list(sec["allowlist_cidrs"])
