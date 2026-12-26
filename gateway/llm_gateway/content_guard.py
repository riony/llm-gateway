"""Phase B slice B3: content no-persistence configuration guard (docs/B3_CONTENT_GUARDS.md).

A model reachable by free-scheme accounts must not be launched with options that write
request or response content, token ids, or KV / GPU memory to disk or off the host: request
or output logging, crash / tensor / GPU core dumps, persistent or remote KV storage, KV event
publishing, trace export. The option names are the ones measured in the deployed images
(SGLang 0.5.18 and qwen38, vLLM 0.31; B3 doc section 2).

What is checked is what the LAUNCHER builds for every provider group whose workers scheme
accounts use (`shares_workers_with` of the scheme group), from that provider's launch TOML
(its `toml_overrides` entry, else the model TOML):

  * read the way pbs/worker.pbs reads it (its awk `toml_section_get`, reproduced in
    `launcher_get`), and also with tomllib merged with the provider's `model_overrides` (not
    live on the node today, checked so they never become a bypass); the union is judged and
    a disagreement between the two readers is itself refused;
  * `custom_args` split as bash splits the unquoted `${CUSTOM_ARGS}` (whitespace, quotes are
    literal); every `--flag` is matched as the engines' parsers would match it: `_` = `-`,
    `--a=b`, vLLM's `--a.key`, and any abbreviation of a guarded flag (argparse prefix
    matching); `--config` (a YAML of further options) is refused; any appearance of a guarded
    flag counts as on (vLLM's parser turns `--enable-log-requests false` into true);
  * `sglang_env` split as worker.pbs splits it (commas, also inside one array element; one
    surrounding quote stripped). Those pairs are exported in the launcher's own shell, so they
    can set launcher variables (CUSTOM_ARGS, MOE_BACKEND, APPTAINERENV_*, ...) as well as engine
    environment: for a scheme-open model only REVIEWED names with a value pattern are allowed
    (SCHEME_ENV_ALLOWED); every other name refuses the model until it is reviewed.

Never refuses a configuration and never touches legacy tenants or course-101: an unsafe model is
listed in `GatewayConfig.scheme_content_violations` and only free-scheme requests to it are
refused (main._handle). Recomputed at every load, at hot reload, and whenever a launch file the
guard read changes (config.reload_if_changed). It is a guard on configuration only: compute-node
swap and crash dumps stay disclosed (AUP), and running workers keep the options they were
launched with.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

log = logging.getLogger("llm_gateway.content_guard")

# flag -> why it persists or exports content (SGLang and vLLM spellings, canonical form)
UNSAFE_FLAGS = {
    # SGLang 0.5.18 / qwen38 ServerArgs
    "--log-requests": "request logging",
    "--log-requests-target": "request logging to a target",
    "--crash-dump-folder": "crash dump of requests",
    "--debug-tensor-dump-output-folder": "tensor dump",
    "--debug-tensor-dump-input-file": "tensor dump",
    "--msprobe-dump-config": "tensor dump",
    "--hicache-storage-backend": "persistent / remote KV storage (HiCache L3)",
    "--hicache-storage-backend-extra-config": "persistent / remote KV storage (HiCache L3)",
    "--enable-lmcache": "LMCache KV storage (may persist to disk)",
    "--lmcache-config-file": "LMCache KV storage (may persist to disk)",
    "--enable-flexkv": "FlexKV KV storage (SSD)",
    "--flexkv-config-file": "FlexKV KV storage (SSD)",
    "--enable-trace": "trace export off the host",
    "--spec-trace-dir": "speculative-decoding trace dump",
    "--disaggregation-transfer-backend": "KV transfer to another host",
    # both engines
    "--otlp-traces-endpoint": "trace export off the host",
    "--kv-events-config": "KV cache events (token ids) published off the process",
    # vLLM 0.31
    "--enable-log-requests": "request logging",
    "--enable-log-outputs": "output logging",
    "--collect-detailed-traces": "trace export off the host",
    "--enable-trace-replay": "trace recording",
    "--middleware": "arbitrary ASGI middleware (can log request and response bodies)",
    "--config": "options loaded from a file the guard does not read",
}
# A flag whose VALUE decides: flag -> (value is unsafe?, why).
_DEBUG = {"debug", "trace"}
VALUE_FLAGS = {
    "--log-level": (lambda v: v.strip().lower() in _DEBUG, "debug logging can include request content"),
    "--log-level-http": (lambda v: v.strip().lower() in _DEBUG, "debug logging can include request content"),
    "--kv-offloading-backend": (lambda v: v.strip().lower() != "native", "KV offload outside host memory"),
    "--disaggregation-mode": (lambda v: v.strip().lower() != "null", "KV transfer to another host"),
}
# vLLM --kv-transfer-config: only connectors that keep KV in host memory, with reviewed keys.
CPU_KV_CONNECTORS = {"OffloadingConnector", "SimpleCPUOffloadConnector"}
KV_TRANSFER_KEYS = {"kv_connector", "kv_role", "kv_connector_extra_config"}
KV_EXTRA_KEYS = {"num_cpu_blocks", "cpu_bytes_to_use", "block_size", "spec_name"}
KV_SPECS = {"CPUOffloadingSpec"}
GUARDED = set(UNSAFE_FLAGS) | set(VALUE_FLAGS) | {"--kv-transfer-config"}

# sglang_env names allowed on a scheme-open model, with the value each may take. Reviewed: the
# name is neither a launcher variable nor an engine switch that logs, dumps or exports.
SCHEME_ENV_ALLOWED = {
    "READY_TIMEOUT_S": re.compile(r"^[0-9]{1,6}$"),        # worker.pbs boot ceiling
}
# Names refused with a specific reason (anything not allowed is refused anyway).
UNSAFE_ENV = {
    "SGLANG_CUDA_COREDUMP": "GPU core dump (GPU memory holds the KV cache)",
    "SGLANG_CUDA_COREDUMP_DIR": "GPU core dump (GPU memory holds the KV cache)",
    "SGLANG_CUDA_COREDUMP_BEFORE_CRASH": "GPU core dump (GPU memory holds the KV cache)",
    "SGLANG_DSPARK_DEBUG_DUMP": "speculative-decoding debug dump",
    "SGLANG_LOG_REQUEST_HEADERS": "request header logging",
    "VLLM_DEBUG_DUMP_PATH": "debug dump",
    "VLLM_TRACE_FUNCTION": "function tracing (arguments)",
    "VLLM_DEBUG_LOG_API_SERVER_RESPONSE": "response body logging",
    "VLLM_LOGGING_LEVEL": "engine log level (debug can include request content)",
    "VLLM_LOGGING_CONFIG_PATH": "log handlers from a file",
    "CUDA_ENABLE_COREDUMP_ON_EXCEPTION": "GPU core dump (GPU memory holds the KV cache)",
    "CUSTOM_ARGS": "replaces the launch's custom_args",
}
UNSAFE_ENV_PREFIXES = (("LMCACHE_", "LMCache configuration (disk or remote tiers)"),
                       ("APPTAINERENV_", "container environment"), ("SINGULARITYENV_", "container environment"))
_FALSY = {"", "0", "false", "no", "off", "none"}
_GLOB = re.compile(r"[*?\[]")


def _truthy(v) -> bool:
    if isinstance(v, bool):
        return v
    return v is not None and str(v).strip().lower() not in _FALSY


# ------------------------------------------------------------------ the launcher's reader
def launcher_get(text: str, section: str, key: str) -> str | None:
    """pbs/worker.pbs `toml_section_get` reproduced: the first line in `section` whose first
    whitespace field is `key`; a value starting with `"` runs to the next `"` (no TOML
    unescaping), else to a `#`, trimmed. The section ends only at a line `[<letter>`; a
    header awk does not recognise (`[ x ]`, `[[x]]`, `["x"]`) keeps it open. None = absent."""
    start = re.compile(r"^[ \t\r\n\f\v]*\[" + section + r"\]")
    other = re.compile(r"^[ \t\r\n\f\v]*\[[a-zA-Z]")
    field = re.compile(r"^[ \t\r\n\f\v]*" + key + r"[ \t\r\n\f\v]*$")
    in_s = False
    for line in text.split("\n"):
        if start.search(line):
            in_s = True
            continue
        if other.search(line):
            in_s = False
        fields = line.split()
        if in_s and fields and field.search(fields[0]):
            v = re.sub(r"^[^=]*=[ \t\r\n\f\v]*", "", line, count=1)
            if v.startswith('"'):
                v = v[1:]
                v = v.split('"', 1)[0]
            else:
                v = v.split("#", 1)[0].strip(" \t\r\n\f\v")
            return v
    return None


def launcher_env_pairs(raw: str | None) -> list[str]:
    """worker.pbs's sglang_env parsing: drop one leading `[` and one trailing `]`, split on
    commas, trim spaces, drop one leading and one trailing `"`; empty pieces skipped."""
    if not raw:
        return []
    raw = raw[1:] if raw.startswith("[") else raw
    raw = raw[:-1] if raw.endswith("]") else raw
    out = []
    for piece in raw.split(","):
        p = piece.strip(" ")
        p = p[1:] if p.startswith('"') else p
        p = p[:-1] if p.endswith('"') else p
        if p:
            out.append(p)
    return out


# ------------------------------------------------------------------ rules
def _canon(word: str) -> tuple[str, str | None, str]:
    """(--canonical-flag, inline value, dotted subkey) of a `--flag[.key][=value]` word."""
    name, eq, val = word.partition("=")
    base, _dot, sub = name.partition(".")
    return "--" + base[2:].replace("_", "-"), (val if eq else None), sub


def _kv_transfer_reason(value: str | None, sub: str) -> str | None:
    if sub:
        return f"--kv-transfer-config.{sub}: KV transfer settings the guard cannot vouch for"
    try:
        cfg = json.loads(value or "")
        conn = cfg.get("kv_connector")
        extra = cfg.get("kv_connector_extra_config") or {}
        ok = (conn in CPU_KV_CONNECTORS and set(cfg) <= KV_TRANSFER_KEYS and isinstance(extra, dict)
              and set(extra) <= KV_EXTRA_KEYS and extra.get("spec_name", "CPUOffloadingSpec") in KV_SPECS)
    except (ValueError, AttributeError, TypeError):
        conn, ok = None, False
    return None if ok else f"--kv-transfer-config ({conn or 'unparsed'}): KV transfer / storage outside host memory"


def _flag_reason(word: str, nxt: str | None) -> str | None:
    """Why this `--flag` word (with the next word as its possible value) is unsafe."""
    flag, inline, sub = _canon(word)
    value = inline if inline is not None else (nxt if nxt is not None and not nxt.startswith("-") else None)
    if flag in UNSAFE_FLAGS:
        return f"{word}: {UNSAFE_FLAGS[flag]}"
    if flag in VALUE_FLAGS:
        bad, why = VALUE_FLAGS[flag]
        if sub:
            return f"{word}: {why}"
        return f"{word} {value}: {why}" if value is not None and bad(value) else None
    if flag == "--kv-transfer-config":
        return _kv_transfer_reason(value, sub)
    hits = sorted(g for g in GUARDED if g.startswith(flag) and len(flag) > 2)
    if hits:                                   # argparse accepts a unique prefix as the option
        return f"{word}: abbreviation of {', '.join(hits)}"
    return None


def check_words(words: list[str]) -> list[str]:
    """Reasons for argv words as the engine receives them."""
    out = []
    for i, w in enumerate(words):
        if _GLOB.search(w):
            out.append(f"custom_args word {w!r}: shell pathname expansion")
        if w.startswith("--"):
            why = _flag_reason(w, words[i + 1] if i + 1 < len(words) else None)
            if why:
                out.append(why)
    return out


def check_env(pairs: list[str]) -> list[str]:
    """Reasons for sglang_env pairs on a scheme-open model (allowlist)."""
    out = []
    for p in pairs:
        name, eq, value = p.partition("=")
        name = name.strip()
        allowed = SCHEME_ENV_ALLOWED.get(name)
        if eq and allowed is not None and allowed.match(value):
            continue
        if not eq:
            why = "exports a variable of the launching shell"
        elif name in UNSAFE_ENV:
            why = UNSAFE_ENV[name]
        else:
            why = next((w for pre, w in UNSAFE_ENV_PREFIXES if name.startswith(pre)),
                       "not a reviewed sglang_env name for scheme-open models"
                       if allowed is None else "value outside the reviewed pattern")
        out.append(f"sglang_env {name}: {why}")
    return out


def check_launch(args: dict) -> list[str]:
    """Why this merged [backend_args] (tomllib view) would persist content (empty = safe)."""
    reasons: list[str] = []
    for key in ("custom_args", "_custom_args"):
        reasons += check_words(str(args.get(key) or "").split())
    for key, value in args.items():
        if key in ("custom_args", "_custom_args", "sglang_env"):
            continue
        flag = "--" + str(key).replace("_", "-")
        if flag in UNSAFE_FLAGS:
            if _truthy(value):                 # a named key the launcher would turn into the flag
                reasons.append(f"{key}: {UNSAFE_FLAGS[flag]}")
            continue
        why = _flag_reason(flag, None if value is None or isinstance(value, bool) else str(value))
        if why and (flag in VALUE_FLAGS or flag == "--kv-transfer-config"):
            reasons.append(why.replace(flag, key, 1))
    raw = args.get("sglang_env")
    items = raw if isinstance(raw, list) else ([raw] if raw else [])
    reasons += check_env([p for item in items for p in launcher_env_pairs(str(item))])
    return sorted(set(reasons))


def check_launch_file(text: str, merged: dict) -> list[str]:
    """check_launch on the tomllib view, plus the launcher's own reading of the same file, plus
    a refusal when the two readers disagree on what reaches the engine."""
    reasons = check_launch(merged)
    custom = launcher_get(text, "backend_args", "custom_args")
    env_raw = launcher_get(text, "backend_args", "sglang_env")
    reasons += check_words((custom or "").split())
    reasons += check_env(launcher_env_pairs(env_raw))
    import tomllib
    own = tomllib.loads(text).get("backend_args") or {}      # this file alone (no group overrides)
    if (custom or "").split() != str(own.get("custom_args") or "").split():
        reasons.append("custom_args: the launcher reads a different value than the TOML says")
    raw = own.get("sglang_env")
    toml_env = [p for item in (raw if isinstance(raw, list) else ([raw] if raw else []))
                for p in launcher_env_pairs(str(item))]
    if launcher_env_pairs(env_raw) != toml_env:
        reasons.append("sglang_env: the launcher reads a different value than the TOML says")
    return sorted(set(reasons))


# ------------------------------------------------------------------ the scheme's providers
def _providers(cfg, served: str) -> list:
    """Groups whose workers scheme accounts use for `served`: the scheme group's consented
    sharing partners (and itself) that list the model as bootable."""
    scheme_group = getattr(getattr(cfg, "scheme", None), "group", "") or ""
    reach = cfg.shared_worker_groups(scheme_group) if scheme_group else set()
    return [g for name, g in sorted(cfg.groups.items()) if name in reach and served in (g.models or ())]


def launch_files(cfg, served: str, spec) -> list:
    """(provider group or None, launch TOML path) for every launch the scheme can reach."""
    return [(g, Path(g.toml_overrides[served]) if served in (g.toml_overrides or {}) else spec.toml_path)
            for g in _providers(cfg, served)] or [(None, spec.toml_path)]


def violations(cfg) -> dict:
    """served name -> reasons, for every model that opens routes to the scheme
    (`scheme_routes`). A launch TOML that cannot be read is a violation (fail closed)."""
    from .config import merge_backend_args
    out: dict = {}
    for served, spec in sorted(cfg.models.items()):
        if not getattr(spec, "scheme_routes", ()):
            continue
        reasons: list[str] = []
        for g, toml in launch_files(cfg, served, spec):
            label = g.name if g is not None else "model TOML"
            try:
                text = Path(toml).read_text()
                merged = merge_backend_args(cfg, toml, g, served)
            except Exception as e:
                reasons.append(f"{label}: launch TOML {toml} unreadable ({type(e).__name__})")
                continue
            reasons += [f"{label}: {r}" for r in check_launch_file(text, merged)]
        if reasons:
            out[served] = sorted(set(reasons))
    return out


def fingerprint(cfg) -> tuple:
    """(path, mtime_ns, size, inode) of every launch file the guard reads, so a change to one
    outside the models/ and groups/ directories (a toml_overrides file) is seen at reload."""
    out = []
    for served, spec in sorted(cfg.models.items()):
        if not getattr(spec, "scheme_routes", ()):
            continue
        for _g, toml in launch_files(cfg, served, spec):
            try:
                st = Path(toml).stat()
                out.append((str(toml), st.st_mtime_ns, st.st_size, st.st_ino))
            except OSError:
                out.append((str(toml), -1, -1, -1))
    return tuple(sorted(set(out)))
