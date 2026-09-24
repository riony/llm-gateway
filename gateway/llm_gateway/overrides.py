"""D16 (v0.3.25): validation for API-submitted per-group backend overrides.

`PUT /v1/admin/models/{model}/overrides` used to pass every key straight into
the group TOML and accepted any flag in `custom_args` (a regex only kept shell
metacharacters out). Nothing on the cluster consumes the written args JSON yet
(worker.pbs never reads state/workers/args/*.json), so the flags were inert at
the node — but D14 launch profiles will make them live, and a path-taking flag
(`--chat-template /home/x/y.jinja`, `--model-path ...`) would then run as the
gateway account on a compute node. This module is the single gate:

* keys: allowlist = the [backend_args] keys worker.pbs actually reads, typed;
  `sglang_env` (arbitrary env into the container) is never settable by API;
* numbers: clamped to ceilings derived from the model's own TOML — a group may
  shrink a worker (fewer GPUs, less context, lower memory fraction) but never
  grow it past what the catalogue entry measured;
* custom_args: shlex-tokenised; flag names must be plain `--kebab-case`, must
  not be identity/placement/path flags, and no token may contain a path.

The loader is deliberately untouched: hand-written overrides in existing group
TOMLs (course-101) keep loading exactly as before. Only the API path is gated.
"""
from __future__ import annotations

import re
import shlex
import tomllib
from pathlib import Path


class OverrideError(ValueError):
    """Rejected override payload; message is safe to return to the caller."""


# key -> (type, low, high). Strings use _STR_RE. Bools accept only bools.
_INT, _FLOAT, _BOOL, _STR = "int", "float", "bool", "str"
ALLOWED_KEYS: dict[str, tuple[str, float | None, float | None]] = {
    "tensor_parallel_size":     (_INT, 1, None),      # high = model GPUs
    "pipeline_parallel_size":   (_INT, 1, None),      # high = model nodes
    "max_model_len":            (_INT, 1024, None),   # high = model TOML value
    "gpu_memory_utilization":   (_FLOAT, 0.05, 0.95),
    "tool_call_parser":         (_STR, None, None),
    "reasoning_parser":         (_STR, None, None),
    "enable_auto_tool_choice":  (_BOOL, None, None),
    "enable_thinking_default":  (_BOOL, None, None),
    "reasoning_effort_default": (_STR, None, None),
    "temperature_default":      (_FLOAT, 0.0, 2.0),
    "top_p_default":            (_FLOAT, 0.0, 1.0),
    "enable_hicache":           (_BOOL, None, None),
    "hicache_ratio":            (_FLOAT, 1.0, 32.0),
    "hicache_io_backend":       (_STR, None, None),
    "kv_cache_dtype":           (_STR, None, None),
    "attention_backend":        (_STR, None, None),
    "enable_prefix_caching":    (_BOOL, None, None),
    "enable_chunked_prefill":   (_BOOL, None, None),
    "max_num_seqs":             (_INT, 1, 4096),
    "max_running_requests":     (_INT, 1, 4096),
    "enable_kv_offload":        (_BOOL, None, None),
    "kv_offload_size_gb":       (_INT, 0, 1024),
    "enable_metrics":           (_BOOL, None, None),
    "enable_multimodal":        (_BOOL, None, None),
}
NEVER_BY_API = {"sglang_env", "trust_remote_code"}
_STR_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")

# custom_args ---------------------------------------------------------------
MAX_CUSTOM_ARGS_CHARS = 512
MAX_CUSTOM_ARGS_TOKENS = 32
_FLAG_RE = re.compile(r"^--[a-z0-9][a-z0-9-]*$")
_VALUE_RE = re.compile(r"^[A-Za-z0-9_.,:\[\]+-]{1,64}$")
DENY_FLAGS = frozenset({
    # identity / weights / templates (path-taking or model-changing)
    "--model", "--model-path", "--tokenizer", "--tokenizer-path", "--revision",
    "--tokenizer-revision", "--chat-template", "--completion-template",
    "--download-dir", "--lora-paths", "--lora-modules", "--hf-overrides",
    "--override-generation-config", "--load-format", "--quantization-config",
    "--speculative-draft-model-path", "--speculative-draft-model",
    # placement / network / auth / multi-node (owned by worker.pbs)
    "--host", "--port", "--api-key", "--served-model-name", "--nnodes",
    "--node-rank", "--dist-init-addr", "--dist-timeout", "--base-gpu-id",
    "--tp", "--tp-size", "--tensor-parallel-size", "--pp", "--pp-size",
    "--pipeline-parallel-size", "--dp", "--dp-size", "--data-parallel-size",
    # trust / code execution / logging destinations
    "--trust-remote-code", "--log-file", "--log-dir", "--enable-custom-logit-processor",
    "--tool-server", "--mcp-server",
})
DENY_FLAG_SUFFIXES = ("-path", "-paths", "-dir", "-file", "-template", "-templates", "-script")


def _model_ceilings(model_toml_path: Path | str | None) -> dict[str, int]:
    """Ceilings from the catalogue entry: GPUs, nodes, measured max_model_len."""
    out: dict[str, int] = {}
    if not model_toml_path:
        return out
    try:
        raw = tomllib.loads(Path(model_toml_path).read_text())
    except Exception:
        return out
    pbs = raw.get("pbs", {}) or {}
    ba = raw.get("backend_args", {}) or {}
    nodes = int(pbs.get("nodes", 1) or 1)
    gpn = int(pbs.get("gpus_per_node", 1) or 1)
    out["gpus"] = max(1, nodes * gpn)
    out["nodes"] = max(1, nodes)
    try:
        mml = int(ba.get("max_model_len", 0) or 0)
    except (TypeError, ValueError):
        mml = 0
    if mml > 0:
        out["max_model_len"] = mml
    return out


def validate_custom_args(text: str) -> str:
    """Return the normalised custom_args string or raise OverrideError."""
    text = str(text).strip()
    if not text:
        return ""
    if len(text) > MAX_CUSTOM_ARGS_CHARS:
        raise OverrideError(f"custom_args longer than {MAX_CUSTOM_ARGS_CHARS} characters")
    if any(c in text for c in ";&|`$(){}<>!\n\r\\"):
        raise OverrideError("custom_args contains shell metacharacters")
    try:
        toks = shlex.split(text)
    except ValueError as e:
        raise OverrideError(f"custom_args does not tokenise: {e}")
    if len(toks) > MAX_CUSTOM_ARGS_TOKENS:
        raise OverrideError(f"custom_args has more than {MAX_CUSTOM_ARGS_TOKENS} tokens")
    if not toks or not toks[0].startswith("--"):
        raise OverrideError("custom_args must start with a --flag")
    for tok in toks:
        if "/" in tok or tok.startswith("~") or tok.startswith("."):
            raise OverrideError(f"custom_args token {tok!r} looks like a path; paths are not allowed")
        if tok.startswith("-"):
            name, _, val = tok.partition("=")
            if not _FLAG_RE.match(name):
                raise OverrideError(f"custom_args flag {name!r} is not a plain --kebab-case flag")
            if name in DENY_FLAGS or name.endswith(DENY_FLAG_SUFFIXES):
                raise OverrideError(f"custom_args flag {name!r} is not settable per group "
                                    "(identity, placement, path or trust flags are owned by the catalogue)")
            if val and not _VALUE_RE.match(val):
                raise OverrideError(f"custom_args value {val!r} for {name} is not allowed")
        elif not _VALUE_RE.match(tok):
            raise OverrideError(f"custom_args value {tok!r} is not allowed")
    return " ".join(toks)


def validate_overrides(overrides: dict, model_toml_path: Path | str | None) -> tuple[dict, dict]:
    """Return (clean, clamped). `clean` is what may be written to the group TOML;
    `clamped` maps key -> (requested, applied) for values pulled to a ceiling.
    Raises OverrideError for anything that cannot be fixed by clamping."""
    if not isinstance(overrides, dict):
        raise OverrideError("overrides must be an object")
    ceil = _model_ceilings(model_toml_path)
    clean: dict = {}
    clamped: dict = {}
    for key, val in overrides.items():
        if key in NEVER_BY_API:
            raise OverrideError(f"{key} cannot be set through the API")
        if key == "custom_args":
            ca = validate_custom_args(val)
            if ca:
                clean["custom_args"] = ca
            continue
        if key not in ALLOWED_KEYS:
            raise OverrideError(f"unknown override key {key!r}; allowed: "
                                + ", ".join(sorted(ALLOWED_KEYS)) + ", custom_args")
        typ, lo, hi = ALLOWED_KEYS[key]
        if typ == _BOOL:
            if not isinstance(val, bool):
                raise OverrideError(f"{key} must be true/false")
            clean[key] = val
            continue
        if typ == _STR:
            if not isinstance(val, str) or not _STR_RE.match(val):
                raise OverrideError(f"{key} must be a short identifier (letters, digits, . _ -)")
            clean[key] = val
            continue
        # numeric
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise OverrideError(f"{key} must be a number")
        num = int(val) if typ == _INT else float(val)
        if typ == _INT and isinstance(val, float) and val != num:
            raise OverrideError(f"{key} must be an integer")
        # model-derived ceilings
        if key == "tensor_parallel_size" and "gpus" in ceil:
            hi = ceil["gpus"]
        elif key == "pipeline_parallel_size" and "nodes" in ceil:
            hi = ceil["nodes"]
        elif key == "max_model_len" and "max_model_len" in ceil:
            hi = ceil["max_model_len"]
        applied = num
        if lo is not None and applied < lo:
            applied = type(num)(lo)
        if hi is not None and applied > hi:
            applied = type(num)(hi)
        if applied != num:
            clamped[key] = {"requested": num, "applied": applied}
        clean[key] = applied
    return clean, clamped
