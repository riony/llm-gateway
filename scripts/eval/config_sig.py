"""Shared model-config signature for B2 provenance.

Both sweep.py (_provenance_for, stamps results at write time) and the dashboard
(models_config, computes the live `current_toml_sha` for comparison) must hash
the SAME thing, or every result reads as superseded. Keeping the hash here in
one place removes that drift risk entirely.

Deliberately hashes only the SEMANTIC config, not the raw file bytes: these
TOMLs are majority prose (verified-recipe writeups, blocked-paths lists,
rationales — deepseek-v4-pro.toml carries the whole CUDA-graph doc fix). A
comment-only edit must NOT flip the sha, or it would mark the entire corpus
'superseded' and the badge becomes a constant again (the 167/167 failure).
Hashing raw bytes has exactly that bug; this does not.

The signature folds in exactly the fields that change a result's meaning:
  - backend_args (incl. custom_args -> the --disable-cuda-graph removal shows up)
  - the SIF container (home then generic)
  - the model dtype
  - the GPU count (nodes x gpus_per_node)
  - min_version
"""
import hashlib
import json
import tomllib
from pathlib import Path


def _signature_from_cfg(cfg: dict) -> str:
    md = cfg.get("model", {})
    ba = cfg.get("backend_args", {})
    be = cfg.get("backend", {})
    pb = cfg.get("pbs", {})
    gpus = (pb.get("nodes", 1) or 1) * (pb.get("gpus_per_node", 1) or 1)
    sig = json.dumps({
        "backend_args": ba,
        "container": be.get("container_home") or be.get("container")
                     or ba.get("container_home") or ba.get("container"),
        "dtype": md.get("dtype"),
        "gpus": gpus,
        "min_version": be.get("min_version"),
    }, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(sig.encode()).hexdigest()[:12]


def signature_from_dict(cfg: dict) -> str | None:
    """Semantic sha[:12] from an already-parsed TOML dict (avoids re-reading
    the file). None if cfg is not a dict."""
    try:
        return _signature_from_cfg(cfg)
    except Exception:
        return None


def config_signature(toml_path) -> str | None:
    """Semantic sha[:12] of a model TOML's serving config, or None if unreadable.

    None means "can't compare" — callers must treat that as NOT superseded
    (never flag a result we cannot prove is from a different config).
    """
    try:
        cfg = tomllib.loads(Path(toml_path).read_text())
    except Exception:
        return None
    return _signature_from_cfg(cfg)