#!/usr/bin/env python3
"""
terminal_bench.py — Terminal-Bench 2.1 runner for the llm-gateway fleet.

Maps a served model to `tb run` (terminal-bench 0.2.18), pointing the default
`openai` provider at our gateway. Uses the `terminus` agent (Terminal-Bench's
minimal reference: LLM + terminal, no scaffolding) so the score reflects the
model + deployment, not a harness.

Card-matching note (DeepSeek V4 Pro 0813 / Qwen3.8-Max): the cards evaluate
with Claude Code (avg@10, 5h timeout, max_tokens=131072). Terminal-Bench
ships `claude-code`, `codex`, `mini-swe-agent`, `opencode` agents too — pass
`--agent claude-code` and `--n-attempts 10` to match the vendor harness.

Usage:
  python3 terminal_bench.py --model deepseek-v4-pro --n-tasks 20
  python3 terminal_bench.py --model qwen3.8-2.4t-a95b-fp8 --agent terminus --n-attempts 1
  python3 terminal_bench.py --list-tasks
"""
import argparse, os, re, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
TB = "<workstation-home>/.local/bin/tb"
DEFAULT_GATEWAY = "https://<gateway-host>:8443/v1"


def resolve_token() -> str:
    """Live scoped token from config (never inline)."""
    cfg = Path.home() / ".config" / "llm-gateway" / "client.yaml"
    m = re.search(r"lgw_[A-Za-z0-9_-]+", cfg.read_text())
    if not m:
        m2 = Path("~/.config/llm-gateway/client_token")
        if m2.exists():
            return m2.read_text().strip()
    return m.group(0) if m else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="served model name")
    ap.add_argument("--dataset", default="terminal-bench-core",
                    help="dataset (default terminal-bench-core)")
    ap.add_argument("--dataset-path", default=None,
                    help="local dataset dir (avoids registry git-clone). "
                         "e.g. /tmp/terminal-bench-ds (points at ./tasks)")
    ap.add_argument("--dataset-config", default="/tmp/dataset-config.yaml",
                    help="dataset config file with path+task_ids "
                         "(mutually exclusive with --task-id/--n-tasks)")
    ap.add_argument("--agent", default="terminus-2",
                    help="agent harness (terminus-2|terminus|claude-code|codex|mini-swe-agent|opencode|qwen-coder)")
    ap.add_argument("--agent-kwarg", action="append", default=[],
                    help="extra agent kwarg key=value (e.g. base_url=..., api_key=...)")
    ap.add_argument("--n-tasks", type=int, default=None)
    ap.add_argument("--n-attempts", type=int, default=1)
    ap.add_argument("--n-concurrent", type=int, default=2)
    ap.add_argument("--task-id", action="append", default=None)
    ap.add_argument("--gateway", default=os.environ.get("LLM_GATEWAY_URL", DEFAULT_GATEWAY))
    ap.add_argument("--timeout-multiplier", type=float, default=2.0)
    ap.add_argument("--output-path", default=str(REPO / "docs" / "benchmarks" / "terminal-bench"))
    ap.add_argument("--dry-run", action="store_true", help="print command, don't run")
    a = ap.parse_args()

    tok = resolve_token()
    if not tok:
        print("ERROR: no gateway token found", file=sys.stderr)
        return 2

    # Terminal-Bench openai provider reads OPENAI_API_KEY + base URL config.
    # Point the default openai provider at our gateway via env.
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)  # agent environment contamination
    env["OPENAI_API_KEY"] = tok
    env["OPENAI_BASE_URL"] = a.gateway.rstrip("/") + "/chat/completions"
    env["OPENAI_API_BASE"] = a.gateway.rstrip("/")
    # qwen-code reads OPENAI_MODEL + OPENAI_BASE_URL (NOT --model prefix); its
    # own agent code overrides OPENAI_BASE_URL to dashscope if not present, so
    # set both explicitly to our gateway + bare served name.
    env["OPENAI_MODEL"] = a.model

    # Model string per agent. The `tb --model` value is passed VERBATIM to the
    # agent's __init__ and each agent splits/prefixes differently:
    #   - qwen-code: reads OPENAI_MODEL env, ignores --model → bare name is fine
    #   - terminus/claude-code/mini-swe-agent: split("provider/name") → need the
    #     correct provider prefix. `openai/` is correct for terminus (LiteLLM),
    #     `anthropic/` for claude-code.
    provider_prefix = "openai/"
    if a.agent == "claude-code":
        provider_prefix = "anthropic/"
    elif a.agent == "qwen-coder":
        provider_prefix = ""   # qwen-coder reads OPENAI_MODEL env, ignores --model
    model_str = f"{provider_prefix}{a.model}"

    cmd = [TB, "run",
           "--agent", a.agent,
           "--model", model_str,
           "--n-attempts", str(a.n_attempts),
           "--n-concurrent", str(a.n_concurrent),
           "--global-timeout-multiplier", str(a.timeout_multiplier),
           "--output-path", a.output_path]
    # qwen-code agent kwargs (api_key/base_url) so its CLI hits our gateway.
    for kv in a.agent_kwarg:
        cmd += ["--agent-kwarg", kv]
    if a.agent == "qwen-coder":
        cmd += ["--agent-kwarg", f"base_url={env['OPENAI_API_BASE']}",
                "--agent-kwarg", f"api_key={tok}"]
    # terminus-2 (and terminus) wrap LiteLLM and need api_base pointed at our
    # gateway, else litellm.completion(api_base=None) hits the public endpoints
    # and throws NotFoundError on an unknown model id (verified 2026-08-20).
    if a.agent in ("terminus-2", "terminus"):
        cmd += ["--agent-kwarg", f"api_base={env['OPENAI_API_BASE']}"]
    if a.dataset_config:
        # dataset-config carries path+task_ids; mutually exclusive with task-id/n-tasks
        cmd += ["--dataset-config", a.dataset_config]
    elif a.dataset_path:
        cmd += ["--dataset-path", a.dataset_path]
    else:
        cmd += ["--dataset", a.dataset]
    # --task-id/--n-tasks only valid WITHOUT --dataset-config
    if not a.dataset_config:
        if a.n_tasks:
            cmd += ["--n-tasks", str(a.n_tasks)]
        if a.task_id:
            for t in a.task_id:
                cmd += ["--task-id", t]

    print("=== Terminal-Bench config ===")
    print(f"  model   : {model_str}")
    print(f"  agent   : {a.agent}")
    print(f"  dataset : {a.dataset}")
    print(f"  gateway : {a.gateway}")
    print(f"  attempts: {a.n_attempts}  concurrent: {a.n_concurrent}")
    print(f"  output  : {a.output_path}")
    # Redact the token in any echoed command (never log plaintext credentials).
    cmd_display = " ".join(c.replace(tok, "***") for c in cmd)
    print(f"  command : {cmd_display}")

    if a.dry_run:
        print("\n[dry-run] not executing")
        return 0

    os.makedirs(a.output_path, exist_ok=True)
    print("\n=== running Terminal-Bench ===\n")
    rc = subprocess.run(cmd, env=env).returncode
    print(f"\n=== Terminal-Bench exit {rc} ===")
    return rc


if __name__ == "__main__":
    sys.exit(main())