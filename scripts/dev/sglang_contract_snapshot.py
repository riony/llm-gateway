#!/usr/bin/env python3
"""Snapshot the parts of an SGLang release that our launch path and gateway depend on.

    python3 -I scripts/dev/sglang_contract_snapshot.py <sglang package dir> <output dir>

<sglang package dir> is the `sglang` Python package taken out of a container image, for
example with a read-only `unsquashfs -o <offset> -d <dir> <sif> sgl-workspace/sglang/python/sglang`
(the image is never run). The script only PARSES the source (ast/json, no import), so it needs
neither torch nor a GPU. It writes:

  options.txt          every CLI option `sglang serve` / `python3 -m sglang.launch_server`
                       accepts (ServerArgs fields, their aliases, literal add_argument calls)
  auth_levels.json     the route -> auth level table the HTTP server enforces (copied as is)
  removed_flags.txt    options that stop startup with a "removed" message
  removed_envs.txt     environment variables that stop startup when set
  removed_choices.json choice values that stop startup (field -> {value: replacement})
  tool_call_parsers.txt / reasoning_parsers.txt   the registered parser names
  env_registry.txt     every environment variable the release registers (envs.*)
  metrics.txt          every "sglang:*" Prometheus metric name the source declares
  version.txt          the package version

gateway/tests/test_sglang_contract.py checks our launch argv, the env we export and the
worker routes the gateway calls against these files. Regenerate them for a new image and
review the diff; never hand-edit them.
"""
import ast
import json
import re
import sys
from pathlib import Path


def _lit(node):
    return node.value if isinstance(node, ast.Constant) else None


def _parse(path: Path):
    try:
        return ast.parse(path.read_text())
    except (OSError, SyntaxError, ValueError):
        return None


def options(pkg: Path) -> set:
    files = [pkg / "srt/server_args.py"] + sorted((pkg / "srt/arg_groups").rglob("*.py"))
    out = set()
    for f in files:
        tree = _parse(f)
        if tree is None:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                ann = node.annotation
                if not (isinstance(ann, ast.Subscript) and getattr(ann.value, "id", None) in ("A", "Annotated")):
                    continue
                elts = ann.slice.elts if isinstance(ann.slice, ast.Tuple) else [ann.slice]
                meta = elts[1] if len(elts) > 1 else None
                cli = "--" + node.target.id.replace("_", "-")
                aliases, no_cli = [], False
                if isinstance(meta, ast.Call):
                    for kw in meta.keywords:
                        if kw.arg == "cli_name" and isinstance(_lit(kw.value), str):
                            cli = _lit(kw.value)
                        elif kw.arg == "aliases" and isinstance(kw.value, ast.List):
                            aliases = [_lit(e) for e in kw.value.elts if isinstance(_lit(e), str)]
                        elif kw.arg == "no_cli":
                            no_cli = bool(_lit(kw.value))
                elif not (isinstance(meta, ast.Constant) and isinstance(meta.value, str)):
                    continue                          # not a CLI field (bookkeeping)
                if not no_cli:
                    out.update([cli, *aliases])
            elif isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "add_argument":
                out.update(v for v in map(_lit, node.args) if isinstance(v, str) and v.startswith("--"))
    return out


def _module_dict(path: Path, name: str):
    """The literal value of a module-level `name = {...}` / `name: T = {...}`."""
    tree = _parse(path)
    if tree is None:
        return None
    for node in tree.body:
        target = node.targets[0] if isinstance(node, ast.Assign) and node.targets else getattr(node, "target", None)
        if isinstance(target, ast.Name) and target.id == name and getattr(node, "value", None) is not None:
            try:
                return ast.literal_eval(node.value)
            except ValueError:
                return node.value                    # caller resolves names inside it
    return None


def removed_choices(pkg: Path) -> dict:
    """REMOVED_CHOICES refers to module-level dicts by name: resolve them."""
    path = pkg / "srt/arg_groups/choices.py"
    raw = _module_dict(path, "REMOVED_CHOICES")
    if isinstance(raw, dict):
        return raw
    out = {}
    if isinstance(raw, ast.Dict):
        for k, v in zip(raw.keys, raw.values):
            key = _lit(k)
            if isinstance(v, ast.Name):
                out[key] = _module_dict(path, v.id)
            else:
                out[key] = ast.literal_eval(v)
    return out


def string_list(path: Path, name: str) -> list:
    v = _module_dict(path, name)
    return sorted(v) if isinstance(v, (list, tuple, set, frozenset)) else []


def env_registry(pkg: Path) -> list:
    tree = _parse(pkg / "srt/environ.py")
    names = set()
    for node in ast.walk(tree) if tree else ():
        if isinstance(node, ast.ClassDef) and node.name == "Envs":
            for stmt in node.body:
                if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call):
                    names.update(t.id for t in stmt.targets if isinstance(t, ast.Name))
    return sorted(names)


def metrics(pkg: Path) -> list:
    pat = re.compile(r"""name\s*=\s*["'](sglang:[A-Za-z0-9_:]+)["']""")
    found = set()
    for f in (pkg / "srt").rglob("*.py"):
        try:
            found.update(pat.findall(f.read_text()))
        except OSError:
            pass
    return sorted(found)


def version(pkg: Path) -> str:
    m = re.search(r"""__version__\s*=\s*version\s*=\s*['"]([^'"]+)""", (pkg / "_version.py").read_text())
    return m.group(1) if m else "unknown"


def main(argv):
    pkg, out = Path(argv[0]), Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    write = lambda name, lines: (out / name).write_text("".join(f"{x}\n" for x in lines))
    rf = _module_dict(pkg / "srt/server_args.py", "REMOVED_FLAGS")
    removed = set(rf) if isinstance(rf, dict) else set()
    # 1.0.0 registers each removed flag as an exact option whose action stops startup
    # (server_args.py, `for flag, replacement in REMOVED_FLAGS.items(): parser.add_argument(flag,
    # action=DeprecatedAction, ...)`), so argparse matches it exactly instead of treating it as an
    # abbreviation of a longer option (--disable-cuda-graph vs --disable-cuda-graph-padding).
    write("options.txt", sorted(options(pkg) | removed))
    levels = pkg / "srt/utils/auth_levels.json"   # 1.0.0+; older releases used decorators
    (out / "auth_levels.json").write_text(levels.read_text() if levels.exists() else "{}\n")
    write("removed_flags.txt", sorted(removed))
    re_ = _module_dict(pkg / "srt/environ.py", "REMOVED_ENVS")
    write("removed_envs.txt", sorted(re_) if isinstance(re_, dict) else [])
    (out / "removed_choices.json").write_text(json.dumps(removed_choices(pkg), indent=1, sort_keys=True) + "\n")
    write("tool_call_parsers.txt", string_list(pkg / "srt/function_call/parser_names.py", "TOOL_CALL_PARSER_NAMES"))
    write("reasoning_parsers.txt", string_list(pkg / "srt/parser/reasoning_parser_names.py", "REASONING_PARSER_NAMES"))
    write("env_registry.txt", env_registry(pkg))
    write("metrics.txt", metrics(pkg))
    write("version.txt", [version(pkg)])
    for f in sorted(out.iterdir()):
        print(f"{f.name}: {sum(1 for _ in f.open())} lines")


if __name__ == "__main__":
    main(sys.argv[1:])
