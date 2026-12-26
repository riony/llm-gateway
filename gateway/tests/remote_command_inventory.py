"""Review tripwire for raw cluster commands, not a proof of command safety.

Inventory every exec_remote reference, including aliases and subpackages. Hash
the entire containing module's AST: a changed variable, command builder, or
module constant must trigger review even when the call expression is unchanged.
Updating the JSON is an explicit review action, never part of running the tests.
"""
import ast
import hashlib
import json


def _normalized(node):
    if isinstance(node, ast.AST):
        return {"node": type(node).__name__, **{
            name: _normalized(value) for name, value in ast.iter_fields(node)
            # Python 3.12 adds empty type_params to existing function/class ASTs.
            if not (name == "type_params" and not value)
        }}
    if isinstance(node, list):
        return [_normalized(value) for value in node]
    if isinstance(node, bytes):
        return {"bytes": node.hex()}
    if node is Ellipsis:
        return {"ellipsis": True}
    if isinstance(node, complex):
        return {"complex": repr(node)}
    return node


class _References(ast.NodeVisitor):
    def __init__(self):
        self.scope = []
        self.references = []

    def _scope(self, node):
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _scope

    def _record(self):
        self.references.append(".".join(self.scope) or "<module>")

    def visit_Attribute(self, node):
        if node.attr == "exec_remote":
            self._record()
        self.generic_visit(node)

    def visit_Name(self, node):
        if node.id == "exec_remote" and isinstance(node.ctx, ast.Load):
            self._record()

    def visit_Call(self, node):
        # Also detect explicit reflective lookup, e.g. getattr(ssh, 'exec_remote').
        if (isinstance(node.func, ast.Name) and node.func.id == "getattr"
                and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant)
                and node.args[1].value == "exec_remote"):
            self._record()
        self.generic_visit(node)


def collect_inventory(package):
    result = {}
    for path in sorted(package.rglob("*.py")):
        tree = ast.parse(path.read_text())
        visitor = _References()
        visitor.visit(tree)
        if visitor.references:
            digest = hashlib.sha256(json.dumps(
                _normalized(tree), sort_keys=True, separators=(",", ":")
            ).encode()).hexdigest()
            result[path.relative_to(package).as_posix()] = {
                "ast_sha256": digest, "references": sorted(visitor.references),
            }
    return result


def assert_reviewed_inventory(package, manifest):
    reviewed = json.loads(manifest.read_text())
    actual = collect_inventory(package)
    expected = {}
    for path, entry in reviewed.items():
        assert entry.get("review"), f"missing remote-command review rationale: {path}"
        expected[path] = {key: entry[key] for key in ("ast_sha256", "references")}
    changes = sorted(path for path in actual.keys() | expected.keys()
                     if actual.get(path) != expected.get(path))
    assert not changes, (
        "Unreviewed remote-command inventory changes: " + ", ".join(changes)
        + ". Review all commands and their builders in these modules before updating "
        "remote_command_inventory.json; job mutations must use _job_exec."
    )
