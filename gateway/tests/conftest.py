"""Global test isolation (2026-09-07 incident: the test suite booted REAL PBS jobs).

OpenSSH's mux client connects to whatever master listens at ControlPath regardless
of the user@host given. Any test app built with the default control path therefore
executed on the production head through the standby gateway's live master. On
2026-09-07 two 1-GPU lab-a workers (59771 at 16:54, 59879 at 20:08) were
qsub'd by test runs of tests/test_routed_models.py, billed to PBS_PROJECT_COURSE_B,
and never served a request. The per-fixture fix in test_rbac.py did not cover
files that build their own app.

This autouse fixture makes it structurally impossible for ANY test to reach a
cluster: every SSHMaster method that leaves the process is replaced for the
whole session, and the default control path is pointed at a per-session temp
path. Tests that need a specific remote answer patch the *instance* on top.

Role file (2026-10-07): failover_loop writes ~/.config/llm-gateway/role at
every app startup, and tests build real apps — pytest runs on this
workstation stamped "active" into the STANDBY's role file after it died on
Oct 2, which made its 60-s sync-pull skip ("authoritative, do not clobber")
and silently freeze the tokens/groups mirror. write_role_file is redirected
to a session temp file below.

Ledger (2026-11-03): two full-suite runs under the real HOME wrote 28 synthetic rows
into the standby's live usage.db (a fixture reloaded the config without usage_db_path,
so build_app fell back to ~/.config/llm-gateway/usage.db), and the primary's mirror
audit of the standby failed for 7 h 39 min. Per-fixture fixes left every other fixture
exposed. From the moment this file is imported, before any test module is collected:
HOME points at a per-session temp dir, so every ~/.config/llm-gateway default (usage.db,
role, tokens.json, config.toml, .write_test) lands there; the gateway's own environment
variables (LLM_GATEWAY_CONFIG, LLM_GATEWAY_TOKENS_FILE, LLMGW_PG_DSN, ...) and
SSH_AUTH_SOCK are dropped; and an audit hook refuses an open, change, listing, SQLite
connection or subprocess whose path names the real config directory, as written or
resolved. It guards against accidents, not a sandbox: calls relative to a directory
descriptor (os.open(..., dir_fd=...), fd-based helpers) and what a child process does
with a path it computes are not visible to it. The filesystem boundary for those is
scripts/dev/pytest-isolated (bubblewrap masks the real config directory and ~/.ssh);
use it on any host that holds a live ~/.config/llm-gateway.
"""
import atexit
import os
import pwd
import shutil
import sys
import tempfile
import threading
from pathlib import Path
from urllib.parse import unquote, urlsplit
import pytest
from unittest.mock import patch

_HOMES = [h for h in (os.environ.get("HOME", ""), pwd.getpwuid(os.getuid()).pw_dir) if h]
_REAL_HOMES = {f(h) for h in _HOMES for f in (os.path.abspath, os.path.realpath)}
# each config directory as written and resolved, so a symlinked ~/.config or config dir is covered
_REAL_CONFIG_DIRS = {f(os.path.join(h, ".config", "llm-gateway")) for h in _REAL_HOMES
                     for f in (os.path.abspath, os.path.realpath)}
for _k in [k for k in os.environ if k == "SSH_AUTH_SOCK" or (
        k.startswith(("LLM_GATEWAY_", "LLMGW_")) and not k.startswith("LLMGW_TEST_") and k != "LLMGW_SHELL_PYTHON")]:
    del os.environ[_k]
_TEST_HOME = Path(tempfile.mkdtemp(prefix="llmgw-test-home-"))
os.environ["HOME"] = str(_TEST_HOME)
atexit.register(shutil.rmtree, _TEST_HOME, ignore_errors=True)

# audit event -> positions of its path arguments (docs.python.org/3/library/audit_events.html)
_PATH_ARGS = {"open": (0,), "os.remove": (0,), "os.rename": (0, 1), "os.mkdir": (0,), "os.rmdir": (0,),
              "os.chmod": (0,), "os.chown": (0,), "os.utime": (0,), "os.link": (0, 1), "os.symlink": (0, 1),
              "os.listdir": (0,), "os.scandir": (0,), "shutil.copyfile": (0, 1), "shutil.copytree": (0, 1),
              "shutil.rmtree": (0,), "shutil.move": (0, 1)}
_SPAWN = {"subprocess.Popen", "os.exec", "os.posix_spawn", "os.spawn", "os.system"}
_in_hook = threading.local()


def _inside(path) -> bool:
    if path is None or isinstance(path, int):
        return False
    try:
        s = os.fsdecode(path)
    except TypeError:
        return False
    if not s:
        return False
    dirs = tuple(_REAL_CONFIG_DIRS)
    # as written (an entry inside, e.g. a symlink being removed) and resolved (its target)
    return any(r == d or r.startswith(d + os.sep)
               for r in (os.path.abspath(s), os.path.realpath(s)) for d in dirs)


def _sqlite_paths(database) -> list:
    """Both readings of a database argument: a plain file name, and (uri=True) a file: URI
    with its authority dropped and percent-escapes decoded, as SQLite opens it."""
    try:
        s = os.fsdecode(database)
    except TypeError:
        return []
    out = [s]
    if s.startswith("file:"):
        out.append(unquote(urlsplit(s).path))
    return out


def _mentions(value) -> bool:
    """A real config directory named anywhere in a command line, or a real HOME in its env."""
    if value is None:
        return False
    if isinstance(value, dict):
        home = value.get("HOME", value.get(b"HOME"))
        if home is not None and any(f(os.fsdecode(home)) in _REAL_HOMES for f in (os.path.abspath, os.path.realpath)):
            return True
        value = list(value.values())
    items = [value] if isinstance(value, (str, bytes, os.PathLike)) else value
    try:
        items = list(items)
    except TypeError:
        return False
    for it in items:
        if isinstance(it, (list, tuple, dict)):
            if _mentions(it):
                return True
            continue
        try:
            s = os.fsdecode(it)
        except TypeError:
            continue
        if any(d in s for d in tuple(_REAL_CONFIG_DIRS)) or (s.startswith("/") and _inside(s)):
            return True
    return False


def _ledger_audit(event, args):
    if getattr(_in_hook, "on", False):
        return
    pos = _PATH_ARGS.get(event)
    if pos is None and event != "sqlite3.connect" and event not in _SPAWN:
        return
    _in_hook.on = True
    try:
        if pos is not None:
            hit = any(i < len(args) and _inside(args[i]) for i in pos)
        elif event == "sqlite3.connect":
            hit = any(_inside(p) for p in _sqlite_paths(args[0]))
        else:
            hit = _mentions(list(args))
    finally:
        _in_hook.on = False
    if hit:
        raise RuntimeError(f"tests: refusing {event} {args[:2]!r}: it reaches the real gateway config directory")


sys.addaudithook(_ledger_audit)

_SOCK = Path(tempfile.mkdtemp(prefix="llmgw-tests-")) / "never-a-real-master.sock"


async def _start(self): pass
async def _check(self): return True
async def _stop(self): pass
async def _ensure_alive(self): return None
async def _exec(self, argv, **kw): return 255, "", "tests: no cluster (conftest isolation)"
async def _noop(self, *a, **kw): return None

_ROLE = _SOCK.parent / "role"


def _write_role_tmp(cfg, promoted: bool) -> None:
    """Session-temp stand-in for failover.write_role_file (see docstring)."""
    _ROLE.write_text(
        ("active-promoted" if promoted else "passive" if cfg.passive else "active") + "\n")


@pytest.fixture(autouse=True, scope="session")
def _portal_sessions_in_tmp(tmp_path_factory):
    """v0.4.2: the portal's session store must never land beside the real ledger."""
    import os
    os.environ["LLMGW_PORTAL_SESSIONS_DB"] = str(tmp_path_factory.mktemp("portal") / "sessions.db")
    yield
    os.environ.pop("LLMGW_PORTAL_SESSIONS_DB", None)


@pytest.fixture(autouse=True, scope="session")
def _no_cluster_ever():
    import llm_gateway.ssh as ssh_mod
    import llm_gateway.config as cfg_mod
    import llm_gateway.failover as fo_mod
    with patch.object(ssh_mod.SSHMaster, "start", _start), \
         patch.object(ssh_mod.SSHMaster, "check", _check), \
         patch.object(ssh_mod.SSHMaster, "stop", _stop), \
         patch.object(ssh_mod.SSHMaster, "ensure_alive", _ensure_alive), \
         patch.object(ssh_mod.SSHMaster, "exec_remote", _exec), \
         patch.object(ssh_mod.SSHMaster, "open_forward", _noop), \
         patch.object(ssh_mod.SSHMaster, "cancel_forward", _noop), \
         patch.object(ssh_mod.SSHMaster, "control_path", str(_SOCK), create=True), \
         patch.object(cfg_mod.GatewayConfig, "ssh_master_path", str(_SOCK)), \
         patch.object(fo_mod, "write_role_file", _write_role_tmp):
        yield


@pytest.fixture
def ledger_guard():
    """The protected config directories (mutable: the guard's own test adds a temp one)."""
    return _REAL_CONFIG_DIRS


# Public export: these tests compare files with a revision of the private history. The public
# repository starts from one export commit, so they skip when that revision is not present.
_HISTORY_PINNED = {
    "test_unkeyed_launch_is_byte_identical_to_v050": "v0.5.0",
    "test_unkeyed_launch_is_byte_identical_to_v053": "v0.5.3",
    "test_worker_multi_is_unchanged_for_course": "v0.5.6",
    "test_course_cancel_has_no_outage_exemption_and_launcher_is_unchanged": "23482a1",
}


def pytest_collection_modifyitems(config, items):
    import subprocess
    root = Path(__file__).resolve().parents[2]
    for item in items:
        rev = _HISTORY_PINNED.get(getattr(item, "originalname", None) or item.name)
        if rev and subprocess.run(["git", "-C", str(root), "rev-parse", "-q", "--verify", rev + "^{commit}"],
                                  capture_output=True).returncode:
            item.add_marker(pytest.mark.skip(reason=f"needs private history revision {rev}"))
