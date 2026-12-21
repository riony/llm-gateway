"""llm-gateway-ctl handover with the history wait (docs/HANDOVER_READINESS.md), the real bash
script against a fake systemctl and ss: whether NEW's own process listens, and when, is the
scenario. Real gateway processes go through it in the B4 harness (s_handover)."""
import json
import os
import socket
import stat
import subprocess
import textwrap
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

CTL = Path(__file__).resolve().parents[2] / "scripts" / "ops" / "llm-gateway-ctl"

FAKE_SYSTEMCTL = r'''#!/usr/bin/env python3
"""Fake `systemctl --user` for llm-gateway-ctl tests. State: $FAKE_STATE (json)."""
import json, os, subprocess, sys
state_path = os.environ["FAKE_STATE"]
st = json.load(open(state_path))
args = [a for a in sys.argv[1:] if a != "--user"]
quiet = "--quiet" in args
args = [a for a in args if a not in ("--quiet", "--no-block")]
cmd = args[0]
def save(): json.dump(st, open(state_path, "w"))
def unit(name): return st["units"].setdefault(name, {"active": False, "enabled": False, "pid": 0, "failed": False})
def listeners(pids=None):
    p = st["listeners_file"]
    cur = [int(x) for x in open(p).read().split()] if os.path.exists(p) else []
    if pids is not None:
        open(p, "w").write("\n".join(str(x) for x in pids))
    return cur
st.setdefault("log", []).append(" ".join(sys.argv[1:]))
if cmd == "is-active":
    u = unit(args[1]); s = "failed" if u["failed"] else ("active" if u["active"] else "inactive")
    save()
    if not quiet: print(s)
    sys.exit(0 if s == "active" else 3)
if cmd == "is-enabled":
    u = unit(args[1]); save(); print("enabled" if u["enabled"] else "disabled"); sys.exit(0 if u["enabled"] else 1)
if cmd == "show":
    u = unit(args[-1]); save(); print(u["pid"] if u["active"] else 0); sys.exit(0)
if cmd in ("enable", "disable"):
    unit(args[1])["enabled"] = cmd == "enable"; save(); sys.exit(0)
if cmd == "reset-failed":
    unit(args[1])["failed"] = False; save(); sys.exit(0)
if cmd == "start":
    name = args[1]; u = unit(name); inst = name.split("@")[-1]
    st["next_pid"] += 1; u.update(active=True, pid=st["next_pid"])
    marker = os.path.join(os.environ["LLMGW_INSTANCE_DIR"], inst + ".no-history-wait")
    st.setdefault("marker_at_start", {})[inst] = os.path.exists(marker)
    sc = st["scenario"].get(inst, {})
    if sc.get("fail"):
        u.update(active=False, failed=True)
    else:
        status = os.path.join(os.environ["LLMGW_INSTANCE_DIR"], inst + ".json")
        os.makedirs(os.path.dirname(status), exist_ok=True)
        json.dump({"instance": inst, "pid": u["pid"], "state": "waiting", "ready": False,
                   "reason": sc.get("reason", "shared history not read completely for more than 120 s"),
                   "waited_s": 0}, open(status, "w"))
        if sc.get("join_after") is not None:      # the join gate passes after N s: it listens
            subprocess.Popen(["bash", "-c", f"sleep {sc['join_after']}; echo {u['pid']} >> {st['listeners_file']}"],
                             start_new_session=True)
    save(); sys.exit(0)
if cmd == "stop":
    u = unit(args[1]); pid = u["pid"]; u.update(active=False)
    listeners([p for p in listeners() if p != pid]); save(); sys.exit(0)
if cmd == "restart":
    save(); sys.exit(0)
save(); sys.exit(1)
'''

FAKE_SS = r'''#!/usr/bin/env bash
# fake ss: one LISTEN line per pid in $FAKE_LISTENERS (with -p: the users:(()) column)
[ -f "$FAKE_LISTENERS" ] || exit 0
while read -r pid; do
  [ -n "$pid" ] || continue
  case "$1" in *p*) echo "LISTEN 0 2048 127.0.0.1:$LLMGW_PORT 0.0.0.0:* users:((\"llm-gateway\",pid=$pid,fd=7))" ;;
                 *) echo "LISTEN 0 2048 127.0.0.1:$LLMGW_PORT 0.0.0.0:*" ;; esac
done < "$FAKE_LISTENERS"
'''


class _Port(BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({"process": {"instance": "x", "pid": 1}}).encode() if self.path == "/health" else b"{}"
        self.send_response(401 if self.path == "/v1/models" else 200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture
def ctl(tmp_path):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Port)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    for name, body in (("systemctl", FAKE_SYSTEMCTL), ("ss", FAKE_SS)):
        p = bin_ / name
        p.write_text(body)
        p.chmod(p.stat().st_mode | stat.S_IXUSR)
    state = tmp_path / "state.json"
    listeners = tmp_path / "listeners"
    inst_dir = tmp_path / "instances"

    def setup(active="a", scenario=None, timeout=3):
        units = {}
        if active:
            units[f"llm-gateway@{active}"] = {"active": True, "enabled": True, "pid": 100, "failed": False}
            listeners.write_text("100\n")
        state.write_text(json.dumps({"units": units, "next_pid": 200, "scenario": scenario or {},
                                     "listeners_file": str(listeners)}))
        env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "LLMGW_SYSTEMCTL": str(bin_ / "systemctl"),
               "LLMGW_SS": str(bin_ / "ss"), "LLMGW_SCHEME": "http", "LLMGW_PORT": str(srv.server_port),
               "LLMGW_INSTANCE_DIR": str(inst_dir), "LLMGW_CTL_POLL": "0.2",
               "LLMGW_HANDOVER_TIMEOUT": str(timeout), "FAKE_STATE": str(state),
               "FAKE_LISTENERS": str(listeners)}
        return env

    def run(env, *args):
        r = subprocess.run(["bash", str(CTL), *args], env=env, capture_output=True, text=True, timeout=60)
        return r.returncode, r.stdout + r.stderr, json.loads(state.read_text())

    yield setup, run, inst_dir
    srv.shutdown()


def test_handover_completes_once_the_new_process_listens(ctl):
    setup, run, _ = ctl
    rc, out, st = run(setup(scenario={"b": {"join_after": 1}}, timeout=10), "handover")
    assert rc == 0, out
    assert "@b listening" in out and "handover OK" in out
    assert st["units"]["llm-gateway@b"]["active"] and st["units"]["llm-gateway@b"]["enabled"]
    assert not st["units"]["llm-gateway@a"]["enabled"]
    assert any(l.startswith("--user stop --no-block llm-gateway@a") for l in st["log"])


def test_not_ready_within_the_deadline_aborts_and_the_old_one_keeps_serving(ctl):
    setup, run, inst_dir = ctl
    reason = "shared history incomplete (OperationalError: connection failed\n\tserver closed the connection)"
    rc, out, st = run(setup(scenario={"b": {"join_after": None, "reason": reason}}, timeout=2), "handover")
    assert rc == 1, out
    assert "did not join" in out and "hand-over ABORTED" in out
    # NEW's own reason, on one line even when the driver's message spans several
    assert "reason: shared history incomplete (OperationalError: connection failed server closed" in out
    assert not st["units"]["llm-gateway@b"]["active"]
    a = st["units"]["llm-gateway@a"]
    assert a["active"] and a["enabled"]
    assert not any("llm-gateway@a" in l and l.startswith("--user stop") for l in st["log"])
    assert not (inst_dir / "b.no-history-wait").exists()


def test_another_listener_on_the_port_is_not_the_new_instance(ctl):
    """Two listeners on the port prove nothing: only NEW's own MainPID listening counts."""
    setup, run, _ = ctl
    env = setup(scenario={"b": {"join_after": None}}, timeout=2)
    Path(env["FAKE_LISTENERS"]).write_text("100\n999\n")              # OLD + an unrelated pid
    rc, out, _ = run(env, "handover")
    assert rc == 1 and "did not join" in out


def test_a_failed_unit_aborts_at_once(ctl):
    setup, run, _ = ctl
    rc, out, st = run(setup(scenario={"b": {"fail": True}}, timeout=30), "handover")
    assert rc == 1 and "entered failed state" in out and "hand-over ABORTED" in out
    assert st["units"]["llm-gateway@a"]["active"]


def test_no_history_wait_is_handed_to_the_new_instance_only_for_this_handover(ctl):
    setup, run, inst_dir = ctl
    rc, out, st = run(setup(scenario={"b": {"join_after": 0.5}}, timeout=10), "handover", "--no-history-wait")
    assert rc == 0, out
    assert st["marker_at_start"]["b"] is True and "(no history wait)" in out
    assert not (inst_dir / "b.no-history-wait").exists()


def test_a_normal_handover_leaves_no_override_behind(ctl):
    setup, run, inst_dir = ctl
    inst_dir.mkdir()
    (inst_dir / "b.no-history-wait").write_text("")                    # stale from a crashed run
    rc, out, st = run(setup(scenario={"b": {"join_after": 0.5}}, timeout=10), "handover")
    assert rc == 0, out
    assert st["marker_at_start"]["b"] is False


def test_cold_start_waits_for_its_own_listener(ctl):
    setup, run, _ = ctl
    rc, out, st = run(setup(active=None, scenario={"a": {"join_after": 0.5}}, timeout=10), "handover")
    assert rc == 0, out
    assert "nothing running" in out and st["units"]["llm-gateway@a"]["enabled"]


def test_unknown_handover_option_is_refused(ctl):
    setup, run, _ = ctl
    rc, out, _ = run(setup(), "handover", "--force")
    assert rc == 2 and "usage" in out


def test_status_names_who_listens(ctl):
    setup, run, inst_dir = ctl
    env = setup()
    inst_dir.mkdir()
    (inst_dir / "a.json").write_text(json.dumps({"state": "listening", "ready": True,
                                                 "join": {"result": "ready", "waited_s": 4.2}}))
    rc, out, _ = run(env, "status")
    assert rc == 0
    assert "llm-gateway@a: active (enabled) pid=100 listening; state=listening, history_ready=True, " \
           "join=ready after 4.2 s" in out
    assert "pids 100" in out


@pytest.mark.parametrize("active", [None, "legacy"])
@pytest.mark.parametrize("override,stale", [(True, False), (False, True)])
def test_start_paths_apply_and_clear_the_requested_override(ctl, active, override, stale):
    setup, run, inst_dir = ctl
    env = setup(active=None, scenario={"a": {"join_after": 0.2}}, timeout=10)
    if active == "legacy":
        state = Path(env["FAKE_STATE"])
        doc = json.loads(state.read_text())
        doc["units"]["llm-gateway"] = {"active": True, "enabled": True, "pid": 100, "failed": False}
        state.write_text(json.dumps(doc))
    inst_dir.mkdir()
    if stale:
        (inst_dir / "a.no-history-wait").write_text("")
    args = ("handover", "--no-history-wait") if override else ("handover",)
    rc, out, st = run(env, *args)
    assert rc == 0, out
    assert st["marker_at_start"]["a"] is override
    assert not (inst_dir / "a.no-history-wait").exists()


@pytest.mark.parametrize("active", [None, "a"])
def test_failed_start_clears_the_requested_override(ctl, active):
    setup, run, inst_dir = ctl
    target = "b" if active else "a"
    rc, out, st = run(setup(active=active, scenario={target: {"fail": True}}),
                      "handover", "--no-history-wait")
    assert rc == 1, out
    assert st["marker_at_start"][target] is True
    assert not (inst_dir / f"{target}.no-history-wait").exists()
