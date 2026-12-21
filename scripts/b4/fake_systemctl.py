#!/usr/bin/env python3
"""B4 harness: a `systemctl --user` stand-in for llm-gateway-ctl (scenario s_handover).

Manages exactly the units named in $B4_UNITS (a JSON file: unit -> {argv, env, cwd, log}),
each a REAL gateway process (scripts/b4/gw_run.py) that it starts detached; state (pid,
enabled, stopped-by-us) lives in $B4_UNIT_STATE. Anything else is refused: the real user
manager on this workstation runs the standby gateway and must never be touched by a test.

  start U | stop [--no-block] U | restart U | is-active [--quiet] U | is-enabled U
  enable U | disable U | reset-failed U | show -p MainPID --value U
"""
import json
import os
import signal
import subprocess
import sys
import time

UNITS = json.load(open(os.environ["B4_UNITS"]))
STATE = os.environ["B4_UNIT_STATE"]


def load():
    try:
        return json.load(open(STATE))
    except (OSError, ValueError):
        return {}


def save(st):
    tmp = STATE + ".tmp"
    json.dump(st, open(tmp, "w"))
    os.replace(tmp, STATE)


def alive(pid):
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:                                   # a zombie is dead for our purposes
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split(") ", 1)[1][0] != "Z"
    except OSError:
        return False


def main(argv):
    args = [a for a in argv if a != "--user"]
    quiet, noblock = "--quiet" in args, "--no-block" in args
    args = [a for a in args if a not in ("--quiet", "--no-block", "-p", "MainPID", "--value")]
    if len(args) != 2:
        sys.exit(f"fake systemctl: unsupported call {argv}")
    cmd, unit = args
    if unit not in UNITS:
        if cmd == "is-active":                  # e.g. the legacy unit: never active here
            if not quiet:
                print("inactive")
            return 3
        if cmd == "is-enabled":
            print("disabled")
            return 1
        sys.exit(f"fake systemctl: refusing unit {unit!r} (only {sorted(UNITS)})")
    st = load()
    u = st.setdefault(unit, {"pid": 0, "enabled": False, "stopped": True})
    st.setdefault("_log", []).append(f"{time.time():.1f} {' '.join(argv)}")
    if cmd == "start":
        if not alive(u["pid"]):
            spec = UNITS[unit]
            env = dict(spec["env"])
            p = subprocess.Popen(spec["argv"], env=env, cwd=spec["cwd"], stdout=open(spec["log"], "a"),
                                 stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
            u.update(pid=p.pid, stopped=False)
        save(st)
        return 0
    if cmd in ("stop", "restart"):
        pid = u["pid"]
        u["stopped"] = True
        save(st)
        if alive(pid):
            os.kill(pid, signal.SIGTERM)
            if not noblock or cmd == "restart":
                for _ in range(600):
                    if not alive(pid):
                        break
                    time.sleep(0.1)
                else:
                    os.kill(pid, signal.SIGKILL)
        if cmd == "restart":
            return main(["--user", "start", unit])
        return 0
    if cmd == "is-active":
        if alive(u["pid"]):
            s, rc = "active", 0
        elif u.get("pid") and not u.get("stopped"):
            s, rc = "failed", 3                  # exited on its own: what systemd would call failed
        else:
            s, rc = "inactive", 3
        save(st)
        if not quiet:
            print(s)
        return rc
    if cmd == "is-enabled":
        save(st)
        print("enabled" if u["enabled"] else "disabled")
        return 0 if u["enabled"] else 1
    if cmd in ("enable", "disable"):
        u["enabled"] = cmd == "enable"
        save(st)
        return 0
    if cmd == "reset-failed":
        if not alive(u["pid"]):
            u.update(pid=0, stopped=True)
        save(st)
        return 0
    if cmd == "show":
        save(st)
        print(u["pid"] if alive(u["pid"]) else 0)
        return 0
    sys.exit(f"fake systemctl: unsupported command {cmd!r}")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
