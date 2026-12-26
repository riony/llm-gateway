#!/usr/bin/env python3
"""Run driver.py against mock_engine.py for every profile and check its verdicts reproduce the
MEASURED results of probe job 91493 (docs/validation/b2-engine-contract.json).
Local only; proves the driver's logic against a model of the evidence, not the engines.

    python3 scripts/probes/b2_contract/selftest.py [profile ...]
"""
import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
EVIDENCE = os.path.join(HERE, "..", "..", "..", "docs", "validation",
                        "b2-engine-contract.json")
EXACT = ("priority", "ids_echoed", "neutral_first", "preemption")   # verdicts compared as is
TIMED = ("stream_disconnect", "nonstream_disconnect", "abort_by_id_chat", "abort_by_id_messages")


def speed(v):
    """Seconds from close/abort to the queued request's start, as a class: the mock's blocker is
    2 s, the job's 8 s, so only fast (< 0.5 s) versus slow compares."""
    return None if not isinstance(v, (int, float)) else ("fast" if 0 <= v < 0.5 else "slow")


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def run(profile, tmp):
    key = secrets.token_hex(16)
    hdr = os.path.join(tmp, profile + ".hdr")
    with open(hdr, "w") as f:
        f.write("Authorization: Bearer %s\n" % key)
    port = free_port()
    eng = subprocess.Popen([sys.executable, os.path.join(HERE, "mock_engine.py"), profile,
                            "--port", str(port), "--key", key])
    try:
        time.sleep(0.8)
        out = os.path.join(tmp, profile + ".json")
        env = dict(os.environ, T_HOST="127.0.0.1", T_PORT=str(port), T_HDR=hdr, T_ARM=profile,
                   T_FAMILY=profile.split("-")[0], T_MODEL="b2c-probe", T_OUT=out, T_BLOCK_S="2")
        p = subprocess.run([sys.executable, os.path.join(HERE, "driver.py")], env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=900)
        text = open(out).read() if os.path.exists(out) else ""
        return p.returncode, p.stdout.decode(), json.loads(text) if text else {}, key, text
    finally:
        eng.kill()


def compare(measured, got):
    fails = []
    for sec in EXACT:
        for k, v in (measured.get(sec) or {}).items():
            g = (got.get(sec) or {}).get(k)
            if g != v:
                fails.append("%s[%s]: measured %r, mock run %r" % (sec, k, v, g))
    mc, gc = measured.get("cancellation") or {}, got.get("cancellation") or {}
    for k, v in mc.items():
        g = gc.get(k)
        if k in TIMED:
            if speed(v) != speed(g):
                fails.append("cancellation[%s]: measured %s (%r), mock run %s (%r)" % (k, speed(v), v, speed(g), g))
        elif g != v:
            fails.append("cancellation[%s]: measured %r, mock run %r" % (k, v, g))
    return fails


def main():
    arms = json.load(open(EVIDENCE))["arms"]
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        for profile in sys.argv[1:] or sorted(arms):
            rc, log, res, key, raw = run(profile, tmp)
            fails = []
            if rc != 0:
                fails.append("driver rc=%s\n%s" % (rc, log[-2000:]))
            if key in raw or key in log:
                fails.append("KEY LEAKED into the output")
            errs = {k: v for k, v in res.items() if isinstance(v, dict) and "section_error" in v}
            if errs:
                fails.append("section errors: %r" % errs)
            fails += compare(arms[profile]["summary"], res.get("summary", {}))
            print("%-13s %s (%ss)" % (profile, "OK" if not fails else "FAIL", res.get("elapsed_s")))
            for f in fails:
                print("   - " + f)
            bad += bool(fails)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
