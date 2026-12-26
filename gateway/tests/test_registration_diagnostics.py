"""v0.5.8: worker self-registration that fails visibly, not silently, and never blocks (2026-10-20).

Registrations from node01 never landed: its first nameserver does not answer, every lookup
waits the 5 s resolver timeout, and `curl -m 5` gave up at exactly that point. Nothing
showed it: HTTP errors were discarded, and curl's own errors were appended to the engine
log, which the engine (or the B2a redaction filter) writes without O_APPEND.

  TIMEOUT   a bounded timeout that covers a resolver fallback (20 s): a reply after more
            than 5 s now succeeds where the old limit failed; the exit-time registration
            has its own 5 s ceiling
  OUTCOME   success = curl exit 0 AND HTTP 2xx; a 401 or 500 is a failure; one line per
            failure and per change of outcome in the job's own REG_LOG (curl exit, HTTP
            status, elapsed time, curl's error) -- never the secret or the reply
  BACKOFF   after a failure, heartbeats for an unchanged state wait LLMGW_REG_BACKOFF_S;
            a state change and the exit-time registration always try
  SETTINGS  (review of b234838, finding 2) timeouts and the back-off are integers in bounds;
            0, negative, huge or non-numeric values fall back to the default, are noted
            once, and never stop the launcher; the exit ceiling cannot be disabled
  REPORTER  (review of b234838, finding 1) write_registry never waits for the network: a
            stalled registration cannot delay the idle loop's port-ownership checks; one
            background reporter sends serially, newest snapshot first; it restarts if it
            dies; it shares the launcher's header file
  ORDER     at exit the reporter and its send in flight are stopped first, then the final
            state is sent under the exit ceiling: no `ready` arrives after `stopped`
  GROUP     (review of de55696, finding 1) the reporter and every sender it starts live in
            the reporter's own process group; a sender whose reporter died is still stopped
            before the final registration and before a restart; a group that is not this
            job's (a recycled id) is never signalled; a reporter that cannot start costs
            the loop at most one attempt a minute
  RETRY     (review of de55696, finding 2) a snapshot is done only when delivered or
            superseded: a failed one is retried after the back-off with no further traffic,
            never faster than the back-off; a newer state supersedes it at once
  ENGINE    a concurrent non-append writer on the engine log cannot erase a line, and
            nothing of the registration is written there
  NONFATAL  every path returns 0, under the launcher's set -euo pipefail
  course-101    worker_multi.pbs is byte-identical to v0.5.6
"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

from test_v040_worker_key import _function

REPO = Path(__file__).resolve().parents[2]
WORKER_PBS = (REPO / "pbs" / "worker.pbs").read_text()
SECRET = "SYNTHETIC_REG_SECRET_0123456789"
BODY = '{"jobid": "59999.PBS_SERVER", "state": "ready", "note": "BODY_MARKER"}'
SEND_FNS = ("_reg_header_file", "_reg_note", "_reg_int", "self_register")
REPORTER_FNS = SEND_FNS + ("_reg_outbox", "_reg_ours", "_reg_group_is_ours", "_reg_reporter_pid",
                           "_reg_stop_reporter", "_reg_start_reporter", "_reg_enqueue", "_reg_reporter",
                           "write_registry")

# Answers each POST by the record's "state" from a JSON control file
# ({"<state>" or "*": [status, delay]}), and logs "<arrival time> <state> <last_activity>".
SERVER = r'''
import http.server, json, sys, time
ctl, log, portfile = sys.argv[1:]
class H(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        try:
            rec = json.loads(raw)
        except ValueError:
            rec = {}
        state = str(rec.get("state", "?"))
        with open(log, "a") as f:
            f.write("%.3f %s %s\n" % (time.time(), state, rec.get("last_activity")))
        c = json.load(open(ctl))
        status, delay = c.get(state, c.get("*", [200, 0]))
        time.sleep(float(delay))
        body = b'{"detail": "REPLY_MARKER"}'
        try:
            self.send_response(int(status)); self.send_header("Content-Length", str(len(body))); self.end_headers()
            self.wfile.write(body)
        except OSError:
            pass
    def log_message(self, *a): pass
s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
open(portfile, "w").write(str(s.server_address[1]))
s.serve_forever()
'''


class Gateway:
    def __init__(self, tmp: Path):
        self.ctl, self.log, pf = tmp / "ctl.json", tmp / "arrivals", tmp / "port"
        self.set(200)
        self.log.write_text("")
        (tmp / "gw.py").write_text(SERVER)
        self.p = subprocess.Popen([sys.executable, str(tmp / "gw.py"), str(self.ctl), str(self.log), str(pf)])
        for _ in range(250):
            if pf.exists() and pf.read_text():
                break
            time.sleep(0.02)
        self.url = f"http://127.0.0.1:{pf.read_text()}/v1/workers/register"

    def set(self, status, delay=0.0, **per_state):
        c = {"*": [status, delay]}
        c.update({k: list(v) for k, v in per_state.items()})
        self.ctl.write_text(json.dumps(c))

    def arrivals(self):
        return [line.split() for line in self.log.read_text().splitlines()]

    def requests(self):
        return len(self.arrivals())

    def close(self):
        self.p.kill()
        self.p.wait()


@pytest.fixture
def gw(tmp_path):
    g = Gateway(tmp_path)
    yield g
    g.close()


def _env(tmp, gw, **extra):
    secret = tmp / "secret"
    secret.write_text(SECRET + "\n")
    secret.chmod(0o600)
    reg = tmp / "reg.json"
    reg.write_text(BODY)
    return dict(os.environ, TMPDIR=str(tmp), LLMGW_REG_URL=gw.url, LLMGW_REG_SECRET_FILE=str(secret),
                REG_FILE=str(reg), REG_TMP=str(tmp / "reg.json.tmp"), REG_LOG=str(tmp / "register.log"),
                VLLM_LOG=str(tmp / "engine.log"), PBS_JOBID="59999.PBS_SERVER", SERVED_NAME="m", PORT="30000",
                **{k: str(v) for k, v in extra.items()})


def _fn(name):
    """A function from worker.pbs. write_registry embeds a Python heredoc whose dict ends
    with a bare `}` line, so it ends at the first bare `}` AFTER the heredoc terminator."""
    if name != "write_registry":
        return _function(WORKER_PBS, name)
    start = WORKER_PBS.index("write_registry() {")
    end = WORKER_PBS.index("\n}\n", WORKER_PBS.index("\nPY\n", start))
    return WORKER_PBS[start:end + 3]


def _run(tmp, gw, calls, fns=SEND_FNS, timeout=120, **env_extra):
    """Run the launcher's functions (extracted from worker.pbs) under its shell options."""
    src = "".join(_fn(f) for f in fns)
    script = "set -euo pipefail\n" + src + "\n" + "\n".join(calls) + "\necho DONE\n"
    t0 = time.monotonic()
    p = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=timeout,
                       env=_env(tmp, gw, **env_extra))
    elapsed = time.monotonic() - t0
    assert p.returncode == 0 and "DONE" in p.stdout, p.stderr       # never fatal, even under set -e
    log = (tmp / "register.log").read_text() if (tmp / "register.log").exists() else ""
    return log.splitlines(), elapsed, p


def _clean(lines, tmp):
    text = "\n".join(lines)
    assert SECRET not in text and "REPLY_MARKER" not in text and "BODY_MARKER" not in text
    assert "Authorization" not in text and str(tmp) not in text   # no header file path either


# ==================================================================== OUTCOME
def test_success_is_logged_once_then_quiet(tmp_path, gw):
    lines, _, _ = _run(tmp_path, gw, ['self_register pending', 'self_register ready',
                                      'self_register ready heartbeat'])
    assert gw.requests() == 3
    assert len(lines) == 1 and re.search(r"register state=pending ok http=200 t=[0-9.]+s$", lines[0])
    _clean(lines, tmp_path)


@pytest.mark.parametrize("status", [401, 403, 500, 503])
def test_an_http_refusal_is_a_visible_failure(tmp_path, gw, status):
    gw.set(status)
    lines, _, _ = _run(tmp_path, gw, ['self_register ready'])
    assert len(lines) == 1 and f"state=ready FAILED curl=0 http={status} t=" in lines[0]
    _clean(lines, tmp_path)


def test_recovery_is_logged(tmp_path, gw):
    gw.set(500)
    lines, _, _ = _run(tmp_path, gw, ['self_register pending',
                                      f"""printf '{{"*": [200, 0]}}' > "{gw.ctl}\"""",
                                      'self_register ready', 'self_register ready'])
    assert [("FAILED" in x, "ok" in x) for x in lines] == [(True, False), (False, True)]
    assert lines[1].endswith("(recovered)")


# ==================================================================== TIMEOUT
def test_a_timeout_is_bounded_and_named(tmp_path, gw):
    gw.set(200, delay=5)
    lines, elapsed, _ = _run(tmp_path, gw, ['self_register ready'], LLMGW_REG_TIMEOUT_S=1)
    assert elapsed < 4
    assert len(lines) == 1 and "FAILED curl=28 http=000" in lines[0] and "curl: (28)" in lines[0]


def test_the_g01_case_a_reply_after_more_than_5_s(tmp_path, gw):
    """node01: the first nameserver never answers, so every lookup costs 5 s plus the request.
    A 6 s reply fails at the old 5 s limit and succeeds at the default bound."""
    gw.set(200, delay=6)
    old, _, _ = _run(tmp_path, gw, ['self_register ready'], LLMGW_REG_TIMEOUT_S=5)
    assert len(old) == 1 and "FAILED curl=28" in old[0]                    # the old limit
    (tmp_path / "register.log").unlink()
    new, elapsed, _ = _run(tmp_path, gw, ['self_register ready'])          # the default bound
    assert len(new) == 1 and "ok http=200" in new[0] and elapsed >= 6


def test_the_bounds_are_validated_in_code():
    fn = _function(WORKER_PBS, "self_register")
    assert "_reg_int LLMGW_REG_TIMEOUT_S 20 1 60" in fn
    assert "_reg_int LLMGW_REG_FINAL_TIMEOUT_S 5 1 5" in fn
    assert "_reg_int LLMGW_REG_BACKOFF_S 60 0 3600" in fn
    assert "-m 5 " not in fn


def test_the_exit_registration_keeps_its_ceiling(tmp_path, gw):
    gw.set(200, delay=5)
    lines, elapsed, _ = _run(tmp_path, gw, ['self_register stopped final'], LLMGW_REG_TIMEOUT_S=30,
                             LLMGW_REG_FINAL_TIMEOUT_S=1)
    assert elapsed < 4 and "state=stopped FAILED curl=28" in lines[0]


def test_an_unreachable_gateway_names_curls_error(tmp_path, gw):
    gw.close()                                                   # nothing listens on the port now
    lines, _, _ = _run(tmp_path, gw, ['self_register ready'], LLMGW_REG_TIMEOUT_S=2)
    assert "FAILED curl=7 http=000" in lines[0] and "curl: (7)" in lines[0]


# =================================================================== SETTINGS
@pytest.mark.parametrize("value", ["0", "-1", "999", "abc", " 3"])
def test_the_exit_ceiling_cannot_be_disabled_or_raised(tmp_path, gw, value):
    """Review of b234838, finding 2: LLMGW_REG_FINAL_TIMEOUT_S=0 disabled curl's limit."""
    gw.set(200, delay=8)
    lines, elapsed, _ = _run(tmp_path, gw, ['self_register stopped final'], LLMGW_REG_FINAL_TIMEOUT_S=value)
    assert elapsed < 7.5                                         # the 5 s ceiling held
    assert any("FAILED curl=28" in x for x in lines)
    assert any(f"invalid LLMGW_REG_FINAL_TIMEOUT_S=" in x and "(allowed 1-5); using 5" in x for x in lines)


@pytest.mark.parametrize("value", ["invalid", "-5", "99999", "", "7x"])
def test_an_invalid_backoff_never_stops_the_launcher(tmp_path, gw, value):
    """Review of b234838, finding 2: LLMGW_REG_BACKOFF_S=invalid aborted the shell under set -u."""
    gw.set(500)
    lines, _, p = _run(tmp_path, gw, ['self_register ready', 'self_register ready heartbeat'],
                       LLMGW_REG_BACKOFF_S=value)
    assert gw.requests() == 1                                    # the default 60 s back-off applied
    noted = [x for x in lines if "invalid LLMGW_REG_BACKOFF_S" in x]
    assert len(noted) == (0 if value == "" else 1)               # unset/empty = default, silently


def test_an_invalid_timeout_is_noted_once_and_the_default_used(tmp_path, gw):
    gw.set(200, delay=1.5)
    lines, _, _ = _run(tmp_path, gw, ['self_register pending', 'self_register ready'], LLMGW_REG_TIMEOUT_S="0")
    noted = [x for x in lines if "invalid" in x]
    assert len(noted) == 1 and "invalid LLMGW_REG_TIMEOUT_S='0' (allowed 1-60); using 20" in noted[0]
    assert any("ok http=200" in x for x in lines)


def test_valid_settings_are_used(tmp_path, gw):
    gw.set(200, delay=3)
    lines, elapsed, _ = _run(tmp_path, gw, ['self_register ready'], LLMGW_REG_TIMEOUT_S="1")
    assert elapsed < 2.5 and "FAILED curl=28" in lines[0] and not any("invalid" in x for x in lines)


# ==================================================================== BACKOFF
def test_heartbeats_back_off_after_a_failure_but_state_changes_always_try(tmp_path, gw):
    gw.set(500)
    lines, _, _ = _run(tmp_path, gw, ['self_register ready',                 # fails: back-off starts
                                      'self_register ready heartbeat',       # skipped
                                      'self_register ready heartbeat',       # skipped
                                      'self_register stopped final'],        # always tries
                       LLMGW_REG_BACKOFF_S=60)
    assert gw.requests() == 2 and len(lines) == 2


def test_heartbeats_resume_after_the_back_off(tmp_path, gw):
    gw.set(500)
    _run(tmp_path, gw, ['self_register ready', 'sleep 1.2', 'self_register ready heartbeat'], LLMGW_REG_BACKOFF_S=1)
    assert gw.requests() == 2


def test_an_unreadable_secret_is_noted_and_sends_nothing(tmp_path, gw):
    if os.geteuid() == 0:
        pytest.skip("root reads a 000 file")
    lines, _, _ = _run(tmp_path, gw, ['chmod 000 "$LLMGW_REG_SECRET_FILE"', 'self_register ready'])
    assert gw.requests() == 0 and "SKIPPED: registration secret unreadable or empty" in lines[0]


# =================================================================== REPORTER
def _write(state, kind="", activity="null"):
    return f'write_registry "{state}" "{activity}" {kind}'.rstrip()


def test_a_stalled_registration_never_delays_the_ownership_checks(tmp_path, gw):
    """Review of b234838, finding 1: the idle loop's port-ownership check must keep its
    cadence while a registration is stalled (here 8 s per request, inside the 20 s bound)."""
    gw.set(200, delay=8)
    checks = tmp_path / "checks"
    loop = ['for i in $(seq 1 25); do',
            f'  date +%s.%N >> "{checks}"                 # the ownership check would run here',
            '  ' + _write("ready", "heartbeat", "$(date +%s)"),
            '  sleep 0.2',
            'done',
            '_reg_stop_reporter']
    lines, elapsed, _ = _run(tmp_path, gw, loop, fns=REPORTER_FNS)
    stamps = [float(x) for x in checks.read_text().split()]
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    assert len(stamps) == 25 and max(gaps) < 1.0, gaps          # never held up by the stalled send
    assert elapsed < 12
    assert 1 <= gw.requests() <= 2                               # one send in flight, queued heartbeats collapsed


def test_a_late_ready_never_arrives_after_stopped(tmp_path, gw):
    """The reporter is mid-send of `ready` (stalled 8 s) when the job exits: the send in
    flight is stopped first, then `stopped` goes out synchronously under the 5 s ceiling,
    and nothing at all is sent afterwards."""
    gw.set(200, 0, ready=[200, 8])
    calls = [_write("ready"), 'sleep 1.5', 'rp="$REG_REPORTER_PID"',
             't0=$(date +%s.%N)', _write("stopped", "final"), 't1=$(date +%s.%N)',
             'echo "FINAL_SECONDS=$(python3 -c "print($t1 - $t0)")"',
             'sleep 3',                                          # would any stale send still arrive?
             'kill -0 "$rp" 2>/dev/null && echo REPORTER_ALIVE || echo REPORTER_GONE']
    lines, _, p = _run(tmp_path, gw, calls, fns=REPORTER_FNS)
    states = [a[1] for a in gw.arrivals()]
    assert states == ["ready", "stopped"], states
    assert float(re.search(r"FINAL_SECONDS=([0-9.]+)", p.stdout).group(1)) < 5.5
    assert any("state=stopped ok http=200" in x for x in lines)
    assert "REPORTER_GONE" in p.stdout


def test_the_reporter_sends_the_newest_snapshot(tmp_path, gw):
    gw.set(200, 0, ready=[200, 2])
    calls = [_write("ready", "", "1")] + [_write("ready", "heartbeat", str(i)) for i in range(2, 12)] + \
            ['sleep 4', '_reg_stop_reporter']
    _run(tmp_path, gw, calls, fns=REPORTER_FNS)
    got = gw.arrivals()
    assert 1 <= len(got) <= 2 and got[-1][2] == "11"             # at most the first, then only the newest


def test_a_heartbeat_after_a_state_change_is_not_backed_off(tmp_path, gw):
    gw.set(200, 0, pending=[500, 0])
    calls = [_write("pending"), 'sleep 2', _write("ready", "heartbeat", "5"), 'sleep 2', '_reg_stop_reporter']
    _run(tmp_path, gw, calls, fns=REPORTER_FNS, LLMGW_REG_BACKOFF_S=60)
    assert [a[1] for a in gw.arrivals()] == ["pending", "ready"]


def test_a_dead_reporter_is_restarted_and_noted(tmp_path, gw):
    calls = [_write("ready"), 'sleep 1.5', 'kill -KILL "$REG_REPORTER_PID"; wait "$REG_REPORTER_PID" 2>/dev/null || true',
             _write("ready", "heartbeat", "9"), 'sleep 2', '_reg_stop_reporter']
    lines, _, _ = _run(tmp_path, gw, calls, fns=REPORTER_FNS)
    assert gw.requests() == 2 and any("ended unexpectedly; restarting it" in x for x in lines)


def test_the_reporter_shares_one_private_header_file(tmp_path, gw):
    calls = [_write("pending"), 'sleep 1.5', _write("ready"), 'sleep 1.5', _write("stopped", "final"),
             'ls -l "$REG_HDR"']
    _, _, p = _run(tmp_path, gw, calls, fns=REPORTER_FNS)
    headers = list(tmp_path.glob("llmgw-reg.*"))
    assert len(headers) == 1 and oct(headers[0].stat().st_mode & 0o777) == "0o600"
    assert gw.requests() == 3


def test_write_registry_never_waits_for_the_network(tmp_path, gw):
    gw.set(200, delay=8)
    calls = ['t0=$(date +%s.%N)', _write("pending"), _write("ready"), _write("ready", "heartbeat", "1"),
             't1=$(date +%s.%N)', 'echo "QUEUE_SECONDS=$(python3 -c "print($t1 - $t0)")"', '_reg_stop_reporter']
    _, _, p = _run(tmp_path, gw, calls, fns=REPORTER_FNS)
    assert float(re.search(r"QUEUE_SECONDS=([0-9.]+)", p.stdout).group(1)) < 1.0


# ====================================================================== GROUP
HOLD_CURL = r"""#!/usr/bin/env python3
# A sender held BEFORE it transmits (curl has already read --data-binary): a record whose
# last_activity is 1 waits for TMPDIR/release-sender, then goes out with the real curl.
import json, os, sys, time
from pathlib import Path
args = sys.argv[1:]
root = Path(os.environ["TMPDIR"])
i = args.index("--data-binary") + 1
body = Path(args[i][1:]).read_bytes()
if json.loads(body).get("last_activity") == 1:
    held = root / "held.json"
    held.write_bytes(body)
    args[i] = "@" + str(held)
    (root / "sender-started").write_text(str(os.getpid()))
    for _ in range(400):
        if (root / "release-sender").exists():
            break
        time.sleep(0.05)
    else:
        sys.exit(28)
os.execv(REAL_CURL, ["curl"] + args)
"""


def _hold_curl(tmp):
    import shutil
    fake = tmp / "bin"
    fake.mkdir(exist_ok=True)
    shim = fake / "curl"
    shim.write_text(HOLD_CURL.replace("REAL_CURL", repr(shutil.which("curl"))))
    shim.chmod(0o700)
    return str(fake) + ":" + os.environ["PATH"]


WAIT_SENDER = ['for i in $(seq 1 100); do [ -f "$TMPDIR/sender-started" ] && break; sleep 0.05; done',
               'test -f "$TMPDIR/sender-started"']
SENDER_GONE = ('sp=$(cat "$TMPDIR/sender-started"); kill -0 "$sp" 2>/dev/null && echo SENDER_ALIVE '
               '|| echo SENDER_GONE')


def test_a_sender_whose_reporter_died_is_stopped_before_the_final_state(tmp_path, gw):
    """Review of de55696, finding 1 (the reviewer's reproduction): the reporter dies while
    its sender is held before transmitting; the final registration must stop that sender
    first, so the late `ready` never reaches the gateway."""
    calls = [_write("ready", "", "1")] + WAIT_SENDER + [
             'kill -KILL "$REG_REPORTER_PID"; wait "$REG_REPORTER_PID" 2>/dev/null || true',
             _write("stopped", "final"),
             'touch "$TMPDIR/release-sender"', 'sleep 2', SENDER_GONE]
    try:
        _, _, p = _run(tmp_path, gw, calls, fns=REPORTER_FNS, PATH=_hold_curl(tmp_path))
    finally:
        (tmp_path / "release-sender").touch()
    assert [a[1] for a in gw.arrivals()] == ["stopped"]
    assert "SENDER_GONE" in p.stdout


def test_a_restart_stops_the_dead_reporters_sender_first(tmp_path, gw):
    calls = [_write("ready", "", "1")] + WAIT_SENDER + [
             'kill -KILL "$REG_REPORTER_PID"; wait "$REG_REPORTER_PID" 2>/dev/null || true',
             _write("ready", "heartbeat", "2"),                 # restarts the reporter
             'touch "$TMPDIR/release-sender"', 'sleep 2.5', SENDER_GONE, '_reg_stop_reporter']
    try:
        lines, _, p = _run(tmp_path, gw, calls, fns=REPORTER_FNS, PATH=_hold_curl(tmp_path))
    finally:
        (tmp_path / "release-sender").touch()
    assert [(a[1], a[2]) for a in gw.arrivals()] == [("ready", "2")]   # never the held "1"
    assert "SENDER_GONE" in p.stdout and any("restarting it" in x for x in lines)


def test_a_group_that_is_not_ours_is_never_signalled(tmp_path, gw):
    """A recycled id: reporter.pid names a process group without this job's marker."""
    foreign = subprocess.Popen(["setsid", "sleep", "30"])
    try:
        calls = [_write("pending"), 'sleep 1', '_reg_stop_reporter',
                 f'echo {foreign.pid} > "$REG_OUTBOX/reporter.pid"', '_reg_stop_reporter',
                 f'kill -0 {foreign.pid} && echo FOREIGN_ALIVE']
        _, _, p = _run(tmp_path, gw, calls, fns=REPORTER_FNS)
        assert "FOREIGN_ALIVE" in p.stdout and foreign.poll() is None
    finally:
        foreign.kill()
        foreign.wait()


def test_a_reporter_that_cannot_start_costs_one_attempt_a_minute(tmp_path, gw):
    fake = tmp_path / "nosetsid"
    fake.mkdir()
    (fake / "setsid").write_text("#!/bin/sh\nexit 1\n")
    (fake / "setsid").chmod(0o700)
    calls = ['t0=$(date +%s.%N)', _write("pending"), 't1=$(date +%s.%N)',
             _write("ready"), _write("ready", "heartbeat", "3"), 't2=$(date +%s.%N)',
             'echo "FIRST=$(python3 -c "print($t1 - $t0)") NEXT=$(python3 -c "print($t2 - $t1)")"']
    lines, _, p = _run(tmp_path, gw, calls, fns=REPORTER_FNS, PATH=f"{fake}:{os.environ['PATH']}")
    first, nxt = map(float, re.search(r"FIRST=([0-9.]+) NEXT=([0-9.]+)", p.stdout).groups())
    assert first < 3.5 and nxt < 1.0
    assert len([x for x in lines if "reporter did not start" in x]) == 1 and gw.requests() == 0


# ====================================================================== RETRY
def test_an_undelivered_snapshot_is_retried_without_more_traffic(tmp_path, gw):
    """Review of de55696, finding 2 (the reviewer's reproduction): the first `ready` gets
    HTTP 500, the gateway recovers, and no further registry write happens."""
    gw.set(500)
    calls = [_write("ready"), 'sleep 1.5', f"""printf '{{"*": [200, 0]}}' > "{gw.ctl}\"""",
             'sleep 3', '_reg_stop_reporter']
    lines, _, _ = _run(tmp_path, gw, calls, fns=REPORTER_FNS, LLMGW_REG_BACKOFF_S=1)
    assert gw.requests() >= 2 and any("(recovered)" in x for x in lines)


def test_retries_never_come_faster_than_the_back_off(tmp_path, gw):
    gw.set(500)
    calls = [_write("ready"), 'sleep 4.5', '_reg_stop_reporter']
    _run(tmp_path, gw, calls, fns=REPORTER_FNS, LLMGW_REG_BACKOFF_S=2)
    times = [float(a[0]) for a in gw.arrivals()]
    assert 2 <= len(times) <= 3 and all(b - a >= 1.9 for a, b in zip(times, times[1:]))


def _fake_clock(tmp_path, *ms):
    """A `date` that answers +%s.%N and +%s from a queue of millisecond readings (one per
    call) and garbage for +%s%3N, so any use of %3N shows (uutils renders %3N wrongly)."""
    clock = tmp_path / "clock"
    clock.write_text("".join(f"{v}\n" for v in ms))
    return (f'date() {{ case "${{1:-}}" in +%s.%N|+%s) local v; v="$(head -n1 {clock})"; sed -i 1d {clock}; '
            f'if [ "$1" = "+%s" ]; then echo $(( v / 1000 )); '
            f'else printf "%d.%09d\\n" $(( v / 1000 )) $(( v % 1000 * 1000000 )); fi ;; '
            f'+%s%3N) echo 99999999999999 ;; *) command date "$@" ;; esac; }}')


def test_a_retry_waits_the_whole_back_off_from_the_end_of_the_failed_send(tmp_path, gw):
    """CI 2026-10-21 (b9c99cf, Python 3.11): a whole-second clock read BEFORE the send let a
    retry come ~1 s early (an attempt at x.993 s counted as x). The clock is in milliseconds and
    the back-off starts when the failed send ends. A fake clock pins the seconds boundary."""
    gw.set(500)
    # start 1000.000 s, failed send ends 1000.993; then three heartbeats; the last one sends
    calls = [_fake_clock(tmp_path, 1000000, 1000993, 1002500, 1002990, 1002993, 1003100)]
    for _ in range(4):
        calls += ['self_register ready heartbeat', 'echo "R=$_REG_RESULT"']
    _, _, p = _run(tmp_path, gw, ['_REG_RETRY_AFTER=0'] + calls, LLMGW_REG_BACKOFF_S=2)
    assert re.findall(r"R=(\w+)", p.stdout) == ["fail", "deferred", "deferred", "fail"]
    assert gw.requests() == 2


def test_a_reading_below_a_tenth_of_a_second_is_kept_exact(tmp_path, gw):
    """2026-10-21: uutils coreutils (this workstation) renders `date +%3N` wrongly when the
    fraction is below 0.1 s (1003.050 read as 1003.500), which let a retry go out early about
    one time in ten. The clock is taken from %s.%N."""
    gw.set(500)
    # failed send ends 1001.500 -> retry after 1003.500; 1003.050 must still be deferred
    calls = [_fake_clock(tmp_path, 1001400, 1001500, 1003050, 1003500, 1003600)]
    for _ in range(3):
        calls += ['self_register ready heartbeat', 'echo "R=$_REG_RESULT"']
    _, _, p = _run(tmp_path, gw, ['_REG_RETRY_AFTER=0'] + calls, LLMGW_REG_BACKOFF_S=2)
    assert re.findall(r"R=(\w+)", p.stdout) == ["fail", "deferred", "fail"]
    assert gw.requests() == 2


def test_a_new_state_supersedes_a_pending_retry_at_once(tmp_path, gw):
    gw.set(200, 0, pending=[500, 0])
    calls = [_write("pending"), 'sleep 1.5', 't0=$(date +%s.%N)', _write("ready"), 'sleep 2',
             'echo "T0=$t0"', '_reg_stop_reporter']
    _, _, p = _run(tmp_path, gw, calls, fns=REPORTER_FNS, LLMGW_REG_BACKOFF_S=60)
    t0 = float(re.search(r"T0=([0-9.]+)", p.stdout).group(1))
    got = gw.arrivals()
    assert [a[1] for a in got] == ["pending", "ready"] and float(got[1][0]) - t0 < 1.6


# ===================================================================== ENGINE
def test_a_non_append_engine_writer_cannot_erase_registration_lines(tmp_path, gw):
    """The engine log is written at its own offset (no O_APPEND); registration lines live
    in REG_LOG, and nothing of them goes into the engine log."""
    engine = tmp_path / "engine.log"
    writer = subprocess.Popen([sys.executable, "-c",
                               "import sys, time\nf = open(sys.argv[1], 'w')\n"
                               "for i in range(400):\n    f.write('engine line %d\\n' % i); f.flush(); time.sleep(0.005)\n",
                               str(engine)])
    gw.set(401)
    try:
        lines, _, _ = _run(tmp_path, gw, ['self_register ready'] * 5, LLMGW_REG_BACKOFF_S=0)
    finally:
        writer.wait()
    assert len(lines) == 5 and all("FAILED curl=0 http=401" in x for x in lines)
    text = engine.read_text()
    assert "register" not in text and "curl" not in text and text.count("engine line") == 400


# ===================================================================== CALLERS
def test_callers_pass_the_kind_of_registration():
    assert re.search(r'write_registry "ready" "\$\{now\}" heartbeat', WORKER_PBS)
    assert 'write_registry "${final_state}" null final' in WORKER_PBS
    wr = _fn("write_registry")
    assert '_reg_stop_reporter\n        self_register "${state}" final' in wr
    assert '_reg_enqueue "${state}" "${kind}"' in wr
    assert 'REG_LOG="$(dirname "${VLLM_LOG}")/worker_${PBS_JOBID%%.*}.register.log"' in WORKER_PBS
    assert "2>>\"${VLLM_LOG" not in _function(WORKER_PBS, "self_register")
    on_exit = _function(WORKER_PBS, "on_exit")
    assert 'rm -rf "${REG_OUTBOX}"' in on_exit and 'rm -f "${REG_HDR:-}"' in on_exit


def test_worker_multi_is_unchanged_for_course():
    old = subprocess.run(["git", "-C", str(REPO), "show", "v0.5.6:pbs/worker_multi.pbs"], capture_output=True,
                         text=True, check=True).stdout
    assert (REPO / "pbs" / "worker_multi.pbs").read_text() == old
