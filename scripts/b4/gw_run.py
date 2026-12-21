#!/usr/bin/env python3
"""B4 harness: run ONE real gateway process against a fake cluster (docs/B4_LOAD_FAILURE.md).

The gateway code is the branch's own, unmodified; only what leaves the process for the cluster
is replaced, as tests/conftest.py does for the suite:

  * SSHMaster: nothing reaches a cluster. `true` (the promotion round trip) succeeds; the
    `qstat -x -f -F json <jid>` that releases uncertain slots on job evidence reads the job
    states from --jobs (a JSON file the driver edits); anything else fails (rc 255);
  * WorkerRegistry: one ready, priority-scheduling worker per fake model, owned by the
    provider group (or by the caller's own group for groups outside the scheme), whose
    "forward" is the fake engine's local port;
  * the scheme's nightly eligibility re-check (it asks the real cluster heads) does not run.

Refuses to start unless HOME is a B4 scratch home (a `.b4-scratch` marker; never the real one: the role file,
tokens, usage ledger and portal sessions all default under it), every configured path lies
under that home, and [postgres] dsn is the disposable test database on 127.0.0.1:55439
(LLMGW_TEST_DB_DISPOSABLE=1).
"""
import argparse
import json
import logging
import os
import pwd
import sys
from pathlib import Path
from urllib.parse import urlparse

TEST_DB = ("127.0.0.1", 55439)


def _refuse(why: str):
    sys.exit(f"gw_run: refusing to start: {why}")


def _guard(cfg, home: Path):
    real = Path(pwd.getpwuid(os.getuid()).pw_dir).resolve()
    if home == real or not (home / ".b4-scratch").is_file():
        _refuse(f"HOME={home} is not a B4 scratch home (no .b4-scratch marker)")
    if os.environ.get("LLMGW_TEST_DB_DISPOSABLE") != "1":
        _refuse("LLMGW_TEST_DB_DISPOSABLE=1 is not set")
    u = urlparse(cfg.postgres_dsn)
    if (u.hostname, u.port) != TEST_DB or u.password:
        _refuse("[postgres] dsn is not the disposable test database (127.0.0.1:55439, no password)")
    for name in ("failover_role_file", "tokens_file", "models_dir", "groups_dir", "portal_sessions_db",
                 "usage_db_path", "worker_registration_secret_file"):
        v = getattr(cfg, name, "")
        if v and home not in Path(str(v)).expanduser().resolve().parents:
            _refuse(f"{name}={v} is outside {home}")
    hh = (getattr(getattr(cfg, "priority", None), "history_host", "") or "").rsplit(":", 1)[0]
    if hh and hh != "127.0.0.1":
        _refuse("priority.history_host must be the B4 history proxy on 127.0.0.1")
    if cfg.failover_peer_health_url and urlparse(cfg.failover_peer_health_url).hostname != "127.0.0.1":
        _refuse("the failover peer must be another B4 gateway on 127.0.0.1")
    if cfg.bind_host != "127.0.0.1":
        _refuse("bind_host must be 127.0.0.1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--engines", required=True, help='JSON {"served": port}')
    ap.add_argument("--jobs", required=True, help="JSON file {jobid: PBS state} the driver edits")
    ap.add_argument("--provider", default="gateway-admin")
    ap.add_argument("--scheme-group", default="scheme-users")
    a = ap.parse_args()

    home = Path(os.environ["HOME"]).resolve()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gateway"))
    from llm_gateway import config as cfg_mod
    from llm_gateway import enrolment
    from llm_gateway import main as gw
    from llm_gateway import ssh as ssh_mod
    from llm_gateway import workers as wk

    cfg = cfg_mod.load(a.config)
    _guard(cfg, home)
    engines = {k: int(v) for k, v in json.loads(a.engines).items()}
    jobs_file = Path(a.jobs)

    async def _start(self): pass
    async def _stop(self): pass
    async def _check(self): return True
    async def _alive(self): return None
    async def _noop(self, *x, **k): return None

    async def _exec(self, argv, **kw):
        if list(argv) == ["true"]:
            return 0, "", ""
        text = " ".join(map(str, argv))
        if "qstat -x -f -F json" in text:
            jid = text.split("qstat -x -f -F json", 1)[1].split()[0]
            states = json.loads(jobs_file.read_text() or "{}")
            if jid not in states:
                return 0, "__ERR__=qstat: Unknown Job Id\n__RC__=153\n", ""
            return 0, json.dumps({"Jobs": {f"{jid}.b4": {"job_state": states[jid]}}}) + "\n__RC__=0\n", ""
        return 255, "", "b4: no cluster"

    for name, fn in (("start", _start), ("stop", _stop), ("check", _check), ("ensure_alive", _alive),
                     ("exec_remote", _exec), ("open_forward", _noop), ("cancel_forward", _noop)):
        setattr(ssh_mod.SSHMaster, name, fn)

    def _worker(served: str, group: str) -> "wk.WorkerInfo":
        return wk.WorkerInfo(jobid=f"9{engines[served]}", model=served, served_model_name=served,
                             host="localhost", port=engines[served], state="ready",
                             started_at="2026-10-23T00:00:00", last_activity=None, idle_timeout_minutes=0,
                             group=group, priority_scheduling=True)

    async def find_ready(self, served, group=None, shared=None):
        if served not in engines:
            return None
        if group == a.scheme_group or (shared and a.provider in shared and group != a.provider
                                       and group not in cfg.admission_opt_out_groups):
            return _worker(served, a.provider)
        return _worker(served, group or a.provider)

    async def open_forward(self, served, w):
        return wk.LocalForward(local_port=engines[served], served_name=served, worker=w)

    async def refresh(self, *, force=False):
        return {}

    async def ensure_ready(self, spec, group):
        return await open_forward(self, spec.served_name, _worker(spec.served_name, group))

    async def no_eligibility(*_a, **_k):           # the nightly AD re-check needs the real heads
        return None
    enrolment.eligibility_loop = no_eligibility

    wk.WorkerRegistry.find_ready = find_ready
    wk.WorkerRegistry._open_forward = open_forward
    wk.WorkerRegistry.refresh = refresh
    wk.WorkerRegistry.ensure_ready = ensure_ready

    level = os.environ.get("LLM_GATEWAY_LOG_LEVEL", "info")
    logging.basicConfig(level=level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    app = gw.build_app(cfg)
    gw.serve(app, cfg, log_level=level)


if __name__ == "__main__":
    main()
