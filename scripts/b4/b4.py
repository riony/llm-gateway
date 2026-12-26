#!/usr/bin/env python3
"""B4 isolated load and failure run (docs/B4_LOAD_FAILURE.md).

Two real gateway processes of this branch (A active, B passive standby with failover armed
against A) on 127.0.0.1, a fake SGLang engine, and a FRESH database in the disposable test
Postgres (llmgw-b2s-testpg, 127.0.0.1:55439). Nothing reaches a cluster, a production gateway
or the replica. Each scenario records what it measured and whether its criteria held; the
whole record goes to --out as JSON (no tokens, no DSN credentials -- the test DSN has none).

    LLMGW_TEST_DB_DISPOSABLE=1 gateway/.venv/bin/python scripts/b4/b4.py --run-dir DIR --out FILE.json
"""
import argparse
import asyncio
import json
import os
import random
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

import httpx

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "gateway"))
from llm_gateway import scheme as sch                      # noqa: E402
from llm_gateway.db import scheme as store                  # noqa: E402
from llm_gateway.db import slots as slot_store              # noqa: E402
from llm_gateway.tokens import TokenStore                   # noqa: E402

PG_ADMIN = "postgresql://postgres@127.0.0.1:55439/postgres"
TEST_PG_PORT = 55439
CONTAINER = "llmgw-b2s-testpg"
PORT_A, PORT_B, PORT_E = 18601, 18602, 18701
PORT_H = 18702                      # B's history reads (priority.history_host) go through HistoryProxy
MODEL = "b4-small"
VICTIM_USAGE = 100000                                # tokens the engine reports for each killed request
PY = sys.executable
SCHEME = dict(poll_seconds=5, max_disconnected_seconds=60, renew=5, holder_dead=15)
AFTER_RESUME_S = 75                 # >= shared interval + a pass + the other gateway's audit interval
FAILOVER = dict(promote_after=10, demote_after=10, interval=2)


# The gateways' uvicorn closes idle keep-alive connections after 5 s, httpx keeps them for 5 s
# by default: a request on a connection idle ~5 s can meet the server's close and fail with an
# empty ReadError before any response (reproduced against a bare uvicorn, 10 in 720). That is
# every HTTP client's race, not the gateway's; the run's clients expire idle connections first.
KEEPALIVE_S = 4.0


def client(max_connections: int = 100, **kw) -> httpx.AsyncClient:
    return httpx.AsyncClient(limits=httpx.Limits(max_connections=max_connections, max_keepalive_connections=100,
                                                 keepalive_expiry=KEEPALIVE_S), **kw)


def pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))], 4)


def summary(xs):
    return {"n": len(xs), "p50": pct(xs, 50), "p95": pct(xs, 95), "p99": pct(xs, 99),
            "max": round(max(xs), 4) if xs else None}


# ------------------------------------------------------------------ environment
class Env:
    def __init__(self, run_dir: Path):
        self.dir = run_dir
        self.db = f"llmgw_b4_{time.strftime('%Y%m%d_%H%M%S')}"
        self.dsn = f"postgresql://postgres@127.0.0.1:55439/{self.db}"
        self.procs: dict[str, subprocess.Popen] = {}
        self.jobs = run_dir / "jobs.json"
        self.engine_log = run_dir / "engine.jsonl"
        self.tokens: list[tuple[str, str]] = []      # (account_id, token)
        self.legacy: dict[str, str] = {}

    def home(self, name):
        return self.dir / f"home-{name}"

    def write_files(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        self.jobs.write_text(json.dumps({f"9{PORT_E}": "R"}))
        model = f"""
[model]
name = "{MODEL}"
[backend]
name = "sglang"
[pbs]
walltime = "12:00:00"
[backend_args]
tensor_parallel_size = 1
[gateway]
served_model_name = "{MODEL}"
idle_timeout_minutes = 0
scheme_routes = ["v1/chat/completions", "v1/completions"]
"""
        groups = {
            "gateway-admin": f"""
[group]
name = "gateway-admin"
pbs_project = "b4"
queue = "SCHEDULER_QUEUE"
[serving]
models = ["{MODEL}"]
shared_with = ["scheme-users"]
""",
            "scheme-users": f"""
[group]
name = "scheme-users"
pbs_project = "b4"
queue = "SCHEDULER_QUEUE"
[serving]
models = []
routed_models = ["{MODEL}"]
shares_workers_with = ["gateway-admin"]
""",
            "sc-b4": f"""
[group]
name = "sc-b4"
pbs_project = "b4sc"
queue = "SCHEDULER_QUEUE"
[serving]
models = ["{MODEL}"]
""",
        }
        for name, port, passive in (("a", PORT_A, False), ("b", PORT_B, True)):
            h = self.home(name)
            (h / ".config/llm-gateway").mkdir(parents=True, exist_ok=True)
            (h / ".b4-scratch").write_text("B4 scratch home (scripts/b4)\n")
            (h / "models").mkdir(exist_ok=True)
            (h / "groups").mkdir(exist_ok=True)
            (h / "models" / f"{MODEL}.toml").write_text(model)
            for g, body in groups.items():
                (h / "groups" / f"{g}.toml").write_text(body)
            history = f'history_host = "127.0.0.1:{PORT_H}"' if name == "b" else ""
            failover = "" if not passive else f"""
[failover]
peer_health_url = "http://127.0.0.1:{PORT_A}/health"
promote_after_seconds = {FAILOVER['promote_after']}
demote_after_seconds = {FAILOVER['demote_after']}
check_interval_seconds = {FAILOVER['interval']}
"""
            (h / "config.toml").write_text(f"""
[gateway]
bind_host = "127.0.0.1"
bind_port = {port}
passive = {str(passive).lower()}
gateway_id = "b4-{name}.1"
graceful_shutdown_seconds = 20
admission_control = "enforce"
admission_opt_out_groups = ["sc-b4"]
config_reload_seconds = 5
portal_sessions_db = "{h}/.config/llm-gateway/portal-sessions.db"

[cluster]
host = "b4.invalid"
user = "b4"
ssh_master_path = "{h}/ssh-never.sock"

[auth]
tokens_file = "{h}/.config/llm-gateway/tokens.json"

[models]
dir = "{h}/models"

[groups]
dir = "{h}/groups"

[postgres]
dsn = "{self.dsn}"
registry_mode = "off"
submit_lease_mode = "off"

[priority]
mode = "enforce"
groups = ["gateway-admin", "scheme-users"]
models = ["{MODEL}"]
{history}

[scheme]
enabled = true
group = "scheme-users"
poll_seconds = {SCHEME['poll_seconds']}
max_disconnected_seconds = {SCHEME['max_disconnected_seconds']}
concurrency = "enforce"
concurrency_renew_seconds = {SCHEME['renew']}
concurrency_holder_dead_seconds = {SCHEME['holder_dead']}

[scheme.clusters.PBS_SERVER]
via = "admin"
drop_dir = "/b4/drop"
probe = "/b4/llmgw-scheme-probe"
{failover}""")
        # legacy tokens: one store, copied to both homes (the production sync does the same)
        ts = TokenStore(self.home("a") / ".config/llm-gateway/tokens.json")
        for user, group, role in (("b4admin", "gateway-admin", "owner"), ("b4member", "gateway-admin", "member"),
                                  ("b4student", "sc-b4", "member")):
            tok, _ = ts.issue(user, label="b4", group=group, role=role, actor="b4")
            self.legacy[user] = tok
        (self.home("b") / ".config/llm-gateway/tokens.json").write_bytes(
            (self.home("a") / ".config/llm-gateway/tokens.json").read_bytes())

    def _env(self, name):
        e = {k: v for k, v in os.environ.items() if not k.startswith(("PG", "LLM_GATEWAY"))}
        e.update(HOME=str(self.home(name)), LLMGW_TEST_DB_DISPOSABLE="1", PYTHONUNBUFFERED="1")
        return e

    def start_engine(self):
        self.procs["e"] = subprocess.Popen(
            [PY, str(REPO / "scripts/b4/fake_engine.py"), "--port", str(PORT_E), "--served", MODEL,
             "--slots", "64", "--tps", "200", "--log", str(self.engine_log)],
            stdout=open(self.dir / "engine.out", "a"), stderr=subprocess.STDOUT, start_new_session=True)

    def start_gw(self, name):
        h = self.home(name)
        self.procs[name] = subprocess.Popen(
            [PY, str(REPO / "scripts/b4/gw_run.py"), "--config", str(h / "config.toml"),
             "--engines", json.dumps({MODEL: PORT_E}), "--jobs", str(self.jobs)],
            env=self._env(name), cwd=str(h), stdout=open(self.dir / f"gw-{name}.log", "a"),
            stderr=subprocess.STDOUT, start_new_session=True)

    def signal(self, name, sig):
        os.kill(self.procs[name].pid, sig)

    def stop_all(self):
        for name, p in self.procs.items():
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGCONT)
                    os.killpg(p.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for p in self.procs.values():
            try:
                p.wait(30)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)

    def role_file_ok(self):
        real = Path(os.path.expanduser("~")).joinpath(".config/llm-gateway/role")
        return real.read_text().strip() if real.exists() else None

    # -- s_handover: gateway B as systemd-style units @a/@b, driven by the REAL llm-gateway-ctl
    def stop_gw(self, name):
        p = self.procs.get(name)
        if p is not None and p.poll() is None:
            os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(60)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)

    def unit_files(self):
        """B's process as units llm-gateway@a/@b for scripts/b4/fake_systemctl.py."""
        h = self.home("b")
        units = {}
        for inst in ("a", "b"):
            units[f"llm-gateway@{inst}"] = {
                "argv": [PY, str(REPO / "scripts/b4/gw_run.py"), "--config", str(h / "config.toml"),
                         "--engines", json.dumps({MODEL: PORT_E}), "--jobs", str(self.jobs)],
                "env": {**self._env("b"), "LLM_GATEWAY_INSTANCE": inst}, "cwd": str(h),
                "log": str(self.dir / f"gw-b-unit-{inst}.log")}
        (self.dir / "units.json").write_text(json.dumps(units))
        return self.dir / "units.json", self.dir / "unit-state.json"

    def ctl_env(self, timeout_s):
        units, state = self.unit_files()
        e = {k: v for k, v in os.environ.items() if not k.startswith(("PG", "LLM_GATEWAY", "LLMGW_"))}
        e.update(HOME=str(self.home("b")), LLMGW_SYSTEMCTL=str(REPO / "scripts/b4/fake_systemctl.py"),
                 LLMGW_SCHEME="http", LLMGW_PORT=str(PORT_B), LLMGW_CTL_POLL="1",
                 LLMGW_INSTANCE_DIR=str(self.home("b") / ".config/llm-gateway/instances"),
                 LLMGW_HANDOVER_TIMEOUT=str(int(timeout_s)), B4_UNITS=str(units), B4_UNIT_STATE=str(state))
        return e

    async def ctl(self, *args, timeout_s=60):
        """The real scripts/ops/llm-gateway-ctl against the fake systemctl (never the real one)."""
        env = self.ctl_env(timeout_s)
        assert env["LLMGW_SYSTEMCTL"].endswith("scripts/b4/fake_systemctl.py")
        p = await asyncio.create_subprocess_exec("bash", str(REPO / "scripts/ops/llm-gateway-ctl"), *args, env=env,
                                                 stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        out, _ = await asyncio.wait_for(p.communicate(), timeout_s + 120)
        return p.returncode, out.decode(errors="replace")

    def unit_pids(self):
        try:
            st = json.loads((self.dir / "unit-state.json").read_text())
        except (OSError, ValueError):
            return {}
        return {k: v.get("pid") for k, v in st.items() if k.startswith("llm-gateway@")}

    def units_stop(self):
        env = self.ctl_env(30)
        for inst in ("a", "b"):
            subprocess.run([PY, env["LLMGW_SYSTEMCTL"], "--user", "stop", f"llm-gateway@{inst}"], env=env,
                           timeout=90, capture_output=True)
        for pid in self.unit_pids().values():          # belt and braces: nothing outlives the run
            try:
                os.killpg(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, TypeError):
                pass


def psql(sql: str, db: str = "postgres") -> str:
    r = subprocess.run(["docker", "exec", CONTAINER, "psql", "-U", "postgres", "-d", db, "-tAc", sql],
                       capture_output=True, text=True, timeout=30)
    if r.returncode:
        raise RuntimeError(r.stderr.strip()[:300])
    return r.stdout.strip()


async def wait_health(port, timeout=60, want=None):
    t0 = time.time()
    async with client(timeout=3) as c:
        while time.time() - t0 < timeout:
            try:
                r = await c.get(f"http://127.0.0.1:{port}/health")
                if r.status_code == 200 and (want is None or want(r.json())):
                    return r.json()
            except Exception:
                pass
            await asyncio.sleep(0.5)
    raise RuntimeError(f"gateway on {port} not healthy in {timeout}s")


async def health(port):
    async with client(timeout=3) as c:
        return (await c.get(f"http://127.0.0.1:{port}/health")).json()


# ------------------------------------------------------------------ provisioning
async def provision(env: Env, n: int) -> dict:
    t0 = time.time()
    body = "B4 synthetic acceptable use policy"
    await store.add_aup_version(env.dsn, "b4", body, actor="b4")
    await store.activate_aup(env.dsn, "b4", actor="b4")
    sha = store.aup_sha256(body)
    sem = asyncio.Semaphore(16)

    async def one(i):
        user = f"b4u{i:05d}"
        tok = sch.new_token()
        code, sess = f"code-{i}", f"sess-{i}"
        async with sem:
            await store.invite(env.dsn, user, actor="b4")
            await store.create_challenge(env.dsn, code_hash=sch.token_hash(code), session_hash=sch.token_hash(sess),
                                         username=user, purpose="register", ttl_seconds=600, per_session_hour=6)
            r = await store.complete_enrolment(
                env.dsn, code_hash=sch.token_hash(code), session_hash=sch.token_hash(sess), cluster="cluster1",
                attested_uid=200000 + i, username=user, issuer="b4.invalid", subject=f"b4-subject-{i}", sid=None,
                aup_version="b4", aup_sha256_=sha, invitations_required=True,
                new_token_hash=sch.token_hash(tok), new_token_prefix=sch.token_prefix(tok), token_days=30)
        return r["account_id"], tok
    env.tokens = await asyncio.gather(*(one(i) for i in range(n)))
    return {"accounts": n, "seconds": round(time.time() - t0, 1)}


# ------------------------------------------------------------------ traffic
class Recorder:
    def __init__(self):
        self.rows = []

    def add(self, **kw):
        self.rows.append(kw)

    def of(self, **match):
        return [r for r in self.rows if all(r.get(k) == v for k, v in match.items())]


def body(acct, tokens=16, stream=False, usage=None, completions=False):
    marks = f"b4acct={acct} b4tok={tokens}" + (f" b4usage={usage}" if usage else "")
    if completions:
        return {"model": MODEL, "prompt": marks, "max_tokens": tokens, "stream": stream}
    return {"model": MODEL, "messages": [{"role": "user", "content": marks}], "max_tokens": tokens, "stream": stream}


async def call(client, port, token, payload, rec: Recorder, kind, timeout=60.0, **tags):
    path = "/v1/completions" if "prompt" in payload else "/v1/chat/completions"
    t0 = time.time()
    ttft, status, err, done = None, None, None, False
    try:
        if payload.get("stream"):
            async with client.stream("POST", f"http://127.0.0.1:{port}{path}", json=payload, timeout=timeout,
                                      headers={"Authorization": f"Bearer {token}"}) as r:
                status = r.status_code
                async for line in r.aiter_lines():
                    if ttft is None and line.startswith("data:"):
                        ttft = time.time() - t0
                    if line.strip() == "data: [DONE]":
                        done = True
        else:
            r = await client.post(f"http://127.0.0.1:{port}{path}", json=payload, timeout=timeout,
                                  headers={"Authorization": f"Bearer {token}"})
            status, done = r.status_code, r.status_code == 200
            if status != 200:
                err = r.text[:160]
    except Exception as e:
        err = f"{type(e).__name__}: {str(e)[:120]}"
    rec.add(kind=kind, port=port, status=status, t0=t0, latency=time.time() - t0, ttft=ttft, done=done,
            err=err, stream=bool(payload.get("stream")), got_status=status is not None, **tags)


async def poisson(rate, duration, make, stop: asyncio.Event | None = None):
    """Poisson arrivals on an absolute schedule (sleep overheads do not slow the rate)."""
    tasks, t0 = [], time.time()
    at = t0 + random.expovariate(rate)
    while at < t0 + duration and not (stop and stop.is_set()):
        await asyncio.sleep(max(0.0, at - time.time()))
        tasks.append(asyncio.create_task(make()))
        at += random.expovariate(rate)
    await asyncio.gather(*tasks)
    return len(tasks)


def engine_rows(env: Env, since: float = 0.0):
    out = []
    if env.engine_log.exists():
        for line in env.engine_log.read_text().splitlines():
            r = json.loads(line)
            if (r.get("arrive") or 0) >= since:
                out.append(r)
    return out


def overlaps(rows):
    """Accounts with two requests at the engine at once (arrival inside another's run)."""
    by = {}
    for r in rows:
        if r.get("acct") and not r["acct"].startswith("legacy"):
            by.setdefault(r["acct"], []).append((r["arrive"], r["end"] or float("inf"), r["rid"]))
    bad = []
    for acct, iv in by.items():
        iv.sort()
        for (a0, a1, ra), (b0, b1, rb) in zip(iv, iv[1:]):
            if b0 < a1:
                bad.append({"acct": acct, "first": ra, "second": rb, "overlap_s": round(a1 - b0, 3)})
    return bad


def unexplained_429s(rec: Recorder, rows) -> list:
    """429s for which the same account had no other request open while this one was: the
    acquire happens somewhere inside the request's own interval, so another request of the
    account must overlap that interval (whichever was sent first; a slow gateway can let a
    later request acquire first)."""
    busy = [r for r in rec.rows if r.get("acct")]

    def explained(r):
        return any(o is not r and o["acct"] == r["acct"] and o["t0"] <= r["t0"] + r["latency"]
                   and o["t0"] + o["latency"] >= r["t0"] for o in busy)
    return [r for r in rows if r["status"] == 429 and not explained(r)]


def describe_429s(rec: Recorder, bad) -> list:
    """For the record: each unexplained 429 and the account's nearest other request."""
    out = []
    for r in bad[:10]:
        others = [o for o in rec.rows if o is not r and o.get("acct") == r["acct"]]
        gap = min((min(abs(o["t0"] - r["t0"]), abs(o["t0"] + o["latency"] - r["t0"])) for o in others), default=None)
        out.append({"port": r["port"], "latency_s": round(r["latency"], 3), "nearest_other_s": gap and round(gap, 3),
                    "others": len(others)})
    return out


async def slot_rows(env):
    return await slot_store.list_slots(env.dsn)


async def wait_slots_empty(env, timeout=40):
    t0 = time.time()
    while time.time() - t0 < timeout:
        rows = await slot_rows(env)
        if not rows:
            return round(time.time() - t0, 1)
        await asyncio.sleep(0.5)
    return None


# ------------------------------------------------------------------ scenarios
async def s_load(env: Env, duration: float, rate: float) -> dict:
    """50 req/s of scheme traffic over 2,000 accounts (80 % to A, 20 % to the standby B),
    half streamed; legacy and opted-out (course-101-like) traffic beside it; a same-account
    collision probe every 2 s that sends one account to BOTH gateways at once."""
    rec, t_start = Recorder(), time.time()
    pg_peak = {"max": 0}
    stop = asyncio.Event()
    async with client(400) as c:
        async def scheme_one():
            acct, tok = random.choice(env.tokens)
            port = PORT_A if random.random() < 0.8 else PORT_B
            await call(c, port, tok, body(acct, random.randint(8, 40), random.random() < 0.5,
                                          completions=random.random() < 0.2), rec, "scheme", acct=acct)

        async def legacy_one():
            await call(c, PORT_A, env.legacy["b4member"], body("legacy-m", 16, random.random() < 0.5), rec, "legacy")

        async def sc_one():
            await call(c, PORT_A, env.legacy["b4student"], body("legacy-sc", 16), rec, "optout")

        async def collision():
            acct, tok = random.choice(env.tokens)
            await asyncio.gather(call(c, PORT_A, tok, body(acct, 120, True), rec, "collision", pair=acct, acct=acct),
                                 call(c, PORT_B, tok, body(acct, 120, True), rec, "collision", pair=acct, acct=acct))

        async def pg_sampler():
            while not stop.is_set():
                try:
                    n = int(psql(f"select count(*) from pg_stat_activity where datname = '{env.db}'"))
                    pg_peak["max"] = max(pg_peak["max"], n)
                except Exception:
                    pass
                await asyncio.sleep(1)
        sampler = asyncio.create_task(pg_sampler())
        sent = await asyncio.gather(poisson(rate, duration, scheme_one), poisson(5, duration, legacy_one),
                                    poisson(2, duration, sc_one), poisson(0.5, duration, collision))
        stop.set()
        await sampler
    drained = await wait_slots_empty(env)
    sch_rows = rec.of(kind="scheme")
    by_status = {}
    for r in rec.rows:
        by_status.setdefault(r["kind"], {}).setdefault(str(r["status"] or r["err"]), 0)
        by_status[r["kind"]][str(r["status"] or r["err"])] += 1
    pairs = {}
    for r in rec.of(kind="collision"):
        pairs.setdefault(r["pair"], []).append(r["status"])
    pair_outcomes = {}
    for v in pairs.values():
        k = "+".join(sorted(map(str, v)))
        pair_outcomes[k] = pair_outcomes.get(k, 0) + 1
    eng = engine_rows(env, t_start)
    ov = overlaps(eng)
    ok200 = [r for r in sch_rows if r["status"] == 200]
    achieved = len(sch_rows) / duration
    s5 = sum(v for k, v in by_status.get("scheme", {}).items() if not k.startswith(("200", "429")))
    unexplained_429 = unexplained_429s(rec, sch_rows)
    res_429 = len([r for r in sch_rows if r["status"] == 429])
    res = {
        "duration_s": duration, "target_rate": rate, "scheme_sent": sent[0], "achieved_rate": round(achieved, 1),
        "status": by_status, "collision_pairs": pair_outcomes,
        "scheme_latency_s": summary([r["latency"] for r in ok200 if not r["stream"]]),
        "scheme_ttft_s": summary([r["ttft"] for r in ok200 if r["stream"] and r["ttft"]]),
        "legacy_latency_s": summary([r["latency"] for r in rec.of(kind="legacy") if r["status"] == 200]),
        "engine_wait_s": summary([r["start"] - r["arrive"] for r in eng if r.get("start")]),
        "engine_requests": len(eng), "engine_overlaps": ov[:10], "engine_overlap_count": len(ov),
        "pg_connections_peak": pg_peak["max"], "slots_drained_after_s": drained,
        "scheme_429": res_429, "scheme_429_unexplained": len(unexplained_429),
        "scheme_429_unexplained_detail": describe_429s(rec, unexplained_429),
        "client_errors": [{"port": r["port"], "stream": r["stream"], "err": r["err"], "latency_s": round(r["latency"], 3),
                           "status_seen": r["got_status"], "ttft_s": r["ttft"] and round(r["ttft"], 3)}
                          for r in rec.rows if r["status"] is None][:20],
    }
    res["criteria"] = {
        "achieved_rate_within_3_sigma": len(sch_rows) >= rate * duration - 3 * (rate * duration) ** 0.5,
        "scheme_no_5xx_or_errors": s5 == 0,
        "scheme_429_only_while_account_busy": not unexplained_429,
        "legacy_all_200": set(by_status.get("legacy", {})) == {"200"},
        "optout_all_200": set(by_status.get("optout", {})) == {"200"},
        "collisions_never_both_served": "200+200" not in pair_outcomes,
        "no_engine_overlap": not ov,
        "slots_drained": drained is not None,
    }
    return res


async def s_revocation(env: Env, n: int = 20) -> dict:
    """Revoke / suspend / close accounts while both gateways are polled with their tokens:
    the time until each gateway refuses them (bound: poll_seconds + one refresh)."""
    picks = random.sample(env.tokens, n + 10)
    out = {"revoke": [], "suspend": [], "close": []}
    async with client(timeout=3) as c:
        async def probe(port, tok, t_cut, ok_codes=(200,)):
            later_ok, first_refusal = 0, None
            t_end = t_cut + 20
            while time.time() < t_end:
                try:
                    r = await c.get(f"http://127.0.0.1:{port}/v1/models", headers={"Authorization": f"Bearer {tok}"})
                    code = r.status_code
                except Exception:
                    code = None
                if code in (401, 403):
                    if first_refusal is None:
                        first_refusal = time.time() - t_cut
                elif code in ok_codes and first_refusal is not None:
                    later_ok += 1                         # served again after a refusal: not monotonic
                if first_refusal is not None and time.time() - t_cut > first_refusal + 2:
                    break
                await asyncio.sleep(0.05)
            return first_refusal, later_ok

        for i, (acct, tok) in enumerate(picks):
            kind = "revoke" if i < n else ("suspend" if i < n + 5 else "close")
            for port in (PORT_A, PORT_B):                 # usable on both first
                r = await c.get(f"http://127.0.0.1:{port}/v1/models", headers={"Authorization": f"Bearer {tok}"})
                assert r.status_code == 200, (port, r.status_code, r.text[:200])
            if kind == "revoke":
                await store.revoke_token(env.dsn, actor="b4", reason="b4 revocation test", account_id=acct)
            elif kind == "suspend":
                await store.set_suspension(env.dsn, acct, "administrative", "b4 test", actor="b4")
            else:
                await store.close_account(env.dsn, acct, actor="b4", reason="b4 test")
            t_cut = time.time()
            (fa, la), (fb, lb) = await asyncio.gather(probe(PORT_A, tok, t_cut), probe(PORT_B, tok, t_cut))
            out[kind].append({"a_s": round(fa, 2) if fa is not None else None,
                              "b_s": round(fb, 2) if fb is not None else None, "served_after_refusal": la + lb})
            await asyncio.sleep(random.uniform(0, 1))
    revoked = {a for a, _t in picks}
    env.tokens = [(a, t) for a, t in env.tokens if a not in revoked]
    allv = [x[k] for v in out.values() for x in v for k in ("a_s", "b_s")]
    bound = SCHEME["poll_seconds"] + 2.0
    res = {"bound_s": bound, "propagation_s": {k: {"a": summary([x["a_s"] for x in v if x["a_s"] is not None]),
                                                     "b": summary([x["b_s"] for x in v if x["b_s"] is not None])}
                                                for k, v in out.items()}}
    res["criteria"] = {
        "every_change_refused_on_both": all(x is not None for x in allv),
        "within_bound": all(x is not None and x <= bound for x in allv),
        "monotonic": all(x["served_after_refusal"] == 0 for v in out.values() for x in v),
    }
    return res


class HistoryProxy:
    """B's shared-history reads go through this TCP proxy to the test Postgres, so a scenario
    can cut ONLY them (history readiness): no container, network rule, other connection or
    B's own writes are touched."""

    def __init__(self, listen_port: int, target_port: int):
        self.listen_port, self.target_port = listen_port, target_port
        self.blocked = False
        self.conns: set = set()
        self.server = None

    async def start(self):
        self.server = await asyncio.start_server(self._handle, "127.0.0.1", self.listen_port)

    async def _handle(self, reader, writer):
        if self.blocked:
            writer.close()
            return
        try:
            ur, uw = await asyncio.open_connection("127.0.0.1", self.target_port)
        except OSError:
            writer.close()
            return
        pair = (writer, uw)
        self.conns.add(pair)

        async def pipe(r, w):
            try:
                while True:
                    data = await r.read(65536)
                    if not data:
                        break
                    w.write(data)
                    await w.drain()
            except Exception:
                pass
            finally:
                w.close()
        await asyncio.gather(pipe(reader, uw), pipe(ur, writer))
        self.conns.discard(pair)

    def block(self):
        self.blocked = True
        for a, b in list(self.conns):
            a.close()
            b.close()

    def unblock(self):
        self.blocked = False

    async def stop(self):
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()


def readiness(h: dict) -> dict:
    return (h.get("priority") or {}).get("readiness") or {}


async def wait_ready(port, want=True, timeout=120):
    """Seconds until /health priority.readiness.ready == want (None on timeout)."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if bool(readiness(await health(port)).get("ready")) is want:
                return round(time.time() - t0, 1)
        except Exception:
            pass
        await asyncio.sleep(0.5)
    return None


async def admin_table(port, env):
    async with client(timeout=5) as c:
        r = await c.get(f"http://127.0.0.1:{port}/v1/admin/priority",
                        headers={"Authorization": f"Bearer {env.legacy['b4admin']}"})
        r.raise_for_status()
        return r.json()


def row_for(table, user):
    for r in table.get("users") or []:
        if r.get("user") == user and r.get("model") == MODEL:
            return r
    return None


async def s_priority_history(env: Env) -> dict:
    """Usage served by A reaches B's scores through the shared history; B then ranks the heavy
    account below a light one at the engine; an estimate (no usage reported) is shared too."""
    (heavy, htok), (light, ltok) = env.tokens[0], env.tokens[1]
    rec = Recorder()
    async with client() as c:
        for _ in range(10):
            await call(c, PORT_A, htok, body(heavy, 8, False, usage=200000), rec, "heavy")
    t_done = time.time()
    expected = 10 * 200000 * 4 * 0.9                  # output weight 4, a little decay
    a_row, a_lag, lag, b_row = None, None, None, None
    while time.time() - t_done < 120 and (a_lag is None or lag is None):
        if a_lag is None:
            a_row = row_for(await admin_table(PORT_A, env), heavy)
            if a_row and a_row["score"] >= expected:
                a_lag = round(time.time() - t_done, 1)
        if lag is None:
            b_row = row_for(await admin_table(PORT_B, env), heavy)
            if b_row and b_row["score"] >= expected:
                lag = round(time.time() - t_done, 1)
        await asyncio.sleep(0.5)
    # B now orders the two at the engine: both queued behind a busy engine is not needed --
    # the engine records the priority each request carried
    t1 = time.time()
    async with client() as c:
        await asyncio.gather(call(c, PORT_B, htok, body(heavy, 8), rec, "rank-heavy"),
                             call(c, PORT_B, ltok, body(light, 8), rec, "rank-light"))
    eng = {r["acct"]: r["prio"] for r in engine_rows(env, t1)}
    res = {"a_score": a_row and a_row["score"], "b_score": b_row and b_row["score"], "a_local_lag_s": a_lag,
           "b_shared_lag_s": lag, "expected_min_score": int(expected),
           "a_level": a_row and a_row["priority"], "b_level": b_row and b_row["priority"],
           "engine_priority": {"heavy": eng.get(heavy), "light": eng.get(light)}}
    res["criteria"] = {
        "b_sees_a_usage": lag is not None and lag <= 30 + 5,   # shared read every 30 s
        "b_ranks_heavy_below_light": (eng.get(heavy) is not None and eng.get(light) is not None
                                      and eng[heavy] < eng[light]),
        "same_level_on_both": bool(a_row and b_row and a_row["priority"] == b_row["priority"]),
        "all_heavy_served": all(r["status"] == 200 for r in rec.of(kind="heavy")),
    }
    return res


async def s_history_readiness(env: Env) -> dict:
    """History readiness end to end: cut ONLY B's shared-history reads (HistoryProxy). B becomes
    not ready, sends the neutral base to the engine for every legacy caller and refuses scheme
    requests; A, reading directly, is unaffected; when the reads return, B is ready again after
    a complete full pass and the engine sees differentiated levels again."""
    acct, tok = env.tokens[40]
    rec = Recorder()
    out = {"ready_at_start_s": {str(p): await wait_ready(p, True, 120) for p in (PORT_A, PORT_B)}}

    async def round_on(port, tag):
        t1 = time.time()
        async with client() as c:
            for user in ("b4admin", "b4member"):
                await call(c, port, env.legacy[user], body(f"hr-{user}", 8), rec, "legacy", tag=tag)
            await call(c, port, tok, body(acct, 8), rec, "scheme", tag=tag)
        await asyncio.sleep(0.5)
        eng = {r["acct"]: r["prio"] for r in engine_rows(env, t1)}
        return {"admin": eng.get("hr-b4admin"), "member": eng.get("hr-b4member"),
                "scheme_status": rec.rows[-1]["status"], "scheme_err": rec.rows[-1]["err"]}
    out["before"] = {"b": await round_on(PORT_B, "before")}
    env.history_proxy.block()
    t_cut = time.time()
    out["b_not_ready_after_cut_s"] = await wait_ready(PORT_B, False, 90)
    out["reason_on_b"] = readiness(await health(PORT_B)).get("reason")
    out["during"] = {"b": await round_on(PORT_B, "during"), "a": await round_on(PORT_A, "during")}
    out["a_ready_during"] = bool(readiness(await health(PORT_A)).get("ready"))
    out["cut_s"] = round(time.time() - t_cut, 1)
    env.history_proxy.unblock()
    out["b_ready_after_restore_s"] = await wait_ready(PORT_B, True, 120)
    hb = await health(PORT_B)
    out["b_last_pass"] = ((hb.get("priority") or {}).get("history") or {}).get("shared")
    out["after"] = {"b": await round_on(PORT_B, "after")}
    out["readiness_b"] = readiness(hb)
    b, d, a = out["before"]["b"], out["during"]["b"], out["during"]["a"]
    out["criteria"] = {
        "both_ready_at_start": all(v is not None for v in out["ready_at_start_s"].values()),
        "b_differentiated_before": b["admin"] is not None and b["member"] is not None and b["admin"] != b["member"],
        "b_not_ready_within_60s_of_the_cut": out["b_not_ready_after_cut_s"] is not None
                                            and out["b_not_ready_after_cut_s"] <= 60,
        "b_sends_neutral_while_not_ready": d["admin"] == 20 and d["member"] == 20,
        "b_refuses_scheme_while_not_ready": d["scheme_status"] == 503
                                           and "current priority history" in (d["scheme_err"] or ""),
        "a_unaffected": out["a_ready_during"] and a["admin"] != a["member"] and a["scheme_status"] == 200,
        "b_ready_again_within_60s": out["b_ready_after_restore_s"] is not None
                                    and out["b_ready_after_restore_s"] <= 60,
        "b_differentiated_after": (out["after"]["b"]["admin"] is not None
                                   and out["after"]["b"]["admin"] != out["after"]["b"]["member"]),
        "legacy_all_200": all(r["status"] == 200 for r in rec.of(kind="legacy")),
    }
    return out


async def s_pg_outage(env: Env, pause_s: float, label: str) -> dict:
    """docker pause the test Postgres under scheme + legacy traffic: scheme requests fail fast
    (503, never hang) or keep serving from the cache, legacy traffic is untouched, everything
    recovers after unpause and no slot is left behind."""
    rec = Recorder()
    stop = asyncio.Event()
    marks = {}
    async with client(200) as c:
        async def scheme_one():
            acct, tok = random.choice(env.tokens)
            await call(c, PORT_A, tok, body(acct, 16, random.random() < 0.5), rec, "scheme", phase=phase())

        async def legacy_one():
            await call(c, PORT_A, env.legacy["b4member"], body("legacy-m", 16), rec, "legacy", phase=phase())

        def phase():
            now = time.time()
            if "pause" not in marks or now < marks["pause"]:
                return "before"
            if "resume" not in marks or now < marks["resume"]:
                return "during"
            return "after"

        async def chaos():
            await asyncio.sleep(10)
            subprocess.run(["docker", "pause", CONTAINER], check=True, capture_output=True)
            marks["pause"] = time.time()
            await asyncio.sleep(pause_s)
            subprocess.run(["docker", "unpause", CONTAINER], check=True, capture_output=True)
            marks["resume"] = time.time()
            # history readiness: after the reads return, scheme traffic waits for a complete
            # full pass and the other gateway's next mirror audit (bounded by their cadences)
            await asyncio.sleep(AFTER_RESUME_S)
            stop.set()
        total = 10 + pause_s + AFTER_RESUME_S
        await asyncio.gather(chaos(), poisson(10, total, scheme_one, stop), poisson(5, total, legacy_one, stop))
    drained = await wait_slots_empty(env, 60)
    res = {"pause_s": pause_s, "readiness_end": {str(p): readiness(await health(p)) for p in (PORT_A, PORT_B)}}
    for kind in ("scheme", "legacy"):
        for ph in ("before", "during", "after"):
            rows = rec.of(kind=kind, phase=ph)
            st = {}
            for r in rows:
                st[str(r["status"] or r["err"])] = st.get(str(r["status"] or r["err"]), 0) + 1
            res[f"{kind}_{ph}"] = {"status": st, "latency_s": summary([r["latency"] for r in rows])}
    after_resume = [r for r in rec.of(kind="scheme", phase="after") if r["status"] == 200]
    first_ok = min((r["t0"] - marks["resume"] for r in after_resume), default=None)
    res["first_scheme_200_after_resume_s"] = first_ok and round(first_ok, 2)
    res["slots_drained_after_s"] = drained
    during = rec.of(kind="scheme", phase="during")
    res["criteria"] = {
        "legacy_all_200": all(r["status"] == 200 for r in rec.of(kind="legacy")),
        # 429: the account's previous slot is still held while its release waits for the store
        "scheme_during_200_429_503_only": all(r["status"] in (200, 429, 503) for r in during),
        "scheme_refused_during_pause": any(r["status"] == 503 for r in during),
        "scheme_never_hangs": all(r["latency"] < 10 for r in during),
        "scheme_recovers": bool(after_resume),
        "slots_drained": drained is not None,
    }
    if pause_s > SCHEME["max_disconnected_seconds"]:
        late = [r for r in during if r["t0"] - marks["pause"] > SCHEME["max_disconnected_seconds"] + 6]
        res["criteria"]["scheme_fails_closed_after_max_disconnected"] = bool(late) and all(
            r["status"] == 503 for r in late)
    return res


async def _mixed_traffic(env: Env, rec: Recorder, stop: asyncio.Event, phase):
    """Scheme traffic to both gateways, legacy and opted-out traffic to A, until `stop`."""
    async with client(200) as c:
        async def scheme_one():
            acct, tok = random.choice(env.tokens)
            port = random.choice((PORT_A, PORT_B))
            await call(c, port, tok, body(acct, 16), rec, "scheme", acct=acct, phase=phase())

        async def legacy_one():
            await call(c, PORT_A, env.legacy["b4member"], body("legacy-m", 16), rec, "legacy", phase=phase())

        async def sc_one():
            await call(c, PORT_A, env.legacy["b4student"], body("legacy-sc", 16), rec, "optout", phase=phase())
        await asyncio.gather(poisson(8, 600, scheme_one, stop), poisson(4, 600, legacy_one, stop),
                             poisson(1, 600, sc_one, stop))


def _first(rows, pred, t_ref):
    hits = [r["t0"] - t_ref for r in rows if pred(r)]
    return round(min(hits), 2) if hits else None


async def s_break_glass(env: Env) -> dict:
    """Runbook kill switch: archiving the scheme group's file (groups/scheme-users.toml) on both
    gateways refuses every scheme token (the group must exist, scheme.check_group) at the next
    groups reload, with no restart; legacy and opted-out traffic never notice. Putting it back
    restores the scheme."""
    rec, stop, marks = Recorder(), asyncio.Event(), {}

    def phase():
        now = time.time()
        return ("before" if now < marks.get("cut", 1e18) else "cut" if now < marks.get("restore", 1e18)
                else "restored")

    async def chaos():
        await asyncio.sleep(8)
        for n in ("a", "b"):
            arch = env.home(n) / "groups-archive"
            arch.mkdir(exist_ok=True)
            (env.home(n) / "groups" / "scheme-users.toml").rename(arch / "scheme-users.toml")
        marks["cut"] = time.time()
        await asyncio.sleep(20)
        for n in ("a", "b"):
            (env.home(n) / "groups-archive" / "scheme-users.toml").rename(env.home(n) / "groups" / "scheme-users.toml")
        marks["restore"] = time.time()
        await asyncio.sleep(15)
        stop.set()
    await asyncio.gather(chaos(), _mixed_traffic(env, rec, stop, phase))
    cut = [r for r in rec.of(kind="scheme", phase="cut")]
    refused_from = {p: _first(cut, lambda r, p=p: r["port"] == p and r["status"] == 503, marks["cut"])
                    for p in (PORT_A, PORT_B)}
    last_ok = {p: max((r["t0"] - marks["cut"] for r in cut if r["port"] == p and r["status"] == 200), default=None)
               for p in (PORT_A, PORT_B)}
    back = [r for r in rec.of(kind="scheme", phase="restored")]
    back_at = {p: _first(back, lambda r, p=p: r["port"] == p and r["status"] == 200, marks["restore"])
               for p in (PORT_A, PORT_B)}
    st = lambda rows: {str(k): sum(1 for r in rows if r["status"] == k) for k in {r["status"] for r in rows}}
    res = {"scheme_status_while_cut": st(cut), "first_503_after_cut_s": refused_from,
           "last_200_after_cut_s": {p: v and round(v, 2) for p, v in last_ok.items()},
           "first_200_after_restore_s": back_at, "legacy": st(rec.of(kind="legacy")),
           "optout": st(rec.of(kind="optout"))}
    res["criteria"] = {
        "scheme_refused_on_both_within_10s": all(v is not None and v <= 10 for v in refused_from.values())
                                            and all(v is None or v <= 10 for v in last_ok.values()),
        "legacy_and_optout_all_200": all(r["status"] == 200 for r in rec.rows if r["kind"] in ("legacy", "optout")),
        "scheme_back_on_both_within_10s": all(v is not None and v <= 10 for v in back_at.values()),
    }
    return res


async def _restart(env: Env, name: str, scheme_enabled: bool):
    p = env.procs[name]
    os.kill(p.pid, signal.SIGTERM)
    p.wait(60)
    cfgp = env.home(name) / "config.toml"
    text = cfgp.read_text()
    text = text.replace("enabled = true\ngroup", "enabled = false\ngroup") if not scheme_enabled else \
        text.replace("enabled = false\ngroup", "enabled = true\ngroup")
    cfgp.write_text(text)
    env.start_gw(name)
    await wait_health(PORT_A if name == "a" else PORT_B, 90)


async def s_rollback(env: Env) -> dict:
    """Runbook rollback: [scheme] enabled = false and a restart (production: a blue-green
    handover) on both gateways. Every scheme token is refused; legacy and opted-out traffic is
    served throughout; re-enabling restores the scheme (no state was lost: the store is kept)."""
    acct, tok = env.tokens[30]
    out = {}
    async with client() as c:
        async def probe(port, token, payload):
            r = await c.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=payload,
                             headers={"Authorization": f"Bearer {token}"}, timeout=20)
            return r.status_code
        for n in ("b", "a"):
            await _restart(env, n, scheme_enabled=False)
        out["disabled"] = {str(p): {"scheme": await probe(p, tok, body(acct, 8)),
                                    "legacy": await probe(p, env.legacy["b4member"], body("legacy-m", 8)),
                                    "optout": await probe(p, env.legacy["b4student"], body("legacy-sc", 8))}
                           for p in (PORT_A, PORT_B)}
        for n in ("b", "a"):
            await _restart(env, n, scheme_enabled=True)
        rev = await store.read_revision(env.dsn)
        for p in (PORT_A, PORT_B):
            await wait_health(p, 30, want=lambda h: ((h.get("scheme") or {}).get("revision") or -1) >= rev)
        # history readiness: a restarted gateway refuses scheme traffic until its history is read
        out["ready_after_restart_s"] = {str(p): await wait_ready(p, True, 90) for p in (PORT_A, PORT_B)}
        out["re_enabled"] = {str(p): {"scheme": await probe(p, tok, body(acct, 8))} for p in (PORT_A, PORT_B)}
    out["criteria"] = {
        "scheme_refused_when_disabled": all(v["scheme"] in (401, 403, 503) for v in out["disabled"].values()),
        "legacy_and_optout_served_when_disabled": all(v["legacy"] == 200 and v["optout"] == 200
                                                      for v in out["disabled"].values()),
        "scheme_back_when_re_enabled": all(v["scheme"] == 200 for v in out["re_enabled"].values()),
    }
    return out


async def s_sigstop(env: Env, stop_s: float = 25) -> dict:
    """SIGSTOP the active gateway past the dead-holder threshold while one of its scheme
    streams runs; the account stays refused on B (429) while the request may still run,
    and is usable again after A resumes and finishes it. B promotes meanwhile and demotes
    after A answers again."""
    acct, tok = env.tokens[2]
    rec = Recorder()
    t_start = time.time()
    async with client() as c:
        long_call = asyncio.create_task(call(c, PORT_A, tok, body(acct, 8000, True), rec, "long", timeout=120))
        await asyncio.sleep(3)
        env.signal("a", signal.SIGSTOP)
        t_stop = time.time()
        probes = []
        while time.time() - t_stop < stop_s:
            r = await c.post(f"http://127.0.0.1:{PORT_B}/v1/chat/completions", json=body(acct, 8),
                             headers={"Authorization": f"Bearer {tok}"}, timeout=10)
            probes.append((round(time.time() - t_stop, 1), r.status_code))
            await asyncio.sleep(2)
        slots_mid = await slot_rows(env)
        hb = await health(PORT_B)
        env.signal("a", signal.SIGCONT)
        await long_call
        t_cont = time.time()
        again = None
        while time.time() - t_cont < 30:
            r = await c.post(f"http://127.0.0.1:{PORT_B}/v1/chat/completions", json=body(acct, 8),
                             headers={"Authorization": f"Bearer {tok}"}, timeout=10)
            if r.status_code == 200:
                again = round(time.time() - t_cont, 1)
                break
            await asyncio.sleep(1)
    demoted = await wait_health(PORT_B, 60, want=lambda h: h.get("failover", {}).get("promoted") is False)
    eng = engine_rows(env, t_start)
    ov = overlaps(eng)
    res = {"stop_s": stop_s, "b_probes": probes, "slot_states_while_stopped": [s["state"] for s in slots_mid],
           "b_promoted_while_stopped": hb.get("failover", {}).get("promoted"),
           "long_stream": rec.of(kind="long")[0], "usable_again_after_cont_s": again,
           "b_demoted": demoted.get("failover", {}).get("promoted") is False, "engine_overlaps": ov}
    res["long_stream"].pop("t0", None)
    res["criteria"] = {
        "refused_on_b_while_running": all(code == 429 for _t, code in probes),
        "held_as_uncertain_or_dispatched": bool(slots_mid) and all(s["state"] in ("dispatched", "uncertain")
                                                                  for s in slots_mid),
        "usable_after_a_finishes": again is not None,
        "no_engine_overlap": not ov,
        "b_promoted_then_demoted": bool(res["b_promoted_while_stopped"]) and res["b_demoted"],
    }
    return res


async def _sample_health(port, stop: asyncio.Event, rows: list, every=0.2):
    """/health on a NEW connection each time (keep-alive would pin one listener): which
    instance answered, and whether its priority history was ready when it did."""
    async with httpx.AsyncClient(timeout=3, limits=httpx.Limits(max_keepalive_connections=0)) as c:
        while not stop.is_set():
            t = time.time()
            try:
                h = (await c.get(f"http://127.0.0.1:{port}/health")).json()
                p = h.get("process") or {}
                rows.append({"t": t, "instance": p.get("instance"), "pid": p.get("pid"),
                             "ready": bool(readiness(h).get("ready")), "join": p.get("join")})
            except Exception as e:
                rows.append({"t": t, "error": type(e).__name__})
            await asyncio.sleep(every)


async def _health_from(port, instance, timeout):
    """/health as answered by one named instance (fresh connection per try); {} on timeout."""
    t0 = time.time()
    async with httpx.AsyncClient(timeout=3, limits=httpx.Limits(max_keepalive_connections=0)) as c:
        while time.time() - t0 < timeout:
            try:
                h = (await c.get(f"http://127.0.0.1:{port}/health")).json()
                if (h.get("process") or {}).get("instance") == instance:
                    return h
            except Exception:
                pass
            await asyncio.sleep(0.2)
    return {}


async def _sample_listeners(port, stop: asyncio.Event, seen: list, every=0.5):
    """The pids holding a LISTEN socket on the port (ss -p), as they change."""
    while not stop.is_set():
        r = await asyncio.to_thread(subprocess.run, ["ss", "-Hltnp", f"sport = :{port}"],
                                    capture_output=True, text=True, timeout=10)
        pids = sorted({int(x.split("=")[1]) for x in r.stdout.split(",") if x.startswith("pid=")})
        if not seen or seen[-1] != pids:
            seen.append(pids)
        await asyncio.sleep(every)


async def s_handover(env: Env) -> dict:
    """Handover readiness end to end (docs/HANDOVER_READINESS.md). Gateway B's process runs as
    units llm-gateway@a/@b (scripts/b4/fake_systemctl.py, never the real user manager) and the
    REAL scripts/ops/llm-gateway-ctl hands B's port between them, with B's shared-history reads
    cut through the HistoryProxy:
      1. cold start: nothing serves the port, @a joins at once (never leave the port unserved);
      2. history cut: the successor never listens, the hand-over aborts at its deadline with the
         successor's reason, and @a answers every request throughout;
      3. history back: the successor joins only once ready and never answers while not ready;
      4. --no-history-wait, history cut: the operator's emergency path joins without waiting."""
    out: dict = {}
    env.stop_gw("b")
    try:
        rc, log = await env.ctl("handover", timeout_s=120)
        h = await health(PORT_B)
        out["cold_start"] = {"rc": rc, "instance": (h.get("process") or {}).get("instance"),
                             "join": (h.get("process") or {}).get("join"), "log": log[-700:]}
        out["a_ready_s"] = await wait_ready(PORT_B, True, 150)
        a_pid = env.unit_pids().get("llm-gateway@a")

        env.history_proxy.block()                                 # 2. the successor cannot get ready
        rows, pids, stop = [], [], asyncio.Event()
        tasks = [asyncio.create_task(_sample_health(PORT_B, stop, rows)),
                 asyncio.create_task(_sample_listeners(PORT_B, stop, pids))]
        t0 = time.time()
        rc, log = await env.ctl("handover", timeout_s=40)
        took = round(time.time() - t0, 1)
        await asyncio.sleep(2)
        stop.set()
        await asyncio.gather(*tasks)
        try:
            b_status = json.loads((env.home("b") / ".config/llm-gateway/instances/b.json").read_text())
        except (OSError, ValueError):
            b_status = None
        answers: dict = {}
        for r in rows:
            k = r.get("instance") or r.get("error")
            answers[k] = answers.get(k, 0) + 1
        h = await health(PORT_B)
        out["cut"] = {"rc": rc, "seconds": took, "answers": answers, "listener_pid_sets": pids, "a_pid": a_pid,
                      "b_status": b_status, "after_instance": (h.get("process") or {}).get("instance"),
                      "log": log[-1200:]}

        env.history_proxy.unblock()                               # 3. ready: the successor joins
        out["a_ready_again_s"] = await wait_ready(PORT_B, True, 150)
        rows, stop = [], asyncio.Event()
        task = asyncio.create_task(_sample_health(PORT_B, stop, rows))
        rc, log = await env.ctl("handover", timeout_s=150)
        await asyncio.sleep(3)
        stop.set()
        await task
        b_rows = [r for r in rows if r.get("instance") == "b"]
        out["restore"] = {"rc": rc, "b_answers": len(b_rows), "b_not_ready_answers": sum(1 for r in b_rows if not r["ready"]),
                          "errors": sum(1 for r in rows if "error" in r), "join": b_rows[0]["join"] if b_rows else None,
                          "log": log[-900:]}

        env.history_proxy.block()                                 # 4. emergency override
        rc, log = await env.ctl("handover", "--no-history-wait", timeout_s=90)
        # the old instance (@b) drains after the hand-over and may still answer a probe: ask
        # on fresh connections until the NEW one (@a) does, and read its own status file
        h = await _health_from(PORT_B, "a", 15)
        try:
            a_status = json.loads((env.home("b") / ".config/llm-gateway/instances/a.json").read_text())
        except (OSError, ValueError):
            a_status = None
        out["override"] = {"rc": rc, "instance": (h.get("process") or {}).get("instance"),
                           "join": (h.get("process") or {}).get("join"), "a_status": a_status, "log": log[-700:]}
    finally:
        env.history_proxy.unblock()
        env.units_stop()
        env.start_gw("b")
        await wait_health(PORT_B, 90)
        out["b_restored_ready_s"] = await wait_ready(PORT_B, True, 150)
    cut, rest = out["cut"], out["restore"]
    out["criteria"] = {
        "cold_start_joins_at_once": out["cold_start"]["rc"] == 0
                                    and (out["cold_start"]["join"] or {}).get("result") == "no_peer",
        "cut_handover_aborts_with_reason": cut["rc"] == 1 and "did not join" in cut["log"]
                                           and "reason: " in cut["log"] and "hand-over ABORTED" in cut["log"],
        "cut_successor_never_listened": bool(cut["listener_pid_sets"])
                                        and all(s == [cut["a_pid"]] for s in cut["listener_pid_sets"]),
        "cut_old_answered_everything": set(cut["answers"]) == {"a"} and cut["answers"]["a"] > 50,
        "cut_old_still_serving_after": cut["after_instance"] == "a",
        "cut_successor_exited_without_joining": (cut["b_status"] or {}).get("state") == "aborted",
        "restore_joins_when_ready": rest["rc"] == 0 and (rest["join"] or {}).get("result") == "ready",
        "restore_never_answered_unready": rest["b_answers"] > 0 and rest["b_not_ready_answers"] == 0,
        "restore_no_failed_requests": rest["errors"] == 0,
        "override_joins_without_waiting": out["override"]["rc"] == 0
                                          and (out["override"]["join"] or {}).get("result") == "override"
                                          and ((out["override"]["a_status"] or {}).get("join") or {}).get("result")
                                          == "override",
        "b_restored_ready": out["b_restored_ready_s"] is not None,
    }
    return out


async def s_handover_outage(env: Env, cuts=(60, 240), deadline=300) -> dict:
    """How long a hand-over takes when the shared history is unreadable while it starts, with the
    production deadline (300 s). Opt-in (--only handover_outage; about 12 minutes). One hand-over
    per cut, serially: history is cut just before `llm-gateway-ctl handover`, restored after `cut`
    seconds; the last run never restores it and must abort at the deadline with the old instance
    still serving. Recorded per run: the control script's result and duration, the successor's
    join record, and the time from the history coming back to the successor's first answer."""
    out: dict = {"deadline_s": deadline, "runs": []}
    env.stop_gw("b")
    try:
        rc, log = await env.ctl("handover", timeout_s=120)
        out["cold_start_rc"] = rc
        for cut in list(cuts) + [None]:
            run: dict = {"cut_s": cut, "old_ready_before_s": await wait_ready(PORT_B, True, 200)}
            old = ((await health(PORT_B)).get("process") or {}).get("instance")
            env.history_proxy.block()
            rows, stop = [], asyncio.Event()
            task = asyncio.create_task(_sample_health(PORT_B, stop, rows))
            t0 = time.time()
            job = asyncio.create_task(env.ctl("handover", timeout_s=deadline))
            t_back = None
            if cut is not None:
                await asyncio.sleep(cut)
                env.history_proxy.unblock()
                t_back = time.time()
            rc, log = await job
            run.update(rc=rc, ctl_seconds=round(time.time() - t0, 1))
            await asyncio.sleep(3)
            stop.set()
            await task
            new = [r for r in rows if r.get("instance") not in (None, old)]
            olds = [r for r in rows if r.get("instance") == old]
            run.update(old_instance=old, old_answers=len(olds), errors=sum(1 for r in rows if "error" in r),
                       new_answers=len(new), new_not_ready_answers=sum(1 for r in new if not r["ready"]),
                       new_first_answer_after_start_s=round(new[0]["t"] - t0, 1) if new else None,
                       new_first_answer_after_history_back_s=round(new[0]["t"] - t_back, 1) if new and t_back else None,
                       join=new[0]["join"] if new else None,
                       after_instance=((await health(PORT_B)).get("process") or {}).get("instance"),
                       log=log[-900:])
            if cut is None:
                env.history_proxy.unblock()
            out["runs"].append(run)
            print(json.dumps({k: v for k, v in run.items() if k != "log"}), flush=True)
    finally:
        env.history_proxy.unblock()
        env.units_stop()
        env.start_gw("b")
        await wait_health(PORT_B, 90)
        out["b_restored_ready_s"] = await wait_ready(PORT_B, True, 150)
    joined, aborted = out["runs"][:-1], out["runs"][-1]
    out["criteria"] = {
        "restored_cuts_join_ready": all(r["rc"] == 0 and (r["join"] or {}).get("result") == "ready" for r in joined),
        "restored_cuts_never_answer_unready": all(r["new_answers"] > 0 and r["new_not_ready_answers"] == 0 for r in joined),
        "restored_cuts_no_failed_requests": all(r["errors"] == 0 for r in joined),
        "unrestored_aborts_at_the_deadline": aborted["rc"] == 1 and "hand-over ABORTED" in aborted["log"]
                                             and deadline <= aborted["ctl_seconds"] <= deadline + 60,
        "unrestored_old_serves_throughout": aborted["new_answers"] == 0 and aborted["errors"] == 0
                                            and aborted["after_instance"] == aborted["old_instance"],
        "b_restored_ready": out["b_restored_ready_s"] is not None,
    }
    return out


async def s_failover(env: Env) -> dict:
    """SIGKILL the active gateway with scheme streams and non-streamed requests in flight.
    B keeps serving other accounts, promotes, reads the shared history; the accounts whose
    requests were in flight stay refused while their engine work may still run and are
    freed by job evidence; a revocation during the outage applies on B; A comes back and B
    demotes. Also records what B's priority view keeps of the requests A never accounted."""
    victims = env.tokens[10:20]
    others = env.tokens[20:200]
    (heavy, _htok) = env.tokens[0]
    rec = Recorder()
    t_start = time.time()
    b_before = row_for(await admin_table(PORT_B, env), heavy)
    async with client(200) as c:
        inflight = [asyncio.create_task(call(c, PORT_A, tok, body(acct, 2000, i % 2 == 0, usage=VICTIM_USAGE), rec, "victim",
                                             timeout=60, acct=acct))
                    for i, (acct, tok) in enumerate(victims)]
        await asyncio.sleep(3)
        slots_at_kill = await slot_rows(env)
        env.signal("a", signal.SIGKILL)
        t_kill = time.time()
        await asyncio.gather(*inflight)
        # B during the outage: other accounts served, victims refused
        stop = asyncio.Event()

        async def other_one():
            acct, tok = random.choice(others)
            await call(c, PORT_B, tok, body(acct, 16), rec, "other", acct=acct, rel=round(time.time() - t_kill, 1))

        async def victim_probe():
            while not stop.is_set():
                acct, tok = random.choice(victims)
                await call(c, PORT_B, tok, body(acct, 8), rec, "victim-probe", rel=round(time.time() - t_kill, 1))
                await asyncio.sleep(1)
        vp = asyncio.create_task(victim_probe())
        promo_at = None

        async def watch_promotion():
            nonlocal promo_at
            while promo_at is None and not stop.is_set():
                h = await health(PORT_B)
                if h.get("failover", {}).get("promoted"):
                    promo_at = round(time.time() - t_kill, 1)
                await asyncio.sleep(0.5)
        wp = asyncio.create_task(watch_promotion())
        await poisson(10, 35, other_one)
        # revocation while A is down
        racct, rtok = others[0]
        await store.revoke_token(env.dsn, actor="b4", reason="b4 revoke during outage", account_id=racct)
        t_rev = time.time()
        rev_s = None
        while time.time() - t_rev < 15:
            r = await c.get(f"http://127.0.0.1:{PORT_B}/v1/models", headers={"Authorization": f"Bearer {rtok}"})
            if r.status_code == 401:
                rev_s = round(time.time() - t_rev, 2)
                break
            await asyncio.sleep(0.1)
        slots_before_evidence = await slot_rows(env)
        b_after = row_for(await admin_table(PORT_B, env), heavy)
        # evidence: the worker job ends (its engine work with it); B's slot loop releases
        jobs = json.loads(env.jobs.read_text())
        jobs[f"9{PORT_E}"] = "F"
        env.jobs.write_text(json.dumps(jobs))
        t_ev = time.time()
        freed = await wait_slots_empty(env, 60)
        freed_s = None if freed is None else round(time.time() - t_ev, 1)
        jobs[f"9{PORT_E}"] = "R"
        env.jobs.write_text(json.dumps(jobs))
        stop.set()
        await vp
        await wp
        victim_ok_after = []
        for acct, tok in victims[:3]:
            await call(c, PORT_B, tok, body(acct, 8), rec, "victim-after")
            victim_ok_after.append(rec.rows[-1]["status"])
    env.tokens = [(a, t) for a, t in env.tokens if a != racct]
    victim_ids = {a for a, _ in victims}
    # B4 follow-up: freeing a crashed request's slot charges it once (schema v13); both
    # gateways see the charge through the shared history (read every 30 s)
    charges = {r.split("|")[0]: int(r.split("|")[1]) for r in psql(
        "select username, tokens from priority_estimates where src_gateway = 'slot' and quality = 'slot_release'",
        env.db).splitlines() if r}

    async def scores(port):
        t = await admin_table(port, env)
        seen = {r["user"]: r["score"] for r in t.get("users") or [] if r["user"] in victim_ids}
        return {a: seen.get(a, 0) for a in sorted(victim_ids)}               # absent = nothing charged

    async def charged_on(port, timeout=45):
        t0 = time.time()
        while time.time() - t0 < timeout:
            got = await scores(port)
            if charges and all(got[a] >= 0.95 * charges.get(a, 10**12) for a in victim_ids):
                return round(time.time() - t0, 1), got
            await asyncio.sleep(1)
        return None, await scores(port)
    b_lag, b_scores = await charged_on(PORT_B)
    victim_scores_b = list(b_scores.values())
    b_ready_before_return = readiness(await health(PORT_B))
    # A returns; B demotes
    env.start_gw("a")
    await wait_health(PORT_A, 60)
    t_back = time.time()
    dem = await wait_health(PORT_B, 60, want=lambda h: h.get("failover", {}).get("promoted") is False)
    demote_s = round(time.time() - t_back, 1)
    b_ready_after_return = await wait_ready(PORT_B, True, 120)
    a_lag, a_scores = await charged_on(PORT_A)                       # the restarted A reads it too
    eng = engine_rows(env, t_start)
    ov = overlaps(eng)
    orphan_ends = [r["end"] - t_kill for r in eng if r.get("acct") in {a for a, _ in victims} and r["arrive"] < t_kill]
    probes = rec.of(kind="victim-probe")
    early = [r for r in probes if r["t0"] < t_ev]
    res = {
        "victims": len(victims), "slots_at_kill": len(slots_at_kill),
        "victim_client_outcomes": sorted({str(r["status"]) + ("/done" if r["done"] else "/cut")
                                          for r in rec.of(kind="victim")}),
        "orphan_engine_work_ended_after_kill_s": summary(orphan_ends),
        "b_promoted_after_s": promo_at, "other_accounts_on_b": {
            str(k): sum(1 for r in rec.of(kind="other") if r["status"] == k)
            for k in {r["status"] for r in rec.of(kind="other")}},
        "victim_probe_status_before_evidence": sorted({r["status"] for r in early}),
        "slot_states_before_evidence": sorted({s["state"] for s in slots_before_evidence}),
        "slots_freed_by_job_evidence_s": freed_s, "victims_served_after_evidence": victim_ok_after,
        "revocation_on_b_during_outage_s": rev_s, "b_demoted_after_a_returned_s": demote_s,
        "engine_overlaps": ov,
        "priority_heavy_on_b": {"before_kill": b_before and b_before["score"],
                                "after_kill": b_after and b_after["score"]},
        "history_readiness_b": {"before_a_returned": {k: b_ready_before_return.get(k) for k in ("ready", "reason")},
                                "since_kill_s": round(time.time() - t_kill, 1),
                                "ready_after_a_returned_s": b_ready_after_return},
        "crash_charge": {"engine_reported_tokens_each": VICTIM_USAGE, "charges_written": len(charges),
                         "charge_tokens": sorted(set(charges.values())),
                         "seen_on_b_after_s": b_lag, "scores_on_b": sorted(victim_scores_b),
                         "seen_on_a_after_return_s": a_lag, "scores_on_a": sorted(a_scores.values())},
    }
    res["criteria"] = {
        "b_promoted": promo_at is not None and promo_at <= FAILOVER["promote_after"] + 3 * FAILOVER["interval"],
        "other_accounts_served_on_b": all(r["status"] in (200, 429) for r in rec.of(kind="other"))
                                      and not unexplained_429s(rec, rec.of(kind="other")),
        # history readiness: past the budget B can no longer verify A's newest rows and refuses
        # scheme requests with that reason -- still never served while the engine may run
        "victims_refused_while_engine_may_run": bool(early) and all(
            r["status"] == 429 or (r["status"] == 503 and "current priority history" in (r["err"] or ""))
            for r in early),
        "freed_only_by_evidence": bool(slots_before_evidence) and freed_s is not None,
        "victims_usable_after_evidence": all(s == 200 for s in victim_ok_after)
                                         or (not b_ready_before_return.get("ready") and all(s in (200, 503) for s in victim_ok_after)),
        "b_ready_after_a_returned": b_ready_after_return is not None,
        "revocation_applies_on_b": rev_s is not None and rev_s <= SCHEME["poll_seconds"] + 2,
        "b_demoted": dem.get("failover", {}).get("promoted") is False,
        "no_engine_overlap": not ov,
        "each_killed_request_charged_once": set(charges) == victim_ids and len(charges) == len(victims),
        "charge_seen_on_b": b_lag is not None,
        "charge_seen_on_a_after_return": a_lag is not None,
    }
    return res


# ------------------------------------------------------------------ main
async def run(args) -> dict:
    env = Env(Path(args.run_dir))
    out = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "db": env.db, "settings":
           {"scheme": SCHEME, "failover": FAILOVER, "accounts": args.accounts, "rate": args.rate}}
    psql(f"create database {env.db}")
    env.write_files()
    env.start_engine()
    env.history_proxy = HistoryProxy(PORT_H, TEST_PG_PORT)
    await env.history_proxy.start()
    try:
        env.start_gw("a")
        await wait_health(PORT_A, 90)
        env.start_gw("b")
        await wait_health(PORT_B, 90)
        out["provision"] = await provision(env, args.accounts)
        t0 = time.time()
        rev = await store.read_revision(env.dsn)
        for port in (PORT_A, PORT_B):
            await wait_health(port, 30, want=lambda h: ((h.get("scheme") or {}).get("revision") or -1) >= rev)
        out["provision"]["caches_loaded_s"] = round(time.time() - t0, 1)
        out["provision"]["tokens_cached"] = {p: (await health(p)).get("scheme") for p in (PORT_A, PORT_B)}
        steps = [("load", lambda: s_load(env, args.duration, args.rate)),
                 ("revocation", lambda: s_revocation(env)),
                 ("priority_history", lambda: s_priority_history(env)),
                 ("history_readiness", lambda: s_history_readiness(env)),
                 ("pg_outage_short", lambda: s_pg_outage(env, 20, "short")),
                 ("pg_outage_long", lambda: s_pg_outage(env, SCHEME["max_disconnected_seconds"] + 15, "long")),
                 ("break_glass", lambda: s_break_glass(env)),
                 ("rollback", lambda: s_rollback(env)),
                 ("sigstop", lambda: s_sigstop(env)),
                 ("handover", lambda: s_handover(env)),
                 ("failover", lambda: s_failover(env))]
        only = set(args.only.split(",")) if args.only else None
        if only and "handover_outage" in only:                   # opt-in: about 12 minutes on its own
            steps.insert(-1, ("handover_outage", lambda: s_handover_outage(env)))
        for name, fn in steps:
            if only and name not in only:
                continue
            print(f"== {name}", flush=True)
            t = time.time()
            try:
                out[name] = await fn()
            except Exception as e:
                out[name] = {"error": f"{type(e).__name__}: {e}"[:500], "criteria": {"ran": False}}
            out[name]["elapsed_s"] = round(time.time() - t, 1)
            print(json.dumps(out[name].get("criteria")), flush=True)
            await asyncio.sleep(3)
        out["health_end"] = {p: {k: (await health(p)).get(k) for k in ("scheme", "scheme_slots", "failover")}
                             for p in (PORT_A, PORT_B)}
    finally:
        env.stop_all()
        await env.history_proxy.stop()
    out["real_role_file"] = env.role_file_ok()
    out["passed"] = all(all(v.get("criteria", {}).values()) for v in out.values()
                        if isinstance(v, dict) and "criteria" in v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--accounts", type=int, default=2000)
    ap.add_argument("--rate", type=float, default=50.0)
    ap.add_argument("--duration", type=float, default=120.0)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    if os.environ.get("LLMGW_TEST_DB_DISPOSABLE") != "1":
        sys.exit("set LLMGW_TEST_DB_DISPOSABLE=1 (the run creates a database in the disposable test Postgres)")
    random.seed(20261023)
    out = asyncio.run(run(a))
    Path(a.out).write_text(json.dumps(out, indent=1, default=str) + "\n")
    print("PASSED" if out["passed"] else "FAILED", a.out)


if __name__ == "__main__":
    main()
