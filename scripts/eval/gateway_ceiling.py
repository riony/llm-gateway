#!/usr/bin/env python3
"""gateway_ceiling.py — §13.1 software-ceiling crossover test (Phase 0 baseline).

Runs the REAL gateway in-process (uvicorn, one event loop, exactly as in
production) against the fake SSE worker from the test suite, then drives an
increasing number of concurrent streaming requests while sampling this
process's CPU. No cluster, no GPU, no production traffic.

The question it answers: does p99 collapse while the host is idle (a SOFTWARE
ceiling — the number every later phase must move) or does CPU saturate first
(host-limited — the Phase 4/5 exit criterion)?

Usage:  gateway/.venv/bin/python scripts/eval/gateway_ceiling.py [--levels 1,4,16,64,128] [--chunks 40] [--out docs/benchmarks/gateway-ceiling.json]
"""
from __future__ import annotations
import argparse, asyncio, json, os, resource, statistics, sys, tempfile, threading, time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO / "gateway")); sys.path.insert(0, str(REPO / "gateway" / "tests"))


def _make_env(tmp: Path, chunks: int):
    """Minimal models/groups/tokens/config so the gateway boots with one model."""
    (tmp / "models").mkdir(); (tmp / "groups").mkdir()
    (tmp / "models" / "fake.toml").write_text("""
[model]
name = "fake"
[backend]
name = "sglang"
[pbs]
project = "hpc_test"
queue = "SCHEDULER_QUEUE"
nodes = 1
gpus_per_node = 1
ncpus = 8
mem = "64gb"
walltime = "01:00:00"
[gateway]
served_model_name = "fake"
""")
    (tmp / "groups" / "bench.toml").write_text("""
[group]
name = "bench"
pbs_project = "hpc_test"
queue = "SCHEDULER_QUEUE"
[serving]
models = ["fake"]
""")
    cfg_path = tmp / "config.toml"
    cfg_path.write_text(f"""
[gateway]
bind_host = "127.0.0.1"
bind_port = 0
config_reload_seconds = 0
[models]
dir = "{tmp/'models'}"
[groups]
dir = "{tmp/'groups'}"
[auth]
tokens_file = "{tmp/'tokens.json'}"
[usage]
dir = "{tmp}"
""")
    return cfg_path


def _cpu_seconds() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


async def _one(client, url, headers, chunks):
    t0 = time.perf_counter(); first = None; n = 0
    try:
        async with client.stream("POST", url, headers=headers, json={
                "model": "fake", "stream": True,
                "messages": [{"role": "user", "content": "x"}]}) as r:
            async for line in r.aiter_lines():
                if line.startswith("data: "):
                    if first is None: first = time.perf_counter() - t0
                    n += 1
            code = r.status_code
    except Exception as e:                    # one failure must not sink the ladder
        code = f"EXC:{type(e).__name__}"
    return (time.perf_counter() - t0, first if first is not None else -1.0, n, code)


async def _level(client, url, headers, conc, per_client, chunks):
    cpu0, t0 = _cpu_seconds(), time.perf_counter()
    async def worker():
        out = []
        for _ in range(per_client):
            out.append(await _one(client, url, headers, chunks))
        return out
    res = [x for r in await asyncio.gather(*[worker() for _ in range(conc)]) for x in r]
    wall = time.perf_counter() - t0; cpu = _cpu_seconds() - cpu0
    lat = sorted(x[0] for x in res); ttft = sorted(x[1] for x in res if x[1] >= 0)
    errs = sum(1 for x in res if x[3] != 200)
    kinds = sorted({str(x[3]) for x in res if x[3] != 200})
    q = lambda a, p: a[min(len(a) - 1, int(p * len(a)))] if a else -1
    return {"concurrency": conc, "requests": len(res), "errors": errs, "error_kinds": kinds,
            "wall_s": round(wall, 2), "req_per_s": round(len(res) / wall, 1),
            "chunks_per_s": round(sum(x[2] for x in res) / wall),
            "p50_s": round(q(lat, .50), 3), "p99_s": round(q(lat, .99), 3),
            "ttft_p50_s": round(q(ttft, .50), 3), "ttft_p99_s": round(q(ttft, .99), 3),
            "cpu_s": round(cpu, 2), "cpu_util_of_one_core": round(cpu / wall, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default="1,4,16,64,128,256")
    ap.add_argument("--per-client", type=int, default=4)
    ap.add_argument("--chunks", type=int, default=40)
    ap.add_argument("--out", default=str(REPO / "docs/benchmarks/gateway-ceiling.json"))
    a = ap.parse_args()

    import httpx, uvicorn
    from unittest.mock import AsyncMock, patch
    from fake_worker import FakeWorker
    from llm_gateway.config import load as load_config
    from llm_gateway.main import build_app
    from llm_gateway.workers import WorkerInfo
    from llm_gateway import __version__

    tmp = Path(tempfile.mkdtemp(prefix="gw-ceiling-"))
    cfg = load_config(str(_make_env(tmp, a.chunks)))
    token, _ = cfg.token_store.issue("bench", group="bench", role="member")
    # The fake worker runs in a SEPARATE PROCESS: RUSAGE_SELF must measure the
    # gateway alone, and the worker must not compete for the gateway's loop/GIL.
    import multiprocessing as mp
    q = mp.Queue()
    def _serve(q, chunks):
        # Minimal ASGI fake worker under uvicorn: many concurrent SSE streams
        # on one loop, far faster than the threaded http.server fixture, so it
        # can act as a CONTROL that is not itself the bottleneck.
        import json as _j, socket as _s, uvicorn as _uv
        usage = {"prompt_tokens": 7, "completion_tokens": chunks, "total_tokens": 7 + chunks}
        head = b"data: " + _j.dumps({"id": "f", "object": "chat.completion.chunk", "model": "fake",
                 "choices": [{"index": 0, "delta": {"content": "tok "}, "finish_reason": None}]}).encode() + b"\n\n"
        tail = (b"data: " + _j.dumps({"id": "f", "object": "chat.completion.chunk", "model": "fake",
                 "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": usage}).encode()
                + b"\n\ndata: [DONE]\n\n")
        async def app(scope, receive, send):
            if scope["type"] != "http": return
            while True:                       # drain body
                m = await receive()
                if not m.get("more_body"): break
            await send({"type": "http.response.start", "status": 200,
                        "headers": [(b"content-type", b"text/event-stream")]})
            for _ in range(chunks):
                await send({"type": "http.response.body", "body": head, "more_body": True})
            await send({"type": "http.response.body", "body": tail, "more_body": False})
        sock = _s.socket(); sock.bind(("127.0.0.1", 0)); q.put(sock.getsockname()[1])
        _uv.Server(_uv.Config(app, log_level="error", loop="asyncio")).run(sockets=[sock])
    wp = mp.Process(target=_serve, args=(q, a.chunks), daemon=True); wp.start()
    class _FW: pass
    fw = _FW(); fw.port = q.get(timeout=10); fw.stop = lambda: wp.terminate()
    app = build_app(cfg)
    reg = app.state.registry
    ready = WorkerInfo(jobid="0.bench", model="fake", served_model_name="fake",
                       host="127.0.0.1", port=fw.port, state="ready", started_at="",
                       last_activity=int(time.time()), idle_timeout_minutes=60,
                       walltime_seconds=3600, group="bench")
    patches = [patch.object(reg, "find_ready", AsyncMock(return_value=ready)),
               patch.object(reg.ssh, "open_forward", AsyncMock(return_value=None)),
               patch.object(reg, "_pick_local_port", lambda: fw.port),
               patch("llm_gateway.ssh.SSHMaster.start", AsyncMock(return_value=None)),
               patch("llm_gateway.ssh.SSHMaster.check", AsyncMock(return_value=True)),
               patch("llm_gateway.ssh.SSHMaster.stop", AsyncMock(return_value=None))]
    for p in patches: p.start()

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    th = threading.Thread(target=server.run, daemon=True); th.start()
    while not server.started: time.sleep(0.05)
    port = server.servers[0].sockets[0].getsockname()[1]
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    headers = {"Authorization": f"Bearer {token}"}

    direct_url = f"http://127.0.0.1:{fw.port}/v1/chat/completions"
    levels = [int(x) for x in a.levels.split(",")]

    async def ladder(target, hdrs, label):
        limits = httpx.Limits(max_connections=1024, max_keepalive_connections=1024)
        async with httpx.AsyncClient(timeout=120, limits=limits) as client:
            await _level(client, target, hdrs, 2, 2, a.chunks)          # warm-up
            rows = []
            for conc in levels:
                row = await _level(client, target, hdrs, conc, a.per_client, a.chunks)
                row["path"] = label; rows.append(row); print(json.dumps(row))
            return rows
    print("--- control: client -> fake worker DIRECT (no gateway) ---")
    direct = asyncio.run(ladder(direct_url, {}, "direct"))
    print("--- client -> GATEWAY -> fake worker ---")
    rows = asyncio.run(ladder(url, headers, "gateway"))
    server.should_exit = True; th.join(timeout=5); fw.stop()

    # Attribution: at each concurrency, how much of the direct path's chunk
    # throughput survives the gateway, and what the gateway's own CPU was.
    base = rows[0]; verdict = []
    for r, d in zip(rows, direct):
        r["direct_chunks_per_s"] = d["chunks_per_s"]
        r["gateway_throughput_ratio"] = round(r["chunks_per_s"] / max(d["chunks_per_s"], 1), 2)
        r["direct_p99_s"] = d["p99_s"]
    for r in rows[1:]:
        if r["p99_s"] > 3 * base["p99_s"] and r["gateway_throughput_ratio"] < 0.5:
            verdict.append(
                f"conc={r['concurrency']}: gateway delivers {r['gateway_throughput_ratio']:.0%} of the direct path's "
                f"chunks/s, p99 {r['p99_s']}s vs direct {r['direct_p99_s']}s, gateway CPU "
                f"{r['cpu_util_of_one_core']:.2f} core → GATEWAY is the ceiling")
    out = {"version": __version__, "host": os.uname().nodename, "chunks_per_request": a.chunks,
           "per_client": a.per_client, "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "direct": direct, "rows": rows,
           "verdict": verdict or ["gateway keeps >=50% of direct throughput at every level tested"]}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("\n".join(out["verdict"])); print("wrote", a.out)


if __name__ == "__main__":
    main()
