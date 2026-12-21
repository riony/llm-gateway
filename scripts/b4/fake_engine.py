#!/usr/bin/env python3
"""B4 harness: a fake SGLang worker for the isolated load / failure runs (docs/B4_LOAD_FAILURE.md).

Never deployed and never evidence about a real engine (that is docs/B2_ENGINE_CONTRACT.md). It
reproduces only what the gateway's scheme paths depend on, as measured for SGLang 0.5.18:

  * body `priority` (higher runs first) and `rid` on chat / completions; `/abort_request`
    matches a rid by prefix;
  * a fixed number of running slots, the rest queued highest priority first, FIFO for ties;
  * a closed client connection does NOT stop generation (the large tier kept generating after a
    stream close, contract section 3.3) unless --abort-on-disconnect;
  * usage in the last stream chunk and in the JSON body.

Requests are steered by markers in the last message: `b4acct=<id>` (recorded, so the run can
check that no account ever had two requests running here at once), `b4tok=<n>` tokens to
generate, `b4usage=<n>` completion tokens to report. Every request is appended to --log as
one JSON line when it ends: rid, account marker, priority, arrival, start, end, outcome.
"""
import argparse
import asyncio
import heapq
import itertools
import json
import re
import socket
import time
import uuid

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

MARK = re.compile(r"b4(acct|tok|usage)=([A-Za-z0-9_.-]+)")


class Engine:
    def __init__(self, slots: int, tps: float, log_path: str, abort_on_disconnect: bool):
        self.slots, self.tps, self.log_path = slots, tps, log_path
        self.abort_on_disconnect = abort_on_disconnect
        self.running: dict[str, dict] = {}
        self.waiting: list = []                     # heap of (-priority, seq, rid)
        self.reqs: dict[str, dict] = {}
        self.seq = itertools.count()
        self.overlaps = 0                           # an account with two requests here at once
        self.log = open(log_path, "a", buffering=1)

    def submit(self, body: dict, rid: str) -> dict:
        text = json.dumps(body.get("messages") or body.get("prompt") or "")
        marks = dict(MARK.findall(text))
        r = {"rid": rid, "acct": marks.get("acct"), "prio": body.get("priority"),
             "tokens": int(marks.get("tok", 8)), "usage": int(marks.get("usage", 0)) or None,
             "arrive": time.time(), "start": None, "end": None, "outcome": None,
             "q": asyncio.Queue(), "go": asyncio.Event(), "task": None}
        if rid in self.reqs:
            raise ValueError("duplicate rid")       # SGLang answers 400 (contract)
        if r["acct"] and any(o["acct"] == r["acct"] for o in self.reqs.values()):
            self.overlaps += 1                      # dispatched while the account's last one still runs
            r["overlap"] = True
        self.reqs[rid] = r
        prio = r["prio"] if isinstance(r["prio"], (int, float)) else 0
        heapq.heappush(self.waiting, (-prio, next(self.seq), rid))
        r["task"] = asyncio.create_task(self._run(r))
        self._schedule()
        return r

    def _schedule(self):
        while len(self.running) < self.slots and self.waiting:
            _p, _s, rid = heapq.heappop(self.waiting)
            r = self.reqs.get(rid)
            if r is None or r["end"] is not None:
                continue
            self.running[rid] = r
            r["start"] = time.time()
            r["go"].set()

    async def _run(self, r):
        try:
            await r["go"].wait()
            for i in range(r["tokens"]):
                await asyncio.sleep(1.0 / self.tps)
                await r["q"].put(("tok", i))
            r["outcome"] = "finished"
        except asyncio.CancelledError:
            r["outcome"] = r["outcome"] or "aborted"
        finally:
            self._end(r)
            await r["q"].put(("end", None))

    def _end(self, r):
        if r["end"] is not None:
            return
        r["end"] = time.time()
        self.running.pop(r["rid"], None)
        self.log.write(json.dumps({k: r.get(k) for k in ("rid", "acct", "prio", "arrive", "start", "end",
                                                          "outcome", "overlap")}) + "\n")
        self.reqs.pop(r["rid"], None)
        self._schedule()

    def abort(self, prefix: str) -> int:
        n = 0
        for rid, r in list(self.reqs.items()):
            if rid.startswith(prefix) and r["end"] is None:
                r["outcome"] = "aborted"
                r["task"].cancel()
                n += 1
        return n


def build(engine: Engine, served: str):
    async def health(_):
        return JSONResponse({"ok": True})

    async def models(_):
        return JSONResponse({"object": "list", "data": [{"id": served, "object": "model"}]})

    async def abort(request: Request):
        body = await request.json()
        return JSONResponse({"aborted": engine.abort(str(body.get("rid") or ""))})

    async def state(_):
        return JSONResponse({"running": [{"rid": r["rid"], "acct": r["acct"]} for r in engine.running.values()],
                             "waiting": len(engine.waiting), "overlaps": engine.overlaps})

    async def generate(request: Request):
        body = await request.json()
        rid = str(body.get("rid") or request.headers.get("x-override-rid") or uuid.uuid4().hex)
        try:
            r = engine.submit(body, rid)
        except ValueError as e:
            return JSONResponse({"error": {"message": str(e)}}, status_code=400)
        chat = request.url.path.endswith("/chat/completions")
        created, model = int(time.time()), body.get("model") or served

        def usage():
            n = r["usage"] or r["tokens"]
            return {"prompt_tokens": 10, "completion_tokens": n, "total_tokens": 10 + n}

        if not body.get("stream"):
            try:
                while (await r["q"].get())[0] != "end":
                    pass
            except asyncio.CancelledError:
                if engine.abort_on_disconnect:
                    r["task"].cancel()
                raise
            text = "x" * r["tokens"]
            choice = ({"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
                      if chat else {"index": 0, "text": text, "finish_reason": "stop"})
            return JSONResponse({"id": rid, "object": "chat.completion" if chat else "text_completion",
                                 "created": created, "model": model, "choices": [choice], "usage": usage()})

        async def events():
            obj = "chat.completion.chunk" if chat else "text_completion"
            try:
                while True:
                    kind, _ = await r["q"].get()
                    if kind == "end":
                        break
                    delta = {"delta": {"content": "x"}} if chat else {"text": "x"}
                    yield f"data: {json.dumps({'id': rid, 'object': obj, 'created': created, 'model': model, 'choices': [{'index': 0, **delta, 'finish_reason': None}]})}\n\n"
                if r["outcome"] == "finished":
                    fin = {"delta": {}} if chat else {"text": ""}
                    yield f"data: {json.dumps({'id': rid, 'object': obj, 'created': created, 'model': model, 'choices': [{'index': 0, **fin, 'finish_reason': 'stop'}]})}\n\n"
                    yield f"data: {json.dumps({'id': rid, 'object': obj, 'created': created, 'model': model, 'choices': [], 'usage': usage()})}\n\n"
                    yield "data: [DONE]\n\n"
            except asyncio.CancelledError:
                if engine.abort_on_disconnect:
                    r["task"].cancel()
                raise
        return StreamingResponse(events(), media_type="text/event-stream")

    return Starlette(routes=[
        Route("/health", health), Route("/v1/models", models), Route("/b4/state", state),
        Route("/abort_request", abort, methods=["POST"]),
        Route("/v1/chat/completions", generate, methods=["POST"]),
        Route("/v1/completions", generate, methods=["POST"]),
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--served", default="b4-small")
    ap.add_argument("--slots", type=int, default=64)
    ap.add_argument("--tps", type=float, default=200.0)
    ap.add_argument("--log", required=True)
    ap.add_argument("--abort-on-disconnect", action="store_true")
    a = ap.parse_args()
    engine_holder = {}

    async def serve():
        engine_holder["e"] = e = Engine(a.slots, a.tps, a.log, a.abort_on_disconnect)
        socks = []
        for fam, host in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):   # the gateway dials "localhost"
            s = socket.socket(fam, socket.SOCK_STREAM)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind((host, a.port))
            socks.append(s)
        server = uvicorn.Server(uvicorn.Config(build(e, a.served), log_level="warning", access_log=False))
        await server.serve(sockets=socks)
    asyncio.run(serve())


if __name__ == "__main__":
    main()
