#!/usr/bin/env python3
"""Local stand-in for one engine, for checking driver.py without a GPU (never deployed).

Each profile reproduces the behaviour MEASURED by probe job 91493 (docs/B2_ENGINE_CONTRACT.md,
docs/validation/b2-engine-contract.json): request-id and priority carriers per
route, queue order, preemption, abort, disconnect and duplicate ids, with ONE running slot and a
fixed token rate. It is a model of that evidence, not evidence itself.
"""
import argparse
import json
import queue
import select
import socket
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ALL = {"chat", "completions", "responses", "messages"}
_SGLANG = dict(family="sglang", order="higher", preempt=50, default=20, id_hdr="x-override-rid",
               prio_hdr="x-override-priority", abort=True, dup=400, greedy_n_reject=False,
               body_prio={"chat", "completions"},             # responses drops it
               body_id={"chat": "rid", "completions": "rid", "responses": "request_id"},
               nonstream_poll=1.5)                            # released ~1.6 s after a close
_VLLM = dict(family="vllm", preempt=None, default=0, id_hdr="x-request-id", prio_hdr="x-vllm-priority",
             abort=False, dup=None, greedy_n_reject=True,     # duplicates are served
             body_prio={"chat", "completions", "responses"}, prio_hdr_routes=ALL,
             id_hdr_routes={"chat", "completions", "messages"},
             body_id={"chat": "request_id", "completions": "request_id", "responses": "request_id"},
             stream_disconnect_aborts=True, nonstream_poll=0.02)
PROFILES = {
    # SGLang 0.5.18 (large): overrides applied in serving_chat (chat, and messages through it);
    # a closed STREAM was not aborted (one observation)
    "sglang-large": dict(_SGLANG, id_hdr_routes={"chat", "messages"}, prio_hdr_routes={"chat", "messages"},
                         stream_disconnect_aborts=False),
    # qwen38 (small): overrides only on the native route, so none on these four
    "sglang-small": dict(_SGLANG, id_hdr_routes=set(), prio_hdr_routes=set(), stream_disconnect_aborts=True),
    "vllm-fcfs": dict(_VLLM, order="fifo"),
    "vllm-prio": dict(_VLLM, order="lower"),
}
PATHS = {"/v1/chat/completions": "chat", "/v1/completions": "completions",
         "/v1/responses": "responses", "/v1/messages": "messages"}


class Req:
    seq = 0

    def __init__(self, rid, prio, n):
        Req.seq += 1
        self.rid, self.prio, self.n, self.seq = rid, prio, n, Req.seq
        self.produced, self.aborted, self.finish = 0, False, None
        self.q = queue.Queue()


class Engine(threading.Thread):
    def __init__(self, p, rate):
        super().__init__(daemon=True)
        self.p, self.rate = p, rate
        self.lock = threading.Lock()
        self.waiting, self.running = [], None

    def key(self, r):
        o = self.p["order"]
        return (-r.prio, r.seq) if o == "higher" else (r.prio, r.seq) if o == "lower" else (r.seq,)

    def active(self):
        with self.lock:
            return [r for r in self.waiting + ([self.running] if self.running else [])]

    def submit(self, r):
        with self.lock:
            self.waiting.append(r)

    def run(self):
        while True:
            with self.lock:
                for w in [w for w in self.waiting if w.aborted]:
                    self.waiting.remove(w)
                    w.q.put(("end", "abort"))
                if self.running is None and self.waiting:
                    self.running = min(self.waiting, key=self.key)
                    self.waiting.remove(self.running)
                r = self.running
                if r is not None and self.p["preempt"] is not None and self.waiting:
                    best = min(self.waiting, key=self.key)
                    if best.prio - r.prio > self.p["preempt"]:
                        self.waiting.remove(best)
                        self.waiting.append(r)
                        self.running = r = best
                if r is not None:
                    if r.aborted:
                        r.q.put(("end", "abort"))
                        self.running = None
                    else:
                        r.produced += 1
                        r.q.put(("tok", "w%d " % r.produced))
                        if r.produced >= r.n:
                            r.q.put(("end", r.finish))
                            self.running = None
            time.sleep(1.0 / self.rate)


def make_handler(p, eng, key):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, code, obj):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _authed(self):
            return self.headers.get("Authorization") == "Bearer " + key

        def do_GET(self):
            if self.path == "/health":
                return self._json(200, {})
            if self.path == "/metrics":
                act = eng.active()
                run = sum(1 for r in act if r is eng.running)
                names = (("sglang:num_running_reqs", "sglang:num_queue_reqs") if p["family"] == "sglang"
                         else ("vllm:num_requests_running", "vllm:num_requests_waiting"))
                text = '# HELP x\n%s{model_name="m"} %d\n%s{model_name="m"} %d\n' % (
                    names[0], run, names[1], len(act) - run)
                data = text.encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                return self.wfile.write(data)
            if not self._authed():
                return self._json(401, {"error": "unauthorized"})
            if self.path == "/v1/models":
                return self._json(200, {"data": [{"id": "b2c-probe"}]})
            return self._json(404, {"error": "not found"})

        def do_POST(self):
            if not self._authed():
                return self._json(401, {"error": "unauthorized"})
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            if self.path == "/abort_request" and p["abort"]:
                for r in eng.active():
                    if r.rid.startswith(body.get("rid", "\0")):
                        r.aborted = True
                return self._json(200, {})
            if self.path == "/v1/messages/count_tokens":
                return self._json(200, {"input_tokens": 7})
            route = PATHS.get(self.path)
            if route is None:
                return self._json(404, {"error": "not found"})
            hdrs = {k.lower(): v for k, v in self.headers.items()}
            rid = None
            if route in p["id_hdr_routes"] and p["id_hdr"] in hdrs:
                rid = hdrs[p["id_hdr"]]
            elif p["body_id"].get(route) in body:
                rid = body[p["body_id"][route]]
            rid = rid or uuid.uuid4().hex
            prio = p["default"]
            if "priority" in body and route != "messages":
                if not isinstance(body["priority"], int):
                    return self._json(400, {"error": "priority must be an integer"})
                if route in p["body_prio"]:
                    prio = body["priority"]
            if route in p["prio_hdr_routes"] and p["prio_hdr"] in hdrs:
                try:
                    prio = int(hdrs[p["prio_hdr"]])
                except ValueError:
                    if p["family"] == "sglang":
                        return self._json(400, {"error": "bad priority header"})
            if p["dup"] and any(r.rid == rid for r in eng.active()):
                return self._json(p["dup"], {"error": "duplicate request id"})
            if p["greedy_n_reject"] and int(body.get("n") or 1) > 1 and not body.get("temperature"):
                return self._json(400, {"error": "n must be 1 when using greedy sampling"})
            mx = int(body.get("max_tokens") or body.get("max_output_tokens") or 16)
            r = Req(rid, prio, mx if body.get("ignore_eos") else min(mx, 6))
            r.finish = "length" if r.n >= mx else "stop"
            eng.submit(r)
            ident = {"chat": "chatcmpl-", "completions": "cmpl-", "responses": "resp_"}.get(route)
            if ident:
                ident = (ident + rid) if p["family"] == "vllm" else rid
            else:                                    # messages: vLLM echoes the id, SGLang does not
                ident = "msg_" + (rid if p["family"] == "vllm" else uuid.uuid4().hex)
            if body.get("stream"):
                return self._stream(route, r, ident, body)
            return self._whole(route, r, ident, body)

        def _gone(self):
            try:
                rd, _, _ = select.select([self.connection], [], [], 0)
                return bool(rd) and self.connection.recv(1, socket.MSG_PEEK) == b""
            except OSError:
                return True

        def _whole(self, route, r, ident, body):
            text, fin, checked = "", None, time.monotonic()
            while fin is None:
                if time.monotonic() - checked > p["nonstream_poll"]:
                    checked = time.monotonic()
                    if self._gone():
                        r.aborted = True
                try:
                    kind, v = r.q.get(timeout=0.02)
                except queue.Empty:
                    continue
                if kind == "tok":
                    text += v
                else:
                    fin = v
            usage = {"prompt_tokens": 5, "completion_tokens": r.produced}
            if route == "messages":
                out = {"id": ident, "content": [{"type": "text", "text": text}], "usage": usage,
                       "stop_reason": "max_tokens" if fin == "length" else "end_turn"}
            elif route == "responses":
                out = {"id": ident, "status": "completed" if fin == "stop" else "incomplete", "usage": usage,
                       "output": [{"content": [{"type": "output_text", "text": text}]}]}
            else:
                ch = ({"index": 0, "message": {"content": text}, "finish_reason": fin} if route == "chat"
                      else {"index": 0, "text": text, "finish_reason": fin})
                out = {"id": ident, "choices": [ch] * int(body.get("n") or 1), "usage": usage}
            try:
                self._json(200, out)
            except OSError:
                pass

        def _sse(self, obj, event=None):
            data = obj if isinstance(obj, str) else json.dumps(obj)
            self.wfile.write(((("event: %s\n" % event) if event else "") + "data: %s\n\n" % data).encode())
            self.wfile.flush()

        def _stream(self, route, r, ident, body):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            try:
                if route == "responses":
                    self._sse({"type": "response.created", "response": {"id": ident}}, "response.created")
                if route == "messages":
                    self._sse({"type": "message_start", "message": {"id": ident}}, "message_start")
                while True:
                    kind, v = r.q.get()
                    if kind == "tok":
                        if route == "chat":
                            self._sse({"id": ident, "choices": [{"index": 0, "delta": {"content": v}}]})
                        elif route == "completions":
                            self._sse({"id": ident, "choices": [{"index": 0, "text": v}]})
                        elif route == "responses":
                            self._sse({"type": "response.output_text.delta", "delta": v})
                        else:
                            self._sse({"type": "content_block_delta", "delta": {"type": "text_delta", "text": v}})
                        continue
                    usage = {"prompt_tokens": 5, "completion_tokens": r.produced}
                    if route in ("chat", "completions"):
                        self._sse({"id": ident, "choices": [{"index": 0, "delta": {}, "finish_reason": v}]})
                        self._sse({"id": ident, "choices": [], "usage": usage})
                        self._sse("[DONE]")
                    elif route == "responses":
                        self._sse({"type": "response.completed", "response": {
                            "id": ident, "status": "completed" if v == "stop" else "incomplete", "usage": usage}})
                    else:
                        self._sse({"type": "message_delta", "usage": usage,
                                   "delta": {"stop_reason": "max_tokens" if v == "length" else "end_turn"}})
                        self._sse({"type": "message_stop"})
                    return
            except OSError:
                if p["stream_disconnect_aborts"]:
                    r.aborted = True
                    return
                while r.q.get()[0] != "end":     # client gone, the engine generates on
                    pass
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("profile", choices=sorted(PROFILES))
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--rate", type=float, default=400.0)
    a = ap.parse_args()
    eng = Engine(PROFILES[a.profile], a.rate)
    eng.start()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(PROFILES[a.profile], eng, a.key))
    srv.daemon_threads = True
    srv.serve_forever()


if __name__ == "__main__":
    main()
