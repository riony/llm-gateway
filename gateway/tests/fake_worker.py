"""A fake SGLang/vLLM worker for contract tests (Phase 0.CI, 2026-09-06).

Speaks just enough OpenAI-compatible HTTP for the gateway's proxy path:
POST /v1/chat/completions (stream and non-stream, with a trailing `usage`),
GET /health. Runs in a thread on an ephemeral localhost port. Lets most
gateway logic — auth, ACL, routing, forward bookkeeping, SSE passthrough,
usage accounting — be tested with no GPU and no cluster.
"""
from __future__ import annotations
import json, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeWorker:
    def __init__(self, *, chunks: int = 3, prompt_tokens: int = 7,
                 completion_tokens: int = 5, status: int = 200, delay: float = 0.0):
        self.chunks, self.prompt_tokens, self.completion_tokens = chunks, prompt_tokens, completion_tokens
        self.status, self.delay = status, delay
        self.error_body: dict | None = None     # the JSON answered with a non-200 status
        self.send_usage = True                  # False: a 200 that reports no usage
        self.requests: list[dict] = []          # every body the gateway forwarded
        fw = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass     # keep pytest output clean

            def do_GET(self):
                if self.path == "/health":
                    self._json(200, {"status": "ok"})
                else:
                    self._json(404, {"error": "no such path"})

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                fw.requests.append({"path": self.path, "body": body,
                                    "headers": dict(self.headers)})
                if fw.status != 200:
                    self._json(fw.status, fw.error_body if fw.error_body is not None
                               else {"error": f"fake worker status {fw.status}"})
                    return
                if fw.delay:
                    time.sleep(fw.delay)
                usage = {"prompt_tokens": fw.prompt_tokens,
                         "completion_tokens": fw.completion_tokens,
                         "total_tokens": fw.prompt_tokens + fw.completion_tokens}
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    for i in range(fw.chunks):
                        ev = {"id": "fake", "object": "chat.completion.chunk",
                              "model": body.get("model"),
                              "choices": [{"index": 0, "delta": {"content": f"tok{i} "},
                                           "finish_reason": None}]}
                        self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode()); self.wfile.flush()
                    fin = {"id": "fake", "object": "chat.completion.chunk", "model": body.get("model"),
                           "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                           **({"usage": usage} if fw.send_usage else {})}
                    self.wfile.write(f"data: {json.dumps(fin)}\n\n".encode())
                    self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
                else:
                    self._json(200, {"id": "fake", "object": "chat.completion",
                                     "model": body.get("model"),
                                     "choices": [{"index": 0, "finish_reason": "stop",
                                                  "message": {"role": "assistant",
                                                              "content": "tok0 tok1 tok2"}}],
                                     **({"usage": usage} if fw.send_usage else {})})

            def _json(self, code, obj):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self._srv.daemon_threads = True
        self.port = self._srv.server_address[1]
        self._t = threading.Thread(target=self._srv.serve_forever, daemon=True)

    def start(self):
        self._t.start(); return self

    def stop(self):
        self._srv.shutdown(); self._srv.server_close()
