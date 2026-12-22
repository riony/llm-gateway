"""llmgw_vllm_auth.py -- a keyed vLLM worker's key on EVERY route (v0.5.4).

vLLM's own --api-key / VLLM_API_KEY guards only paths under /v1, /v2, /inference and
/cohere (vllm/entrypoints/serve/middleware/authenticate.py, GUARDED_PREFIX; read in the
vllm-v0.31.0 image, job 89130). /invocations (the same inference as /v1), /tokenize,
/pause, /sleep, /collective_rpc and the rest stay open. A keyed vLLM worker therefore loads
this ASGI middleware through vLLM's own --middleware option, which vLLM adds last (so it
runs first) in every API-server process:

  * the key comes from the environment (LLMGW_WORKER_KEY), never a command line; without
    it, or with a trivially short one, the server does not start;
  * every HTTP request and websocket needs "Authorization: Bearer <key>" (exactly one
    Authorization header), compared in constant time, OPTIONS included;
  * open without the key: only GET/HEAD /health and /metrics (the job's idle loop and
    liveness checks), as on a keyed SGLang server;
  * lifespan and any other non-request scope pass through.

Standard library only: it runs in the container's Python and lives alone in its directory,
which the launcher binds into the container and puts on the path (nothing else shadowed).
"""
import hashlib
import hmac
import json
import os

ENV = "LLMGW_WORKER_KEY"
OPEN_PATHS = frozenset(["/health", "/metrics", "/metrics/"])
_BODY = json.dumps({"error": "Unauthorized"}).encode()


class WorkerKeyMiddleware:
    def __init__(self, app):
        key = os.environ.get(ENV, "")
        if len(key) < 16 or key != key.strip():
            raise RuntimeError("llmgw: %s missing or malformed; refusing to start without the worker key" % ENV)
        self.app = app
        self._digest = hashlib.sha256(key.encode()).digest()

    def _authorised(self, scope):
        values = [v for k, v in scope.get("headers") or () if k.lower() == b"authorization"]
        if len(values) != 1:
            return False
        scheme, _, param = values[0].partition(b" ")
        if scheme.lower() != b"bearer":
            return False
        return hmac.compare_digest(hashlib.sha256(param).digest(), self._digest)

    async def __call__(self, scope, receive, send):
        kind = scope.get("type")
        if kind not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        if kind == "http" and scope.get("method") in ("GET", "HEAD") and scope.get("path") in OPEN_PATHS:
            return await self.app(scope, receive, send)
        if self._authorised(scope):
            return await self.app(scope, receive, send)
        if kind == "websocket":
            # closing before accepting refuses the handshake (the server answers 403)
            await send({"type": "websocket.close", "code": 1008})
            return
        await send({"type": "http.response.start", "status": 401,
                    "headers": [(b"content-type", b"application/json"),
                                (b"content-length", str(len(_BODY)).encode()),
                                (b"www-authenticate", b"Bearer")]})
        await send({"type": "http.response.body", "body": _BODY})
