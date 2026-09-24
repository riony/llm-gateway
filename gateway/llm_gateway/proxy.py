"""HTTP proxy to the vLLM upstream + SSE keepalive during cold start.

Two surfaces:
  - `proxy_passthrough(...)`: when a worker is already ready.
  - `proxy_with_coldstart_sse(...)`: streams keepalive comments to the client
    while we boot a worker, then switches to a real upstream stream once the
    worker comes up.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from typing import AsyncIterator

import httpx
from fastapi import HTTPException
from fastapi.responses import StreamingResponse

from .config import GatewayConfig, ModelSpec
from .workers import WorkerRegistry, LocalForward

log = logging.getLogger("llm_gateway.proxy")

# Bounded-failure invalidation threshold: a transiently-slow forward is not torn
# down on the first timeout — but a wedged half-open tunnel (connectable, no
# data, worker still "ready") must not poison every request forever. N
# consecutive non-ConnectError failures => treat as dead.
_FORWARD_FAILURE_LIMIT = 3


async def _register_forward_failure(registry, fwd, immediate: bool) -> bool:
    """Record a forward failure; return True if it should now be invalidated.

    immediate=True (ConnectError — dead tunnel) always invalidates.
    otherwise increments fwd.consecutive_failures and invalidates only past
    _FORWARD_FAILURE_LIMIT.

    This helper acquires registry._forwards_lock itself (asyncio.Lock is NOT
    reentrant) — callers must NOT hold it, or the event loop deadlocks.

    Keys by (served, group) — MUST match the dup-serve fix in workers.py, which
    keys _forwards as dict[tuple[str,str], LocalForward]. Using the served name
    alone here would silently never match (the live registry is tuple-keyed),
    so every invalidation would be a no-op and wedged forwards would never heal.
    """
    if registry is None or fwd is None:
        return False
    if not immediate:
        # getattr, not direct attribute read: the `consecutive_failures` field is
        # a new addition to LocalForward. A partial deploy (proxy.py shipped
        # without the matching workers.py) must degrade gracefully — raising
        # AttributeError here, inside an exception handler, would turn every
        # transient timeout into an unhandled 500.
        n = getattr(fwd, "consecutive_failures", 0) + 1
        fwd.consecutive_failures = n
        if n < _FORWARD_FAILURE_LIMIT:
            return False
    served = fwd.served_name
    group = getattr(fwd.worker, "group", None) or "gateway-admin"
    try:
        key = registry._fkey(served, group)
    except AttributeError:
        key = (served, group)
    jid = (getattr(fwd.worker, "jobid", "") or "").split(".")[0]
    async with registry._forwards_lock:
        existing = registry._forwards.get(key)
        # v0.3.29: replica forwards (Phase 3b) live in a second map keyed by
        # jobid. Before this they were never matched here, so a wedged replica
        # tunnel had its counter zeroed and was never evicted (review finding).
        replicas = getattr(registry, "_replica_forwards", None)
        rkey = (jid, served)                          # v0.3.44: (jobid, served) — cohost jobs share a jobid
        rep = replicas.get(rkey) if isinstance(replicas, dict) else None
        if rep is not None and rep.local_port == fwd.local_port:
            replicas.pop(rkey, None)
            # v0.3.46: the job's in-flight count is NOT reset here. Other models of a
            # cohost job (and other requests on this tunnel) still hold their counts;
            # each request ends its own. Zeroing it let a replacement drain finish early.
            fwd.consecutive_failures = 0
            try:
                await registry.ssh.cancel_forward(fwd.local_port, fwd.worker.host, fwd.worker.port)
            except Exception as e:
                log.warning("cancel_forward (replica) failed during invalidation: %s", e)
            return True
        if existing and existing.local_port == fwd.local_port:
            fwd.consecutive_failures = 0  # reset so the rebuilt forward starts clean
            registry._forwards.pop(key, None)
            # Leak fix (2026-08-19): pop alone drops the dict record but leaves
            # the ssh -L listener live on the master. Every other invalidation
            # path (workers.py GC/drain/reap) cancels the forward before dropping
            # the record; this one didn't — leaking 400+ orphaned listeners and
            # causing "upstream error: " (empty str(e)) as the master's channels
            # exhaust. Cancel the tunnel before returning True.
            try:
                await registry.ssh.cancel_forward(
                    fwd.local_port, fwd.worker.host, fwd.worker.port)
            except Exception as e:
                log.warning("cancel_forward failed during invalidation: %s", e)
            return True
    return False

class _GuardedStreamingResponse(StreamingResponse):
    """StreamingResponse whose cleanup always runs (v0.3.46).

    When the client has already gone by the time the response starts (a non-streaming
    request that waited minutes for its headers, then timed out), Starlette cancels the
    send task before the body iterator is ever started. A never-started async generator
    has no frame, so its `finally` never runs: the in-flight count, the usage row and the
    upstream connection all leaked. This closes the iterator (running a started
    generator's `finally`) and then calls `on_close`, which is idempotent."""

    def __init__(self, content, *, on_close=None, **kw):
        super().__init__(content, **kw)
        self._on_close = on_close

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            aclose = getattr(self.body_iterator, "aclose", None)
            if aclose is not None:
                with contextlib.suppress(Exception):
                    await aclose()
            if self._on_close is not None:
                with contextlib.suppress(Exception):
                    await self._on_close()


class _StreamTail:
    """Remembers whether the SSE terminator has already gone to the client.

    v0.3.44: a stream is only 'complete' when the upstream iterator ends. A client
    that closes the connection right after `data: [DONE]` (the OpenAI SDKs do)
    got everything, so that close still counts as complete, not as a 499."""
    def __init__(self) -> None:
        self._tail = b""

    def feed(self, chunk: bytes) -> None:
        self._tail = (self._tail + bytes(chunk))[-64:]

    @property
    def done(self) -> bool:
        return b"data: [DONE]" in self._tail


# Headers we *don't* forward to the upstream. The httpx client manages
# Host/Content-Length/Connection on its own; passing them through corrupts
# the request.
_HOP_HEADERS = {
    "host", "content-length", "connection", "keep-alive",
    "transfer-encoding", "te", "trailer", "upgrade", "proxy-authorization",
    "proxy-authenticate", "accept-encoding",
}


def _scrub_headers(h: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in h.items() if k.lower() not in _HOP_HEADERS}


# ---------- direct pass-through ----------------------------------------------

async def _send_counted(client, req, fwd, inflight_end):
    """client.send(); on ANY failure release the in-flight slot before the
    caller's specific handlers run (they raise, so nothing else would)."""
    try:
        return await client.send(req, stream=True)
    except BaseException:
        inflight_end(fwd)
        raise


async def proxy_passthrough(
    method: str,
    path: str,
    fwd: LocalForward,
    body: bytes,
    headers: dict[str, str],
    cfg: GatewayConfig,
    scanner=None,   # UsageScanner | None — tee response bytes for accounting
    registry=None,  # WorkerRegistry | None — to invalidate dead forwards
) -> StreamingResponse:
    # Use localhost (not 127.0.0.1) — some campus web filters MITM
    # HTTP traffic whose Host: header contains a loopback literal.
    upstream = f"http://localhost:{fwd.local_port}{path}"
    log.info("proxy %s %s -> %s", method, path, upstream)
    # Granular timeouts: fail fast on connect (dead tunnel), allow long reads.
    # A single float would set ALL timeouts to the same value, meaning a
    # dead SSH forward hangs for the full 600s before erroring.
    timeout = httpx.Timeout(
        connect=5.0,
        read=float(cfg.upstream_request_timeout),
        write=30.0,
        pool=5.0,
    )
    client = httpx.AsyncClient(timeout=timeout)
    req = client.build_request(
        method, upstream, content=body, headers=_scrub_headers(headers)
    )
    # Phase 3b (v0.3.27): least-request routing reads this per-worker count.
    _inflight_end = getattr(registry, "inflight_end", None) or (lambda _f: None)
    if registry is not None and hasattr(registry, "inflight_begin"):
        registry.inflight_begin(fwd)
    try:
        upstream_resp = await _send_counted(client, req, fwd, _inflight_end)
    except asyncio.CancelledError:
        # v0.3.46: cancelled before the upstream answered. _send_counted already ended
        # the in-flight count; record the request and close the client before re-raising.
        with contextlib.suppress(Exception):
            await client.aclose()
        if scanner is not None:
            scanner.finish(499)
        raise
    except httpx.PoolTimeout as e:
        await client.aclose()
        if scanner is not None:
            scanner.finish(503)
        # Transient pool pressure is not a dead forward; count toward the
        # bounded threshold rather than tearing it down immediately.
        await _register_forward_failure(registry, fwd, immediate=False)
        raise HTTPException(status_code=503, detail=f"upstream pool timeout: {e}")
    except httpx.ConnectTimeout as e:
        await client.aclose()
        if scanner is not None:
            scanner.finish(504)
        await _register_forward_failure(registry, fwd, immediate=False)
        raise HTTPException(status_code=504, detail=f"upstream connect timeout: {e}")
    except httpx.ConnectError as e:
        await client.aclose()
        # ConnectError = the forward is genuinely dead (stale tunnel / refused),
        # NOT slow. Invalidate immediately so the next request re-opens.
        invalidated = await _register_forward_failure(registry, fwd, immediate=True)
        if invalidated:
            log.warning(
                "invalidated dead forward for %s (port %d): %s",
                fwd.served_name, fwd.local_port, e,
            )
        if scanner is not None:
            scanner.finish(502)
        raise HTTPException(status_code=502, detail=f"upstream connect failed: {e}")
    except Exception as e:
        await client.aclose()
        if scanner is not None:
            scanner.finish(502)
        # A read timeout / half-open tunnel is exactly what bounded invalidation
        # exists for: don't tear the forward down on the first failure, but do
        # once it's failed repeatedly (wedged, not merely slow).
        invalidated = await _register_forward_failure(registry, fwd, immediate=False)
        if invalidated:
            log.warning(
                "invalidated wedged forward for %s (port %d) after %d failures: %s",
                fwd.served_name, fwd.local_port, _FORWARD_FAILURE_LIMIT, e,
            )
        raise HTTPException(status_code=502, detail=f"upstream error: {e}")

    # v0.3.46: one idempotent finalizer shared by the body iterator and the guarded
    # response, so the request is accounted for exactly once whether the stream
    # completed, broke, was cancelled mid-body, or never started.
    tail = _StreamTail()
    closed = {"done": False}

    async def _finalize(outcome: str) -> None:
        if closed["done"]:
            return
        closed["done"] = True
        _inflight_end(fwd)
        with contextlib.suppress(Exception):
            await upstream_resp.aclose()
        with contextlib.suppress(Exception):
            await client.aclose()
        # Only a stream the upstream actually finished is a success (resets the
        # forward's failure counter, records the upstream status). An upstream failure
        # after the 200 headers is a 502 that counts toward forward invalidation. A
        # client that went away is a 499 and says nothing about the forward - unless
        # it left right after `data: [DONE]`, which is a delivered stream.
        if outcome == "complete" or (outcome == "cancelled" and tail.done):
            if fwd is not None and upstream_resp.status_code < 400:
                fwd.consecutive_failures = 0
            if scanner is not None:
                scanner.finish(upstream_resp.status_code)
        elif outcome == "upstream_error":
            if scanner is not None:
                scanner.finish(502)
            if await _register_forward_failure(registry, fwd, immediate=False):
                log.warning("invalidated wedged forward for %s (port %d) after %d failures (mid-stream)",
                            fwd.served_name, fwd.local_port, _FORWARD_FAILURE_LIMIT)
        elif scanner is not None:
            scanner.finish(499)

    async def body_iter() -> AsyncIterator[bytes]:
        outcome = "cancelled"
        try:
            async for chunk in upstream_resp.aiter_raw():
                tail.feed(chunk)
                if scanner is not None:
                    scanner.feed(chunk)
                yield chunk
            outcome = "complete"
        except Exception as e:
            outcome = "upstream_error"
            log.warning("upstream stream for %s failed mid-response (port %d): %s",
                        fwd.served_name, fwd.local_port, e)
            raise
        finally:
            await _finalize(outcome)

    out_headers = {
        k: v for k, v in upstream_resp.headers.items()
        if k.lower() not in {"transfer-encoding", "connection", "content-length"}
    }
    return _GuardedStreamingResponse(
        body_iter(),
        on_close=lambda: _finalize("cancelled"),
        status_code=upstream_resp.status_code,
        headers=out_headers,
        media_type=upstream_resp.headers.get("content-type"),
    )


# ---------- cold-start with SSE keepalive ------------------------------------

async def proxy_with_coldstart_sse(
    method: str,
    path: str,
    spec: ModelSpec,
    registry: WorkerRegistry,
    body: bytes,
    headers: dict[str, str],
    cfg: GatewayConfig,
    scanner=None,   # UsageScanner | None
    group=None,     # GroupSpec | None — billing/placement for the boot
) -> StreamingResponse:
    """Cold-start path for streaming endpoints.

    Emits SSE comments (`: ...\\n\\n`) while waiting for the worker, then
    transparently switches to the real upstream stream once ready.
    Comments are ignored by all spec-compliant SSE consumers.
    """

    async def gen() -> AsyncIterator[bytes]:
        started = time.monotonic()
        yield b": gateway connected\n\n"
        try:
            client: httpx.AsyncClient | None = None
            upstream_resp: httpx.Response | None = None
            counted_fwd = None
            try:
                async for phase, fwd in registry.ensure_ready_iter(spec, group):
                    elapsed = int(time.monotonic() - started)
                    if phase == "queued":
                        yield f": worker queued, {elapsed}s elapsed\n\n".encode()
                    elif phase == "booting":
                        yield f": loading model, {elapsed}s elapsed\n\n".encode()
                    elif phase == "ready" and fwd is not None:
                        yield f": worker ready after {elapsed}s, proxying\n\n".encode()
                        registry.inflight_begin(fwd)
                        counted_fwd = fwd
                        if scanner is not None and fwd.worker:
                            scanner.jobid = fwd.worker.jobid.split(".")[0]
                        # Use 'localhost' (not 127.0.0.1) — some campus web
                        # filters MITM HTTP traffic whose Host: contains a
                        # loopback literal and return a 403 block page.
                        upstream = f"http://localhost:{fwd.local_port}{path}"
                        timeout = httpx.Timeout(
                            connect=5.0,
                            read=float(cfg.upstream_request_timeout),
                            write=30.0,
                            pool=5.0,
                        )
                        client = httpx.AsyncClient(timeout=timeout)
                        req = client.build_request(
                            method, upstream, content=body, headers=_scrub_headers(headers)
                        )
                        try:
                            upstream_resp = await client.send(req, stream=True)
                        except httpx.ConnectError as e:
                            # Dead SSH forward (tunnel gone after master
                            # restart). Invalidate immediately so the next
                            # request re-opens instead of hitting a dead port.
                            await client.aclose()
                            client = None
                            invalidated = await _register_forward_failure(
                                registry, fwd, immediate=True)
                            if invalidated:
                                log.warning(
                                    "coldstart: invalidated dead forward "
                                    "for %s (port %d): %s",
                                    fwd.served_name, fwd.local_port, e,
                                )
                            if scanner is not None:
                                scanner.finish(502)
                            yield _sse_error(
                                f"upstream connect failed: {e}",
                                "upstream_connect_failed",
                            )
                            return
                        except httpx.ConnectTimeout as e:
                            await client.aclose()
                            client = None
                            if scanner is not None:
                                scanner.finish(504)
                            await _register_forward_failure(registry, fwd, immediate=False)
                            yield _sse_error(
                                f"upstream connect timeout: {e}",
                                "upstream_connect_timeout",
                            )
                            return
                        except Exception as e:
                            await client.aclose()
                            client = None
                            if scanner is not None:
                                scanner.finish(502)
                            invalidated = await _register_forward_failure(
                                registry, fwd, immediate=False)
                            if invalidated:
                                log.warning(
                                    "coldstart: invalidated wedged forward for %s "
                                    "(port %d) after %d failures: %s",
                                    fwd.served_name, fwd.local_port,
                                    _FORWARD_FAILURE_LIMIT, e,
                                )
                            yield _sse_error(
                                f"upstream error: {e}",
                                "upstream_error",
                            )
                            return
                        tail = _StreamTail()
                        try:
                            async for chunk in upstream_resp.aiter_raw():
                                tail.feed(chunk)
                                if scanner is not None:
                                    scanner.feed(chunk)
                                yield chunk
                        except (asyncio.CancelledError, GeneratorExit):
                            if tail.done:
                                # client closed after [DONE]: the stream was delivered
                                if upstream_resp.status_code < 400:
                                    fwd.consecutive_failures = 0
                                if scanner is not None:
                                    scanner.finish(upstream_resp.status_code)
                            raise
                        except Exception as e:
                            # v0.3.44: upstream broke after the 200 went out. Record a
                            # 502 (not the 499 the finally below would write), count it
                            # against the forward, and tell the client in-band.
                            log.warning("coldstart: upstream stream for %s failed mid-response: %s",
                                        fwd.served_name, e)
                            if scanner is not None:
                                scanner.finish(502)
                            if await _register_forward_failure(registry, fwd, immediate=False):
                                log.warning("coldstart: invalidated wedged forward for %s (port %d) mid-stream",
                                            fwd.served_name, fwd.local_port)
                            yield _sse_error(f"upstream stream failed: {e}", "upstream_stream_error")
                            return
                        if upstream_resp.status_code < 400:
                            # healthy stream — reset the bounded-failure counter
                            fwd.consecutive_failures = 0
                        if scanner is not None:
                            scanner.finish(upstream_resp.status_code)
                        return
                    elif phase == "failed":
                        yield _sse_error("worker boot failed", "boot_failed")
                        return
                    elif phase == "timeout":
                        yield _sse_error(
                            f"worker did not boot within {cfg.cold_start_max_seconds}s",
                            "cold_start_timeout",
                        )
                        return
            finally:
                if counted_fwd is not None:
                    registry.inflight_end(counted_fwd)
                if upstream_resp is not None:
                    await upstream_resp.aclose()
                if client is not None:
                    await client.aclose()
                # Client disconnects mid-stream: bill what was generated so
                # far (finish() is idempotent — no-op if already finished).
                if scanner is not None:
                    scanner.finish(499)
        except asyncio.CancelledError:
            log.info("client disconnected mid-coldstart for %s", spec.served_name)
            raise
        except Exception as e:
            log.exception("coldstart stream failed: %s", e)
            yield _sse_error(str(e), "gateway_error")

    async def _coldstart_close() -> None:
        # A generator that never started claimed nothing but still owes a usage row.
        if scanner is not None:
            scanner.finish(499)

    return _GuardedStreamingResponse(
        gen(),
        on_close=_coldstart_close,
        status_code=200,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


def _sse_error(message: str, code: str) -> bytes:
    # Emit an OpenAI-compatible error frame, then [DONE], so clients can parse.
    payload = {"error": {"message": message, "type": "gateway_error", "code": code}}
    return f"data: {json.dumps(payload)}\n\ndata: [DONE]\n\n".encode()
