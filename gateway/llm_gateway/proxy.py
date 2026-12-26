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
from .slots import SlotRefused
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


_CLIENT_CREDENTIAL_HEADERS = {"authorization", "x-api-key", "api-key", "proxy-authorization"}


def _upstream_headers(h: dict[str, str], fwd, registry) -> dict[str, str]:
    """v0.4.0: an identity worker runs as a group's own account; it gets ITS per-job key and
    never the client's gateway token (review of 725fbdc). B2a: the same for a keyed
    gateway-launched worker. Every other worker: the client's headers as before.

    B2a: every client-sent x-override-* header is dropped, for every worker. A keyed server
    runs with SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES=1, where x-override-rid and
    x-override-priority set the request id and priority; only the gateway may set them."""
    out = {k: v for k, v in _scrub_headers(h).items() if not k.lower().startswith("x-override-")}
    bearer_fn = getattr(registry, "worker_bearer", None)
    bearer = bearer_fn(getattr(fwd, "worker", None)) if callable(bearer_fn) else None
    if bearer is None:
        return out
    # every header the gateway itself accepts as a credential (auth._extract_bearer:
    # Authorization, x-api-key) -- review of f2cc64f, finding 1
    out = {k: v for k, v in out.items() if k.lower() not in _CLIENT_CREDENTIAL_HEADERS}
    if bearer:
        out["Authorization"] = f"Bearer {bearer}"
    else:
        log.error("identity worker %s: no worker key; forwarding WITHOUT credentials (it will refuse)",
                  getattr(getattr(fwd, "worker", None), "jobid", "?"))
    return out


def _mark(scanner, event: str) -> None:
    """v0.4.2 event timing; a scanner without mark() (a stand-in, a partial deploy) is fine."""
    fn = getattr(scanner, "mark", None)
    if callable(fn):
        fn(event)


# ---------- B2.1: requests holding a concurrency slot -------------------------

_PUMP_END = object()
_NOT_DELIVERED = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)


class _EngineEnd:
    """B2.1 (review of ef032d4, finding 1): a clean HTTP end is not proof that the ENGINE
    finished. A slot is released only on the protocol's own terminal evidence: on an SSE
    stream, `data: [DONE]` (OpenAI chat/completions), a Responses `response.completed` or
    `response.incomplete`, or an Anthropic `message_stop`; on any other response, a body that
    is exactly one complete JSON document (an error answer included: the engine refused it).
    An `error` event is not evidence (the engine may still hold the request). Whatever else
    ends leaves the slot uncertain."""

    _TERMINAL = {"message_stop", "response.completed", "response.incomplete"}
    _CAP = 64 << 20

    def __init__(self, content_type: str | None):
        self.sse = "text/event-stream" in (content_type or "").lower()
        self.seen = False
        self._buf = bytearray()
        self._overflow = False

    def feed(self, chunk: bytes) -> None:
        if self._overflow or (self.sse and self.seen):
            return
        self._buf += chunk
        if self.sse:
            while True:
                i = self._buf.find(b"\n")
                if i < 0:
                    break
                line = bytes(self._buf[:i]).strip()
                del self._buf[:i + 1]
                self._line(line)
        if len(self._buf) > self._CAP:
            self._overflow, self._buf = True, bytearray()      # cannot verify: uncertain

    def _line(self, line: bytes) -> None:
        if line.startswith(b"event:"):
            self.seen = self.seen or line[6:].strip().decode("utf-8", "replace") in self._TERMINAL
        elif line.startswith(b"data:"):
            payload = line[5:].strip()
            if payload == b"[DONE]":
                self.seen = True
            elif b'"type"' in payload:
                try:
                    d = json.loads(payload)
                except ValueError:
                    return
                if isinstance(d, dict) and d.get("type") in self._TERMINAL:
                    self.seen = True

    def complete(self) -> bool:
        if self._overflow:
            return False
        if self.sse:
            if self._buf and not self.seen:
                self._line(bytes(self._buf).strip())           # a last line without its newline
            return self.seen
        try:
            json.loads(bytes(self._buf))
            return True
        except ValueError:
            return False


class _SlotPump:
    """B2.1 (docs/B2_SLOTS.md): the worker's response to a scheme request that holds a
    concurrency slot is read by its OWN task, so a client that leaves never interrupts the
    upstream read (Starlette cancels the response task inside that read, which would leave the
    stream unusable). Chunks go to the client while it listens; once it has gone the pump asks
    the engine to stop (best effort, only where the request carried an id) and reads on to the
    engine's end. The slot is released only there; a read that fails leaves it uncertain.
    The pump owns the response, the client and the in-flight count from here on."""

    def __init__(self, upstream_resp, client, fwd, registry, slot, inflight_end):
        self.resp, self.client, self.fwd, self.registry = upstream_resp, client, fwd, registry
        self.slot, self.inflight_end = slot, inflight_end
        self.q: asyncio.Queue = asyncio.Queue(maxsize=64)
        self.client_gone = False
        self.task = slot.svc.spawn(self._run())

    async def _run(self) -> None:
        err = None
        end = _EngineEnd(self.resp.headers.get("content-type"))
        try:
            async for chunk in self.resp.aiter_raw():
                end.feed(chunk)
                if not self.client_gone:
                    await self.q.put(chunk)
            if end.complete():
                await self.slot.done("drained" if self.client_gone else "complete")
            else:
                await self.slot.lost("upstream ended without the engine's terminal event")
        except Exception as e:
            err = e
            # Review of 9e1f47d: evidence already read stays evidence. A transport failure
            # AFTER the engine's terminal event (or a complete JSON answer) does not undo the
            # engine's completion: release, and leave the failure to the client and the
            # forward's accounting (the consumer still gets it). Without that evidence, held.
            if end.complete():
                log.warning("upstream for %s failed after the engine's terminal event (%s); slot released",
                            self.fwd.served_name, type(e).__name__)
                await self.slot.done(f"terminal event read, then {type(e).__name__}")
            else:
                await self.slot.lost(f"upstream read failed: {type(e).__name__}")
        finally:
            self.inflight_end(self.fwd)
            with contextlib.suppress(Exception):
                await self.resp.aclose()
            with contextlib.suppress(Exception):
                await self.client.aclose()
        if not self.client_gone:
            await self.q.put(err if err is not None else _PUMP_END)

    def client_left(self) -> None:
        if self.client_gone:
            return
        self.client_gone = True
        while not self.q.empty():
            self.q.get_nowait()
        if not self.task.done():
            self.slot.svc.counters["drains"] += 1
            self.slot.svc.spawn(self.slot.abort_upstream(self.fwd, self.registry))


async def _slot_after_send(send_task, client, fwd, registry, slot, inflight_end) -> None:
    """B2.1: the client left before the worker answered. The engine may already be working,
    so the exchange continues here: an answer is drained to its end, a request that never
    reached the worker is released, any other failure leaves the slot uncertain."""
    try:
        resp = await send_task
    except _NOT_DELIVERED as e:              # _send_counted already ended the in-flight count
        await slot.done(f"not delivered ({type(e).__name__})")
        with contextlib.suppress(Exception):
            await client.aclose()
        return
    except BaseException as e:
        await slot.lost(f"upstream failed before answering: {type(e).__name__}")
        with contextlib.suppress(Exception):
            await client.aclose()
        return
    _SlotPump(resp, client, fwd, registry, slot, inflight_end).client_left()


def _slot_response(upstream_resp, client, fwd, registry, slot, scanner, inflight_end) -> StreamingResponse:
    """proxy_passthrough's response for a slot request: the client reads from the pump."""
    pump = _SlotPump(upstream_resp, client, fwd, registry, slot, inflight_end)
    tail = _StreamTail()
    closed = {"done": False}
    status = upstream_resp.status_code

    async def _finish(outcome: str) -> None:
        if closed["done"]:
            return
        closed["done"] = True
        if outcome == "cancelled":
            pump.client_left()
        if outcome == "complete" or (outcome == "cancelled" and tail.done):
            if status < 400:
                fwd.consecutive_failures = 0
            if scanner is not None:
                scanner.finish(status)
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
            while True:
                item = await pump.q.get()
                if item is _PUMP_END:
                    outcome = "complete"
                    break
                if isinstance(item, Exception):
                    outcome = "upstream_error"
                    log.warning("upstream stream for %s failed mid-response (port %d): %s",
                                fwd.served_name, fwd.local_port, item)
                    raise item
                tail.feed(item)
                if scanner is not None:
                    scanner.feed(item)
                yield item
        finally:
            await _finish(outcome)

    out_headers = {
        k: v for k, v in upstream_resp.headers.items()
        if k.lower() not in {"transfer-encoding", "connection", "content-length"}
    }
    return _GuardedStreamingResponse(
        body_iter(),
        on_close=lambda: _finish("cancelled"),
        status_code=status,
        headers=out_headers,
        media_type=upstream_resp.headers.get("content-type"),
    )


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
    slot=None,      # B2.1 slots.Slot | None — a scheme request's concurrency slot
    extra_headers=None,  # B2.2: gateway headers (priority carriers), added after the filtering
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
    extra: dict = dict(extra_headers or {})
    if slot is not None:
        # B2.1: write-ahead -- the slot is marked dispatched BEFORE the request leaves; if
        # that cannot be recorded the request is not sent. Then the slot's request id goes
        # into whichever carrier this engine honours.
        _w = getattr(fwd, "worker", None)
        _keyed = bool(getattr(_w, "worker_key", False))
        try:
            await slot.dispatch(getattr(_w, "jobid", "") or "", _keyed)
        except SlotRefused as e:
            await client.aclose()
            if scanner is not None:
                scanner.finish(e.status)
            raise HTTPException(status_code=e.status, detail=e.detail, headers=e.headers())
        body, slot_extra = slot.apply_carrier(body, path.lstrip("/"), _keyed)
        extra.update(slot_extra)
    req = client.build_request(
        method, upstream, content=body, headers={**_upstream_headers(headers, fwd, registry), **extra}
    )
    # Phase 3b (v0.3.27): least-request routing reads this per-worker count.
    _inflight_end = getattr(registry, "inflight_end", None) or (lambda _f: None)
    if registry is not None and hasattr(registry, "inflight_begin"):
        registry.inflight_begin(fwd)
    if scanner is not None:
        scanner.forwarded = True        # v0.3.64: handed to the worker (unset below if it never got there)
        _mark(scanner, "dispatched")    # v0.4.2: event timing
    send_task = None
    try:
        if slot is None:
            upstream_resp = await _send_counted(client, req, fwd, _inflight_end)
        else:
            # B2.1: shielded, so a client that leaves does not cancel the exchange itself
            send_task = asyncio.ensure_future(_send_counted(client, req, fwd, _inflight_end))
            upstream_resp = await asyncio.shield(send_task)
    except asyncio.CancelledError:
        if slot is not None:
            # B2.1: the engine may already be working; settle the slot from its answer. That
            # task owns settlement from now on: the request handler must not touch the slot.
            slot.hand_off()
            slot.svc.spawn(_slot_after_send(send_task, client, fwd, registry, slot, _inflight_end))
            if scanner is not None:
                scanner.finish(499)
            raise
        # v0.3.46: cancelled before the upstream answered. _send_counted already ended
        # the in-flight count; record the request and close the client before re-raising.
        with contextlib.suppress(Exception):
            await client.aclose()
        if scanner is not None:
            scanner.finish(499)
        raise
    except httpx.PoolTimeout as e:
        await client.aclose()
        if slot is not None:
            await slot.done("not delivered (PoolTimeout)")
        if scanner is not None:
            scanner.forwarded = False   # never left the gateway
            scanner.finish(503)
        # Transient pool pressure is not a dead forward; count toward the
        # bounded threshold rather than tearing it down immediately.
        await _register_forward_failure(registry, fwd, immediate=False)
        raise HTTPException(status_code=503, detail=f"upstream pool timeout: {e}")
    except httpx.ConnectTimeout as e:
        await client.aclose()
        if slot is not None:
            await slot.done("not delivered (ConnectTimeout)")
        if scanner is not None:
            scanner.forwarded = False   # never reached the worker
            scanner.finish(504)
        await _register_forward_failure(registry, fwd, immediate=False)
        raise HTTPException(status_code=504, detail=f"upstream connect timeout: {e}")
    except httpx.ConnectError as e:
        await client.aclose()
        if slot is not None:
            await slot.done("not delivered (ConnectError)")
        # ConnectError = the forward is genuinely dead (stale tunnel / refused),
        # NOT slow. Invalidate immediately so the next request re-opens.
        invalidated = await _register_forward_failure(registry, fwd, immediate=True)
        if invalidated:
            log.warning(
                "invalidated dead forward for %s (port %d): %s",
                fwd.served_name, fwd.local_port, e,
            )
        if scanner is not None:
            scanner.forwarded = False   # refused: never reached the worker
            scanner.finish(502)
        raise HTTPException(status_code=502, detail=f"upstream connect failed: {e}")
    except Exception as e:
        await client.aclose()
        if slot is not None:
            await slot.lost(f"upstream failed before answering: {type(e).__name__}")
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

    if slot is not None:
        return _slot_response(upstream_resp, client, fwd, registry, slot, scanner, _inflight_end)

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
    body_for=None,  # v0.3.64: (WorkerInfo) -> bytes, the body as sent to the worker that came up
    slot=None,      # B2.1 slots.Slot | None — reserved during the boot, dispatched at the send
    headers_for=None,  # B2.2: (WorkerInfo) -> (client headers, gateway headers added after filtering)
    dispatch_refusal=None,  # B2.2: (WorkerInfo) -> str | None; refuses before dispatch when non-None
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
                        if dispatch_refusal is not None:
                            why = dispatch_refusal(fwd.worker)
                            if why is not None:
                                if scanner is not None:
                                    scanner.forwarded = False
                                    scanner.finish(503)
                                yield _sse_error(why, "scheme_priority_unavailable")
                                return
                        up_body = body_for(fwd.worker) if body_for else body
                        client_headers, extra = headers_for(fwd.worker) if headers_for else (headers, {})
                        extra = dict(extra)
                        yield f": worker ready after {elapsed}s, proxying\n\n".encode()
                        registry.inflight_begin(fwd)
                        counted_fwd = fwd
                        if scanner is not None:
                            _mark(scanner, "boot_ready")
                            if fwd.worker:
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
                        if slot is not None:
                            # B2.1: write-ahead dispatch mark, then the request-id carrier
                            _keyed = bool(getattr(fwd.worker, "worker_key", False))
                            try:
                                await slot.dispatch(getattr(fwd.worker, "jobid", "") or "", _keyed)
                            except SlotRefused as e:
                                await client.aclose()
                                client = None
                                if scanner is not None:
                                    scanner.finish(e.status)
                                yield _sse_error(e.detail, "concurrency_slot")
                                return
                            up_body, slot_extra = slot.apply_carrier(up_body, path.lstrip("/"), _keyed)
                            extra.update(slot_extra)
                        req = client.build_request(
                            method, upstream,
                            content=up_body,
                            headers={**_upstream_headers(client_headers, fwd, registry), **extra}
                        )
                        if scanner is not None:
                            scanner.forwarded = True    # v0.3.64: handed to the worker
                            _mark(scanner, "dispatched")
                        send_task = None
                        if slot is not None:
                            # B2.1: the in-flight count now ends with a failed send or the pump
                            counted_fwd = None
                            send_task = asyncio.ensure_future(
                                _send_counted(client, req, fwd, registry.inflight_end))
                        try:
                            if send_task is None:
                                upstream_resp = await client.send(req, stream=True)
                            else:
                                try:
                                    upstream_resp = await asyncio.shield(send_task)
                                except asyncio.CancelledError:
                                    slot.hand_off()
                                    slot.svc.spawn(_slot_after_send(send_task, client, fwd, registry, slot,
                                                                    registry.inflight_end))
                                    client = None
                                    raise
                        except httpx.ConnectError as e:
                            # Dead SSH forward (tunnel gone after master
                            # restart). Invalidate immediately so the next
                            # request re-opens instead of hitting a dead port.
                            await client.aclose()
                            client = None
                            if slot is not None:
                                await slot.done("not delivered (ConnectError)")
                            invalidated = await _register_forward_failure(
                                registry, fwd, immediate=True)
                            if invalidated:
                                log.warning(
                                    "coldstart: invalidated dead forward "
                                    "for %s (port %d): %s",
                                    fwd.served_name, fwd.local_port, e,
                                )
                            if scanner is not None:
                                scanner.forwarded = False
                                scanner.finish(502)
                            yield _sse_error(
                                f"upstream connect failed: {e}",
                                "upstream_connect_failed",
                            )
                            return
                        except httpx.ConnectTimeout as e:
                            await client.aclose()
                            client = None
                            if slot is not None:
                                await slot.done("not delivered (ConnectTimeout)")
                            if scanner is not None:
                                scanner.forwarded = False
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
                            if slot is not None:
                                await (slot.done("not delivered (PoolTimeout)") if isinstance(e, httpx.PoolTimeout)
                                       else slot.lost(f"upstream failed before answering: {type(e).__name__}"))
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
                        if slot is not None:
                            # B2.1: the pump owns the response, the client and the in-flight
                            # count; this generator only relays what it reads.
                            status = upstream_resp.status_code
                            pump = _SlotPump(upstream_resp, client, fwd, registry, slot, registry.inflight_end)
                            upstream_resp, client = None, None
                            tail = _StreamTail()
                            failure = None
                            try:
                                while True:
                                    item = await pump.q.get()
                                    if item is _PUMP_END:
                                        break
                                    if isinstance(item, Exception):
                                        failure = item
                                        break
                                    tail.feed(item)
                                    if scanner is not None:
                                        scanner.feed(item)
                                    yield item
                            except (asyncio.CancelledError, GeneratorExit):
                                pump.client_left()
                                if tail.done and scanner is not None:
                                    scanner.finish(status)
                                raise
                            if failure is not None:
                                log.warning("coldstart: upstream stream for %s failed mid-response: %s",
                                            fwd.served_name, failure)
                                if scanner is not None:
                                    scanner.finish(502)
                                if await _register_forward_failure(registry, fwd, immediate=False):
                                    log.warning("coldstart: invalidated wedged forward for %s (port %d) mid-stream",
                                                fwd.served_name, fwd.local_port)
                                yield _sse_error(f"upstream stream failed: {failure}", "upstream_stream_error")
                                return
                            if status < 400:
                                fwd.consecutive_failures = 0
                            if scanner is not None:
                                scanner.finish(status)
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
                            f"worker did not boot within "
                            f"{registry.cold_start_seconds(spec.served_name, group.name if group else None)}s",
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
                # B2.1: a boot that failed, timed out or lost its client never dispatched
                if slot is not None and slot.state == "reserved":
                    slot.svc.spawn(slot.done("never dispatched"))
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
        if slot is not None and slot.state == "reserved":
            slot.svc.spawn(slot.done("never dispatched"))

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
