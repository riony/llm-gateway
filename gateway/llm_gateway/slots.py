"""Phase B slice B2.1: account-wide concurrency slots for free-scheme accounts (docs/B2_SLOTS.md).

One outstanding generation request per (account_id, canonical model), across tokens, aliases,
API formats, workers and both gateways; a second request gets 429, an unanswerable store 503.
Legacy tenants never reach this module. `[scheme] concurrency = "off"` (the default) means no
SlotService at all.

Lifecycle of one request (Slot): acquire (reserved) before any boot or wait; `dispatch` writes
ahead, immediately before the upstream send; `done` when the holder read the upstream response
to its end (or it never reached the worker); `lost` when the holder lost the upstream before
its end (the slot then stays held, uncertain, until evidence). A store write that fails is
queued and retried by the service loop, which also renews this instance's rows, reconciles
dead holders and releases uncertain slots whose worker job PBS confirms finished.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
import socket
from dataclasses import dataclass

from .db import slots as store

log = logging.getLogger("llm_gateway.slots")

ROUTES = ("v1/chat/completions", "v1/completions", "v1/responses", "v1/messages", "v1/embeddings")
MODES = ("off", "enforce", "invalid")
REQUEST_ID_HEX = 32          # fixed length: SGLang's /abort_request matches by prefix
ABORT_SECONDS = 3.0


async def _store_call(call, seconds):
    """Keep the store await in the caller's task: wait_for can lose a simultaneous
    completion/cancellation on Python 3.11. Check cancellation before publishing
    a result even when the store coroutine completes without yielding."""
    async with asyncio.timeout(seconds):
        result = await call
        await asyncio.sleep(0)
        return result


@dataclass(frozen=True)
class SlotSettings:
    mode: str = "off"                       # off | enforce | invalid (scheme requests fail closed)
    retry_after_seconds: int = 5
    renew_seconds: float = 30.0
    holder_dead_seconds: float = 120.0
    store_seconds: float = 3.0              # asyncio deadline on every request-path store call
    problems: tuple = ()                    # malformed settings that fell back (shown in /health)

    @property
    def enforced(self) -> bool:
        return self.mode == "enforce"

    @property
    def applies(self) -> bool:
        """Scheme generation requests go through slots (enforce) or are refused (invalid)."""
        return self.mode != "off"


def parse_settings(raw) -> SlotSettings:
    """`[scheme] concurrency` and its tunables (review of ef032d4, finding 2: a typo must not
    remove the limit). Only an absent setting or an explicit "off" opts out. "enforce" stays
    enforced: a malformed tunable falls back to its default and is reported (log, /health).
    Any other mode is "invalid": its intent is unknown, so scheme generation requests fail
    closed (503) until it is fixed. Legacy traffic is unaffected either way."""
    d = SlotSettings()
    if not isinstance(raw, dict) or raw.get("concurrency") is None:
        return d
    mode = str(raw.get("concurrency")).strip().lower()
    if mode == "off":
        return d
    if mode != "enforce":
        log.error("[config] [scheme] concurrency=%r is not off|enforce: scheme requests are REFUSED (503) "
                  "until it is fixed", raw.get("concurrency"))
        return SlotSettings(mode="invalid", problems=(f"concurrency={raw.get('concurrency')!r}",))
    problems = []

    def tunable(key, default, conv):
        if key not in raw:
            return default
        try:
            return conv(raw[key])
        except (TypeError, ValueError):
            problems.append(f"{key}={raw[key]!r}")
            log.error("[config] [scheme] %s=%r is invalid; enforcing with the default %r", key, raw[key], default)
            return default
    s = SlotSettings(
        mode="enforce",
        retry_after_seconds=tunable("concurrency_retry_after_seconds", d.retry_after_seconds,
                                    lambda v: max(1, min(600, int(v)))),
        renew_seconds=tunable("concurrency_renew_seconds", d.renew_seconds, lambda v: max(5.0, float(v))),
        holder_dead_seconds=tunable("concurrency_holder_dead_seconds", d.holder_dead_seconds, float),
        store_seconds=tunable("concurrency_store_seconds", d.store_seconds, lambda v: max(0.5, min(10.0, float(v)))),
    )
    if s.holder_dead_seconds < 3 * s.renew_seconds:
        log.warning("[config] [scheme] concurrency_holder_dead_seconds raised to 3x renew (%.0fs)", 3 * s.renew_seconds)
        s = SlotSettings(**{**s.__dict__, "holder_dead_seconds": 3 * s.renew_seconds})
    return SlotSettings(**{**s.__dict__, "problems": tuple(problems)})


class SlotRefused(Exception):
    """The request is not served: 429 (slot taken) or 503 (store cannot answer)."""

    def __init__(self, status: int, detail: str, retry_after: int | None = None):
        super().__init__(detail)
        self.status, self.detail, self.retry_after = status, detail, retry_after

    def headers(self) -> dict:
        return {"Retry-After": str(self.retry_after)} if self.retry_after else {}


def carrier(backend: str, path: str, keyed: bool):
    """How the slot's request id reaches the engine (docs/B2_ENGINE_CONTRACT.md 3.2), or None.
    SGLang: body `rid` on chat and completions; `x-override-rid` on messages, which a keyed
    worker applies (0.5.18; qwen38 ignores it, so an abort there simply does nothing)."""
    if backend != "sglang":
        return None
    if path in ("v1/chat/completions", "v1/completions"):
        return ("body", "rid")
    if path == "v1/messages" and keyed:
        return ("header", "x-override-rid")
    return None


class Slot:
    def __init__(self, svc: "SlotService", account_id: str, model: str, route: str, request_id: str,
                 generation: int, backend: str):
        self.svc, self.account_id, self.model, self.route = svc, account_id, model, route
        self.request_id, self.generation, self.backend = request_id, generation, backend
        self.state = "reserved"          # reserved | dispatched | released | uncertain
        self.worker = ""
        self.keyed = False
        self.handed_off = False          # a background task owns settlement (hand_off)

    def hand_off(self) -> None:
        """The proxy moved this exchange to a background task, which alone settles the slot
        from what the engine answers. The request handler must not settle it any more (review
        of ef032d4, finding 4: it marked the slot uncertain, and the later confirmed
        completion could no longer release it)."""
        self.handed_off = True

    @property
    def key(self):
        return (self.account_id, self.model, self.generation)

    @property
    def settled(self) -> bool:
        return self.state in ("released", "uncertain")

    def apply_carrier(self, body: bytes, path: str, keyed: bool) -> tuple[bytes, dict]:
        """The upstream body and extra headers that carry this slot's request id. The client's
        own value is overwritten: the gateway owns request ids of scheme requests."""
        c = carrier(self.backend, path, keyed)
        if c is None:
            return body, {}
        if c[0] == "header":
            return body, {c[1]: self.request_id}
        try:
            d = json.loads(body)
        except (ValueError, TypeError):
            return body, {}
        if not isinstance(d, dict):
            return body, {}
        d[c[1]] = self.request_id
        return json.dumps(d).encode(), {}

    async def dispatch(self, worker: str, keyed: bool) -> None:
        """Write-ahead mark; raises SlotRefused(503) when it cannot be recorded (then the
        request must not be sent; the slot is released)."""
        self.worker, self.keyed = worker or "", bool(keyed)
        try:
            ok = await _store_call(
                store.mark_dispatched(self.svc.dsn, self.account_id, self.model, self.generation,
                                      self.svc.holder, self.worker), self.svc.settings.store_seconds)
        except (store.SlotStoreError, asyncio.TimeoutError) as e:
            self.svc.counters["store_errors"] += 1
            log.warning("slot %s/%s gen %d: dispatch mark failed (%s); not sent", self.account_id, self.model,
                        self.generation, e)
            await self.done("dispatch_mark_failed")
            raise SlotRefused(503, "the concurrency store could not record this request; retry shortly",
                              self.svc.settings.retry_after_seconds) from e
        if not ok:
            # an operator released this reservation: someone else may hold the slot now
            self.state = "released"
            self.svc.counters["fenced"] += 1
            self.svc._forget(self)
            raise SlotRefused(503, "this request's concurrency slot was released by an operator; retry",
                              self.svc.settings.retry_after_seconds)
        self.state = "dispatched"

    async def done(self, why: str = "complete") -> None:
        """Release: the engine finished (or the request never reached it)."""
        if self.settled:
            return
        self.state = "released"
        self.svc._forget(self)
        self.svc.counters["released"] += 1
        await self.svc._write(("release", self, why))

    async def lost(self, reason: str) -> None:
        """The holder cannot tell whether the engine finished: held, uncertain, until evidence."""
        if self.settled:
            return
        self.state = "uncertain"
        self.svc._forget(self)
        self.svc.counters["uncertain"] += 1
        log.warning("slot %s/%s gen %d (%s on %s): uncertain (%s); held until evidence", self.account_id,
                    self.model, self.generation, self.request_id, self.worker or "?", reason)
        await self.svc._write(("uncertain", self, reason))

    async def abort_upstream(self, fwd, registry) -> None:
        """Best effort, no confirmation expected: ask the engine to stop this request. Only
        where the request carried the id (SGLang); the drain decides the release, not this."""
        if carrier(self.backend, self.route, self.keyed) is None:
            return
        import httpx
        headers = {"Content-Type": "application/json"}
        bearer_fn = getattr(registry, "worker_bearer", None)
        bearer = bearer_fn(getattr(fwd, "worker", None)) if callable(bearer_fn) else None
        if bearer:
            headers["Authorization"] = f"Bearer {bearer}"
        try:
            async with httpx.AsyncClient(timeout=ABORT_SECONDS) as c:
                r = await c.post(f"http://localhost:{fwd.local_port}/abort_request",
                                 content=json.dumps({"rid": self.request_id}), headers=headers)
            self.svc.counters["aborts_sent"] += 1
            log.info("slot %s/%s: abort %s sent to %s (HTTP %s)", self.account_id, self.model, self.request_id,
                     self.worker or "?", r.status_code)
        except Exception as e:
            log.info("slot %s/%s: abort %s not sent (%s); draining anyway", self.account_id, self.model,
                     self.request_id, e)


class SlotService:
    def __init__(self, settings: SlotSettings, dsn: str, holder: str | None = None, job_gone=None):
        self.settings, self.dsn = settings, dsn
        self.holder = holder or f"{socket.gethostname()}.{os.getpid()}.{secrets.token_hex(4)}"
        self.job_gone = job_gone             # async (short jobid) -> True | False | None
        self.counters = {k: 0 for k in ("acquired", "refused", "store_errors", "released", "uncertain",
                                        "fenced", "auto_released", "evidence_released", "renew_errors",
                                        "pending_writes", "aborts_sent", "drains")}
        self.last_counts: dict | None = None
        self._active: dict = {}
        self._pending: list = []
        self._tasks: set = set()
        # acquires whose outcome is unknown (error, timeout or cancellation after the insert may have
        # committed): (account_id, model, request_id), removed by the service loop
        self._attempts: list = []

    def spawn(self, coro) -> "asyncio.Task":
        """A background task this service keeps a reference to (settling after a client left,
        pumps, aborts): never garbage-collected mid-flight, never awaited by the request."""
        t = asyncio.ensure_future(coro)
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)
        return t

    # ---- request path ------------------------------------------------------------------
    async def acquire(self, account_id: str, model: str, route: str, backend: str,
                      charge: dict | None = None) -> Slot:
        """`charge`: the numbers a crash release charges (db.slots.acquire), never content."""
        rid = secrets.token_hex(REQUEST_ID_HEX // 2)
        try:
            got = await _store_call(
                store.acquire(self.dsn, account_id, model, request_id=rid, holder=self.holder, route=route,
                              charge=charge),
                self.settings.store_seconds)
        except asyncio.CancelledError:
            # The insert may have committed, but no caller received this reservation.
            self._attempts.append((account_id, model, rid))
            raise
        except (store.SlotStoreError, asyncio.TimeoutError) as e:
            # the insert may have committed with its reply lost (review of ef032d4, finding 5):
            # the loop removes whatever this attempt left; it was never dispatched
            self._attempts.append((account_id, model, rid))
            self.counters["store_errors"] += 1
            log.warning("slot %s/%s: store cannot answer (%s): 503", account_id, model, e)
            raise SlotRefused(503, "the concurrency store is unavailable; retry shortly",
                              self.settings.retry_after_seconds) from e
        if isinstance(got, store.Held):
            self.counters["refused"] += 1
            if got.state == "uncertain":
                why = ("a previous request on this model has not been confirmed finished; it is released "
                       "automatically once it is, or by an operator")
            else:
                why = "you already have a request running on this model"
            raise SlotRefused(429, f"one request at a time per model: {why}", self.settings.retry_after_seconds)
        self.counters["acquired"] += 1
        slot = Slot(self, account_id, model, route, rid, got, backend)
        self._active[slot.key] = slot
        return slot

    def _forget(self, slot: Slot) -> None:
        self._active.pop(slot.key, None)

    async def _write(self, op) -> None:
        """One release/uncertain write now; on failure it is queued for the service loop."""
        try:
            applied = await self._apply(op)
        except asyncio.CancelledError:
            self._pending.append(op)
            self.counters["pending_writes"] = len(self._pending)
            raise
        if not applied:
            self._pending.append(op)
            self.counters["pending_writes"] = len(self._pending)

    async def _apply(self, op) -> bool:
        kind, slot, why = op
        try:
            if kind == "release":
                await _store_call(store.release(self.dsn, slot.account_id, slot.model, slot.generation,
                                              self.holder), self.settings.store_seconds)
            else:
                await _store_call(store.mark_uncertain(self.dsn, slot.account_id, slot.model, slot.generation,
                                                     self.holder, why), self.settings.store_seconds)
            return True
        except (store.SlotStoreError, asyncio.TimeoutError) as e:
            self.counters["store_errors"] += 1
            log.warning("slot %s/%s gen %d: %s not recorded yet (%s); retrying in the background",
                        slot.account_id, slot.model, slot.generation, kind, e)
            return False

    # ---- background --------------------------------------------------------------------
    async def tick(self) -> None:
        """One pass: clear acquires of unknown outcome, retry queued writes, renew the requests
        this instance still owns, reconcile dead holders, release uncertain slots whose worker
        job PBS confirms finished, refresh counts."""
        attempts, self._attempts = self._attempts, []
        for index, a in enumerate(attempts):
            try:
                await _store_call(store.release_attempt(self.dsn, a[0], a[1], a[2], self.holder),
                                  self.settings.store_seconds)
            except asyncio.CancelledError:
                self._attempts.extend(attempts[index:])
                raise
            except (store.SlotStoreError, asyncio.TimeoutError):
                self._attempts.append(a)
        pending, self._pending = self._pending, []
        for index, op in enumerate(pending):
            try:
                applied = await self._apply(op)
            except asyncio.CancelledError:
                self._pending.extend(pending[index:])
                self.counters["pending_writes"] = len(self._pending)
                raise
            if not applied:
                self._pending.append(op)
        self.counters["pending_writes"] = len(self._pending)
        try:
            await store.renew(self.dsn, self.holder, [s.request_id for s in self._active.values()])
        except store.SlotStoreError as e:
            self.counters["renew_errors"] += 1
            log.warning("slots: renew failed (%s)", e)
            return
        try:
            r = await store.reconcile_dead_holders(self.dsn, self.settings.holder_dead_seconds, self.holder)
            self.counters["auto_released"] += r["auto_released"]
            if r["auto_released"] or r["uncertain"]:
                log.warning("slots: dead holders: %d never-dispatched released, %d dispatched now uncertain",
                            r["auto_released"], r["uncertain"])
            if self.job_gone is not None:
                for s in await store.uncertain_slots(self.dsn):
                    if not s["worker"]:
                        continue
                    try:
                        gone = await self.job_gone(s["worker"].split(".")[0])
                    except Exception as e:
                        # no evidence for this slot (e.g. a worker id the PBS reader refuses since
                        # v0.6.7); the other uncertain slots and the counts are still handled
                        log.warning("slots: uncertain %s/%s gen %d: no job evidence for worker %r (%s)",
                                    s["account_id"], s["model"], s["generation"], s["worker"], e)
                        continue
                    if gone is True and await store.release_with_evidence(
                            self.dsn, s["account_id"], s["model"], s["generation"],
                            f"worker job {s['worker']} finished (PBS)", self.holder):
                        self.counters["evidence_released"] += 1
                        log.warning("slots: released uncertain %s/%s gen %d: worker job %s finished",
                                    s["account_id"], s["model"], s["generation"], s["worker"])
            self.last_counts = await store.counts(self.dsn)
        except store.SlotStoreError as e:
            log.warning("slots: reconcile failed (%s)", e)

    async def run(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            try:
                await self.tick()
            except Exception:
                log.exception("slots: service pass failed")
            try:
                async with asyncio.timeout(self.settings.renew_seconds):
                    await stop.wait()
                    await asyncio.sleep(0)
            except asyncio.TimeoutError:
                pass

    async def shutdown(self, wait_seconds: float = 30.0) -> None:
        """This instance is exiting. Drains of requests whose client already left are not
        connections, so uvicorn's graceful wait does not cover them: give them (and any
        late settlement) a bounded wait first. Requests still running after that lose their
        upstream now and become uncertain (not only when the renewals stop); reserved ones
        are released."""
        pending = [t for t in self._tasks if not t.done()]
        if pending:
            await asyncio.wait(pending, timeout=wait_seconds)
        for slot in list(self._active.values()):
            if slot.state == "dispatched":
                await slot.lost("gateway_shutdown")
            else:
                await slot.done("gateway_shutdown_never_dispatched")
        for op in list(self._pending):
            await self._apply(op)

    def status(self) -> dict:
        return {"mode": self.settings.mode, "config_problems": list(self.settings.problems),
                "holder": self.holder, "rows": self.last_counts,
                "active_here": len(self._active), "unknown_acquires": len(self._attempts),
                "counters": dict(self.counters)}
