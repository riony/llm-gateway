"""Gateway containment, NOT a distributed controller lease or remote PBS fence.

An active role and a fresh writable-Postgres check are prerequisites for every
job mutation. A successful background check is diagnostic only, never a permit.
Commands already dispatched over SSH cannot be recalled by this guard.
"""
from __future__ import annotations

import asyncio
import logging
import time

log = logging.getLogger("llm_gateway.job_control")
CHECK_TIMEOUT_SECONDS = 4.0
CHECK_INTERVAL_SECONDS = 5.0


class ControlUnavailable(RuntimeError):
    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(f"control_authority_unavailable: {reason}")


async def probe_writable(dsn: str) -> None:
    """Check the actual lease store, including UPDATE permission, without changing rows.

    Connect, statement, lock and outer deadlines are independent. Respect a read-only
    transaction default (do not override it). Never propagate connection error text:
    it can contain a password or DSN.
    """
    import psycopg
    async with await psycopg.AsyncConnection.connect(
        dsn, connect_timeout=2, application_name="llm-gateway:job-control",
        options="-c statement_timeout=2000 -c lock_timeout=1000",
    ) as conn:
        # PostgreSQL rejects UPDATE in a read-only transaction even with no rows.
        await conn.execute("UPDATE submit_leases SET owner = owner WHERE false")
        await conn.rollback()


class JobControl:
    def __init__(self, cfg, *, draining=lambda: False):
        self.cfg, self.draining = cfg, draining
        # Standalone development with no DB and no HA keeps its old behaviour.
        # Once required it cannot be disabled by clearing a field on the live cfg.
        self.required = self._requires_postgres()
        self._lock = asyncio.Lock()
        self._checked_at = None
        self._ok = None
        self._reason = "not checked"
        self.refused = 0

    def _requires_postgres(self):
        return bool(getattr(self.cfg, "postgres_dsn", "")
                    or getattr(self.cfg, "failover_peer_health_url", "")
                    or getattr(self.cfg, "submit_lease_mode", "") == "enforce")

    def _local_reason(self):
        if self.cfg.passive:
            return "gateway is passive"
        if self.draining():
            return "gateway is draining"
        return None

    async def check_database(self) -> tuple[bool, str]:
        """Also used before promotion; deliberately independent of active/passive role."""
        self.required = self.required or self._requires_postgres()
        if not self.required:
            return self._record(True, "")
        # Keep result publication in the same lock as the query. The timeout also
        # bounds lock acquisition; a timed-out waiter may only publish a failure.
        async def check():
            async with self._lock:
                try:
                    if self.required:
                        dsn = getattr(self.cfg, "postgres_dsn", "")
                        if not isinstance(dsn, str) or not dsn.strip():
                            raise ControlUnavailable("Postgres is required but not configured")
                        await probe_writable(dsn)
                    return self._record(True, "")
                except ControlUnavailable as exc:
                    return self._record(False, exc.reason)
                except Exception as exc:
                    return self._record(False, f"Postgres check failed ({type(exc).__name__})")
        try:
            return await asyncio.wait_for(check(), CHECK_TIMEOUT_SECONDS)
        except asyncio.CancelledError:
            self._record(False, "database check cancelled")
            raise
        except TimeoutError:
            return self._record(False, "Postgres check timed out")

    def _record(self, ok, reason):
        if not ok and (self._ok is not False or self._reason != reason):
            log.error("job mutations blocked: %s", reason)
        self._ok, self._reason, self._checked_at = ok, reason, time.monotonic()
        return ok, reason

    async def require(self) -> None:
        reason = self._local_reason()
        if reason is None:
            ok, why = await self.check_database()
            # Demotion/draining may happen while the DB request is in flight.
            reason = self._local_reason() or (None if ok else why)
        if reason is not None:
            self.refused += 1
            raise ControlUnavailable(reason)

    def status(self) -> dict:
        age = None if self._checked_at is None else time.monotonic() - self._checked_at
        fresh = age is not None and age <= CHECK_INTERVAL_SECONDS + CHECK_TIMEOUT_SECONDS
        reason = self._local_reason() or (self._reason if self._ok is not True else None)
        if reason is None and self.required and not fresh:
            reason = "database check stale"
        return {"scope": "gateway_containment", "postgres_required": self.required,
                "database_ok": self._ok, "checked_age_s": round(age, 1) if age is not None else None,
                "blocked": reason is not None, "reason": reason, "refused": self.refused,
                "remote_fencing": False}

    async def run(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            await self.check_database()
            try:
                await asyncio.wait_for(stop.wait(), CHECK_INTERVAL_SECONDS)
            except asyncio.TimeoutError:
                pass
