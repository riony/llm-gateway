"""Phase 2 — transactional submit leases (replacing `<served>.submitting` markers).

One row per (served_name, slot). acquire() is a single-statement compare-and-
swap: it inserts, or takes over ONLY if the existing lease is expired or already
ours. Two gateways racing get exactly one winner — the property the file marker
never had (its race window was the SSH round-trip). Slot 0 today; Phase 3's
scaling controller uses slots 1..N so N replicas of one model can boot at once.

Every call opens a short-lived connection with a hard timeout and NEVER raises
into the submit path: on DB trouble it returns LeaseError so the caller can fall
back to the marker (shadow mode) or refuse to submit (enforce mode) — an
unreachable DB must be distinguishable from "no lease".
"""
from __future__ import annotations
import logging, time
from dataclasses import dataclass
from typing import Optional

log = logging.getLogger("llm_gateway.db.leases")
CONNECT_TIMEOUT = 3


@dataclass(frozen=True)
class Lease:
    served_name: str
    slot: int
    owner: str
    grp: Optional[str]
    acquired_at: float
    expires_at: float

    @property
    def remaining(self) -> float:
        return self.expires_at - time.time()


class LeaseError(Exception):
    """DB unreachable / statement failed. NOT 'lease held by someone else'."""


async def _conn(dsn: str):
    import psycopg
    return await psycopg.AsyncConnection.connect(dsn, autocommit=True, connect_timeout=CONNECT_TIMEOUT,
                                                 application_name="llm-gateway:leases")


def _row(r) -> Lease:
    return Lease(served_name=r[0], slot=r[1], owner=r[2], grp=r[3],
                 acquired_at=r[4].timestamp(), expires_at=r[5].timestamp())


async def acquire(dsn: str, served: str, owner: str, ttl_seconds: int, *, slot: int = 0,
                  grp: Optional[str] = None) -> tuple[bool, Optional[Lease]]:
    """CAS: returns (True, lease) if we hold it now; (False, holder) if someone
    else holds an unexpired lease. Re-acquiring our own lease extends it."""
    try:
        async with await _conn(dsn) as con:
            cur = await con.execute("""
                insert into submit_leases (served_name, slot, owner, grp, acquired_at, expires_at)
                values (%s, %s, %s, %s, now(), now() + make_interval(secs => %s))
                on conflict (served_name, slot) do update
                    set owner = excluded.owner, grp = excluded.grp,
                        acquired_at = now(), expires_at = excluded.expires_at
                    where submit_leases.expires_at < now() or submit_leases.owner = excluded.owner
                returning served_name, slot, owner, grp, acquired_at, expires_at""",
                (served, slot, owner, grp, ttl_seconds))
            r = await cur.fetchone()
            if r is not None:
                return True, _row(r)
            cur = await con.execute("select served_name, slot, owner, grp, acquired_at, expires_at "
                                    "from submit_leases where served_name=%s and slot=%s", (served, slot))
            h = await cur.fetchone()
            return False, (_row(h) if h else None)
    except Exception as e:
        raise LeaseError(str(e).splitlines()[0]) from e


async def find(dsn: str, served: str, *, slot: int = 0) -> Optional[Lease]:
    """The current UNEXPIRED holder, or None."""
    try:
        async with await _conn(dsn) as con:
            cur = await con.execute("select served_name, slot, owner, grp, acquired_at, expires_at "
                                    "from submit_leases where served_name=%s and slot=%s and expires_at > now()",
                                    (served, slot))
            r = await cur.fetchone()
            return _row(r) if r else None
    except Exception as e:
        raise LeaseError(str(e).splitlines()[0]) from e


async def release(dsn: str, served: str, owner: str, *, slot: int = 0) -> bool:
    """Delete the lease IFF we own it. Idempotent."""
    try:
        async with await _conn(dsn) as con:
            cur = await con.execute("delete from submit_leases where served_name=%s and slot=%s and owner=%s",
                                    (served, slot, owner))
            return cur.rowcount > 0
    except Exception as e:
        raise LeaseError(str(e).splitlines()[0]) from e


def owner_pid(owner: str) -> Optional[int]:
    """PID of a lease owner 'host.pid' or 'host.pid#claim' (v0.3.47 claim ids), else None."""
    try:
        return int(str(owner).split("#", 1)[0].rsplit(".", 1)[1])
    except (IndexError, ValueError):
        return None


async def reap_orphans(dsn: str, host: str, pid_alive) -> int:
    """Startup sweep: delete leases owned by gateway ids from THIS host whose
    pid is no longer alive (owner format 'host.pid'). `pid_alive(pid) -> bool`.
    Mirrors reap_orphaned_submit_markers; never touches a peer host's leases."""
    try:
        async with await _conn(dsn) as con:
            cur = await con.execute("select served_name, slot, owner from submit_leases where owner like %s", (f"{host}.%",))
            rows = await cur.fetchall()
            n = 0
            for served, slot, owner in rows:
                pid = owner_pid(owner)
                if pid is None:
                    continue
                if not pid_alive(pid):
                    await con.execute("delete from submit_leases where served_name=%s and slot=%s and owner=%s",
                                      (served, slot, owner))
                    n += 1
            return n
    except Exception as e:
        raise LeaseError(str(e).splitlines()[0]) from e
