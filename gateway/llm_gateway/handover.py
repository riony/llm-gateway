"""Handover readiness (docs/HANDOVER_READINESS.md): when a successor instance joins the
shared listening port.

The gateway binds its port at start but listens only once its startup has finished (uvicorn
listens when it creates the server, after the lifespan startup), so the kernel sends it no
connections before it can answer them. The last startup step is `wait_to_join`: while another
instance is serving the port and priority readiness is in force, the successor also waits until
its own priority history is ready, so it never takes a request it would answer with neutral
priority or a scheme refusal. It never leaves the port unserved: when the port CONFIRMS that
nobody listens (the connection is refused) it joins at once. A probe that cannot tell (timeout,
a full accept queue, no file descriptor) proves nothing and keeps the wait going.
llm-gateway-ctl bounds the wait and aborts the handover, and the old instance keeps serving; a
stop while waiting ends startup without ever listening.

  probe_peer          does another process listen on our address: yes, no (refused), or unknown
  readiness_in_force  priority readiness changes what requests get (enforce with models, or scheme)
  InstanceStatus      <instance_status_dir>/<instance>.json, read by llm-gateway-ctl
  wait_to_join        the gate itself
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import socket
import time
from pathlib import Path

log = logging.getLogger("llm_gateway")

NO_WAIT_SUFFIX = ".no-history-wait"   # llm-gateway-ctl handover --no-history-wait
MODES = ("auto", "always", "never")


class JoinAborted(RuntimeError):
    """A stop was requested while waiting to join: startup ends without listening."""


def probe_peer(host: str, port: int, timeout: float = 0.5) -> tuple[bool | None, str | None]:
    """Does another process listen on our address? Only meaningful before this process listens
    on it, which is exactly when the gate asks. Returns (state, note):
      (True, None)    a connection was accepted: another instance serves the port;
      (False, None)   the connection was REFUSED: nothing listens, the one proof of absence;
      (None, why)     anything else (timeout, a full accept queue, EMFILE, ...): unknown. A
                      listener whose accept queue is full drops new SYNs, so a busy old
                      instance looks exactly like a timeout; unknown is never absence (P2,
                      review of 6118223)."""
    target = {"": "127.0.0.1", "0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
    try:
        with socket.create_connection((target, port), timeout=timeout):
            return True, None
    except ConnectionRefusedError:
        return False, None
    except OSError as e:                       # TimeoutError is an OSError too
        return None, f"{type(e).__name__}: {e}"[:160]


def readiness_in_force(cfg) -> bool:
    """History readiness changes what requests get: enforced levels on at least one model
    (neutral 20 when not ready), or the scheme (refused when not ready)."""
    p = getattr(cfg, "priority", None)
    enforcing = bool(p is not None and p.mode == "enforce" and p.models)
    return enforcing or bool(getattr(getattr(cfg, "scheme", None), "enabled", False))


class InstanceStatus:
    """This instance's join progress for llm-gateway-ctl, which can neither reach a process
    that does not listen nor pick which of two listeners answers. No instance name (a dev
    run, the test suite) means no file."""

    def __init__(self, directory: str | os.PathLike, instance: str):
        self.instance = instance or ""
        self.dir = Path(os.path.expanduser(str(directory))) if self.instance else None
        self.doc: dict = {"instance": self.instance, "pid": os.getpid(), "state": "starting",
                          "started": int(time.time())}

    @property
    def path(self) -> Path | None:
        return None if self.dir is None else self.dir / f"{self.instance}.json"

    def no_wait_requested(self) -> bool:
        return self.dir is not None and (self.dir / f"{self.instance}{NO_WAIT_SUFFIX}").exists()

    def write(self, **fields) -> None:
        self.doc.update(fields, updated=int(time.time()))
        if self.dir is None:
            return
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            tmp = self.dir / f".{self.instance}.json.{os.getpid()}"
            tmp.write_text(json.dumps(self.doc))
            os.replace(tmp, self.path)
        except OSError as e:                   # progress reporting must never stop a start
            log.warning("instance status %s not written: %s", self.path, e)


async def wait_to_join(cfg, tracker, status: InstanceStatus, *, should_stop=lambda: False, peer=None,
                       poll: float = 1.0, log_every: float = 15.0, clock=time.monotonic,
                       sleep=asyncio.sleep) -> dict:
    """Wait (unbounded: llm-gateway-ctl owns the deadline) until this instance may listen.

    Returns {"result", "waited_s", "reason"} with result one of
      disabled      [gateway] handover_wait = "never"
      override      the operator asked for no history wait (llm-gateway-ctl --no-history-wait)
      not_required  auto, and readiness is not in force (observe, no models, scheme off)
      no_peer       the port REFUSED a connection: nobody else serves it; join now rather than
                    leave it unserved (a cold start, a restart, a recovery)
      ready         priority history is ready
    An inconclusive probe (unknown) keeps waiting, like a serving peer.
    Raises JoinAborted when a stop is requested first."""
    peer = peer or (lambda: probe_peer(cfg.bind_host, cfg.bind_port))
    t0 = clock()

    def done(result: str, reason: str | None = None) -> dict:
        out = {"result": result, "waited_s": round(clock() - t0, 1), "reason": reason}
        status.write(state="joining", join=out, ready=tracker.history_ready(), reason=tracker.history_reason())
        return out

    mode = getattr(cfg, "handover_wait", "auto")
    if mode == "never":
        return done("disabled")
    if status.no_wait_requested():
        return done("override")
    if mode == "auto" and not readiness_in_force(cfg):
        return done("not_required")
    last_log = t0
    while True:
        seen = peer()
        state, note = seen if isinstance(seen, tuple) else (seen, None)
        if state is False:                     # refused: confirmed absence, never an error
            return done("no_peer", tracker.history_reason())
        if tracker.history_ready():
            return done("ready")
        if should_stop():
            status.write(state="aborted", reason=tracker.history_reason(), waited_s=round(clock() - t0, 1))
            raise JoinAborted("stop requested while waiting for priority history before joining the port")
        why = tracker.history_reason()
        if state is None:
            why = f"cannot tell whether another instance serves the port ({note or 'probe inconclusive'}); {why}"
        status.write(state="waiting", ready=False, reason=why, peer="unknown" if state is None else "listening",
                     waited_s=round(clock() - t0, 1))
        if clock() - last_log >= log_every:
            last_log = clock()
            log.info("handover: not joining the port yet, priority history not ready after %.0f s (%s)",
                     clock() - t0, why)
        await sleep(poll)
