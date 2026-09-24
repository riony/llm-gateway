"""SSH ControlMaster wrapper for the gateway → cluster channel.

A single multiplexed ssh connection carries:
  - exec_remote(): one-off command execution (qstat, qsub, cat-of-registry)
  - open_forward(): dynamic -L local:remote:port forward
  - cancel_forward(): tear it back down
  - close(): exit master, removing the socket

All subprocess calls are async; nothing here blocks the event loop.
"""
from __future__ import annotations

import asyncio
import logging
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

log = logging.getLogger("llm_gateway.ssh")


@dataclass
class SSHMaster:
    user: str
    host: str
    port: int = 22
    control_path: str = "/tmp/llm-gateway-master.sock"
    persist: str = "30m"

    # Re-entrant restart guard so concurrent requests don't fork N ssh -MNf.
    _restart_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    # -------- lifecycle ---------------------------------------------------

    def _base_args(self) -> list[str]:
        return [
            "ssh",
            "-o", "BatchMode=yes",
            "-o", "ServerAliveInterval=30",
            "-o", "ServerAliveCountMax=3",
            "-o", f"ControlPath={self.control_path}",
            "-p", str(self.port),
            f"{self.user}@{self.host}",
        ]

    async def start(self) -> None:
        """Create the master if it isn't already alive."""
        if await self.check():
            log.info("ssh master already alive at %s", self.control_path)
            return
        Path(self.control_path).parent.mkdir(parents=True, exist_ok=True)
        # Stale socket from a prior crashed instance? `ssh -MNf` prints
        # "ControlSocket … already exists, disabling multiplexing" and exits
        # 0 — but no master is actually created, leaving the gateway to hang
        # waiting on a non-existent multiplexer. Always unlink before starting.
        try:
            Path(self.control_path).unlink(missing_ok=True)
        except OSError as e:
            log.warning("could not unlink stale control socket: %s", e)
        args = [
            "ssh",
            "-MNf",
            "-o", "BatchMode=yes",
            "-o", "ExitOnForwardFailure=yes",
            "-o", f"ControlMaster=auto",
            "-o", f"ControlPath={self.control_path}",
            "-o", f"ControlPersist={self.persist}",
            "-p", str(self.port),
            f"{self.user}@{self.host}",
        ]
        log.info("starting ssh master: %s", " ".join(shlex.quote(a) for a in args))
        # `ssh -MNf` daemonizes by forking; the daemon child inherits any
        # PIPE'd stdout/stderr and holds them open, which makes
        # proc.communicate() block forever (observed on OpenSSH 8.0 / Rocky 8).
        # We route stdin/stdout/stderr to DEVNULL so the daemon child has
        # nothing to keep alive, and rely on check() to confirm success.
        proc = await asyncio.create_subprocess_exec(
            *args,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            await asyncio.wait_for(proc.wait(), timeout=15.0)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            raise RuntimeError("ssh master start() timed out (>15s); likely wedged")
        if proc.returncode != 0:
            raise RuntimeError(f"ssh master failed (rc={proc.returncode})")
        if not await self.check():
            raise RuntimeError("ssh master returned 0 but check() still fails")
        log.info("ssh master alive")

    async def check(self) -> bool:
        args = self._base_args() + ["-O", "check"]
        proc = await asyncio.create_subprocess_exec(
            *args, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL
        )
        try:
            await asyncio.wait_for(proc.wait(), timeout=10.0)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            return False  # wedged control master -> treat as dead, allow restart
        return proc.returncode == 0

    async def ensure_alive(self) -> None:
        """Verify the master is up; (re)start it under lock if not.

        Called by exec_remote() and open_forward() so that long idle periods
        (ControlPersist expiry) or a master crash self-heal on the next use
        instead of bubbling up rc=255 'No such file or directory' to clients.
        """
        if await self.check():
            return
        async with self._restart_lock:
            # Re-check under the lock — another coroutine may have just revived it.
            if await self.check():
                return
            log.warning("ssh master gone (control socket missing/dead); restarting")
            # A wedged master (check() timed out, control PID still alive) leaks
            # a process + TCP session unless we ask it to exit before the fresh
            # start. Bounded so a hung `-O exit` can't block the new master.
            try:
                await asyncio.wait_for(self.stop(), timeout=5.0)
            except Exception:
                log.warning("ssh master -O exit did not return cleanly; proceeding")
            # Stale socket can confuse `ssh -MNf` ("ControlSocket … already exists,
            # disabling multiplexing"). Remove it before relaunch.
            try:
                Path(self.control_path).unlink(missing_ok=True)
            except OSError as e:
                log.warning("could not unlink stale control socket: %s", e)
            await self.start()

    async def stop(self) -> None:
        args = self._base_args() + ["-O", "exit"]
        proc = await asyncio.create_subprocess_exec(
            *args, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL
        )
        await proc.wait()
        log.info("ssh master stopped (rc=%s)", proc.returncode)

    # -------- exec --------------------------------------------------------

    async def exec_remote(
        self,
        argv: Iterable[str],
        *,
        env: dict[str, str] | None = None,
        timeout: float = 30.0,
    ) -> tuple[int, str, str]:
        """Run a command on the remote host via the master. argv is a *list* —
        each element is individually shlex-quoted, so values cannot inject
        extra shell syntax. Optional env vars are prefixed in front of argv.
        """
        await self.ensure_alive()
        # Build remote shell command: ENV1=v1 ENV2=v2 cmd arg arg
        parts: list[str] = []
        if env:
            for k, v in env.items():
                parts.append(f"{shlex.quote(k)}={shlex.quote(v)}")
        parts.extend(shlex.quote(str(a)) for a in argv)
        remote_cmd = " ".join(parts)

        args = self._base_args() + ["--", remote_cmd]
        log.debug("ssh exec: %s", remote_cmd)
        try:
            proc = await asyncio.create_subprocess_exec(
                *args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            return proc.returncode or 0, out.decode(errors="replace"), err.decode(errors="replace")
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            raise

    # -------- dynamic local forwards --------------------------------------

    async def open_forward(self, local_port: int, remote_host: str, remote_port: int) -> None:
        await self.ensure_alive()
        spec = f"{local_port}:{remote_host}:{remote_port}"
        args = self._base_args() + ["-O", "forward", "-L", spec]
        proc = await asyncio.create_subprocess_exec(
            *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        _, err = await proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(
                f"open_forward {spec} failed (rc={proc.returncode}): "
                f"{err.decode(errors='replace').strip()}"
            )
        log.info("forward open: %s", spec)

    async def cancel_forward(self, local_port: int, remote_host: str, remote_port: int) -> None:
        spec = f"{local_port}:{remote_host}:{remote_port}"
        args = self._base_args() + ["-O", "cancel", "-L", spec]
        proc = await asyncio.create_subprocess_exec(
            *args, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL
        )
        await proc.wait()
        if proc.returncode == 0:
            log.info("forward cancel: %s", spec)
