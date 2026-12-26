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
import contextlib
import logging
import shlex
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

log = logging.getLogger("llm_gateway.ssh")
_CLEANUP_TIMEOUT_SECONDS = 5.0


class SSHConnectionError(RuntimeError):
    """SSH setup or local process creation failed; not an authority refusal."""


async def _spawn(*args, **kwargs):
    """Classify only local SSH spawn errors, never caller/authority failures.

    Do not include argv in the error: it may contain a remote command or secret.
    """
    try:
        return await asyncio.create_subprocess_exec(*args, **kwargs)
    except OSError as error:
        raise SSHConnectionError(
            f"local SSH spawn failed ({type(error).__name__}, errno={error.errno})"
        ) from error


async def _kill_and_reap(proc, *, drain: bool = False) -> None:
    """Give local cleanup a bounded grace, despite further cancellations."""
    with contextlib.suppress(ProcessLookupError):
        proc.kill()
    async def finish():
        # A killed child with full PIPE buffers can still leave wait() blocked.
        if drain:
            await proc.communicate()
        await proc.wait()

    reap = asyncio.create_task(finish())
    deadline = asyncio.get_running_loop().time() + _CLEANUP_TIMEOUT_SECONDS
    cancelled = False
    while not reap.done():
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            break
        try:
            await asyncio.wait_for(asyncio.shield(reap), timeout=remaining)
        except asyncio.CancelledError:
            cancelled = True
            continue
        except asyncio.TimeoutError:
            break
    if reap.done():
        reap.result()
    else:
        log.warning("local SSH cleanup unconfirmed after %.1fs; closing transport",
                    _CLEANUP_TIMEOUT_SECONDS)
        # An inherited pipe can outlive the killed ssh process. asyncio's Process
        # has no public close(); close its transport to release local pipe handles.
        # The child watcher still collects the exit status. Never wait indefinitely.
        transport = getattr(proc, "_transport", None)
        if transport is not None:
            transport.close()
        reap.cancel()
        def consume_result(task):
            if not task.cancelled():
                task.exception()
        reap.add_done_callback(consume_result)
    if cancelled:
        raise asyncio.CancelledError


@dataclass
class SSHMaster:
    user: str
    host: str
    port: int = 22
    control_path: str = "/tmp/llm-gateway-master.sock"
    persist: str = "30m"
    # v0.3.65: `-F <file>` on every ssh (see config.ssh_config_file). Empty = default.
    config_file: str = ""
    # v0.3.65: ssh's own last words when the master failed to start (was discarded).
    last_start_error: str | None = None
    # v0.4.0: a per-group submit identity's private key. Only that group's master sets
    # it (-i <key> -o IdentitiesOnly=yes); the admin master leaves it empty, so its
    # command line is unchanged. The cluster side pins the key to one forced command.
    identity_file: str = ""

    # Re-entrant restart guard so concurrent requests don't fork N ssh -MNf.
    _restart_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    # -------- lifecycle ---------------------------------------------------

    def _ssh(self) -> list[str]:
        return ["ssh", "-F", self.config_file] if self.config_file else ["ssh"]

    def _base_args(self) -> list[str]:
        return [
            *self._ssh(),
            "-o", "BatchMode=yes",
            "-o", "ServerAliveInterval=30",
            "-o", "ServerAliveCountMax=3",
            "-o", f"ControlPath={self.control_path}",
            "-p", str(self.port),
            f"{self.user}@{self.host}",
        ]

    def _master_args(self) -> list[str]:
        return [
            *self._ssh(),
            "-MNf",
            "-o", "BatchMode=yes",
            "-o", "ExitOnForwardFailure=yes",
            "-o", f"ControlMaster=auto",
            "-o", f"ControlPath={self.control_path}",
            "-o", f"ControlPersist={self.persist}",
            *(["-i", self.identity_file, "-o", "IdentitiesOnly=yes"] if self.identity_file else []),
            "-p", str(self.port),
            f"{self.user}@{self.host}",
        ]

    async def start(self) -> None:
        """Create the master if it isn't already alive."""
        if await self.check():
            log.info("ssh master already alive at %s", self.control_path)
            return
        try:
            Path(self.control_path).parent.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            self.last_start_error = f"control directory setup failed (errno={error.errno})"
            raise SSHConnectionError(self.last_start_error) from error
        # Stale socket from a prior crashed instance? `ssh -MNf` prints
        # "ControlSocket … already exists, disabling multiplexing" and exits
        # 0 — but no master is actually created, leaving the gateway to hang
        # waiting on a non-existent multiplexer. Always unlink before starting.
        try:
            Path(self.control_path).unlink(missing_ok=True)
        except OSError as e:
            log.warning("could not unlink stale control socket: %s", e)
        args = self._master_args()
        log.info("starting ssh master: %s", " ".join(shlex.quote(a) for a in args))
        # `ssh -MNf` daemonizes by forking; the daemon child inherits any
        # PIPE'd stdout/stderr and holds them open, which makes
        # proc.communicate() block forever (observed on OpenSSH 8.0 / Rocky 8).
        # stdin/stdout go to DEVNULL; stderr goes to an anonymous temp FILE (a file,
        # unlike a pipe, never blocks on the daemon child), read only if the start
        # fails -- v0.3.65: it was DEVNULL, so 800 rc=255 starts on the standby
        # said nothing about "Bad owner or permissions on .../ssh_config.d/...".
        try:
            error_file = tempfile.TemporaryFile()
        except OSError as error:
            self.last_start_error = f"SSH diagnostic file setup failed (errno={error.errno})"
            raise SSHConnectionError(self.last_start_error) from error
        with error_file as errf:
            try:
                proc = await _spawn(
                    *args,
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=errf,
                    start_new_session=True,
                )
            except SSHConnectionError as error:
                self.last_start_error = str(error)
                raise
            try:
                await asyncio.wait_for(proc.wait(), timeout=15.0)
            except asyncio.TimeoutError:
                await _kill_and_reap(proc)
                self.last_start_error = "timed out (>15s); likely wedged"
                raise SSHConnectionError("ssh master start() timed out (>15s); likely wedged")
            except asyncio.CancelledError:
                await _kill_and_reap(proc)
                raise
            if proc.returncode != 0:
                errf.seek(0)
                lines = [ln for ln in errf.read()[-4096:].decode(errors="replace").splitlines()
                         if ln.strip() and not ln.startswith("**")]     # drop OpenSSH's PQ banner
                self.last_start_error = f"rc={proc.returncode}: " + (lines[-1].strip()[:300] if lines else "no output")
                raise SSHConnectionError(f"ssh master failed ({self.last_start_error})")
        self.last_start_error = None
        if not await self.check():
            raise SSHConnectionError("ssh master returned 0 but check() still fails")
        log.info("ssh master alive")

    async def check(self) -> bool:
        args = self._base_args() + ["-O", "check"]
        proc = await _spawn(
            *args, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL
        )
        try:
            await asyncio.wait_for(proc.wait(), timeout=10.0)
        except asyncio.TimeoutError:
            await _kill_and_reap(proc)
            return False  # wedged control master -> treat as dead, allow restart
        except asyncio.CancelledError:
            # v0.3.58 review: shutdown cancels an in-flight /health probe after 5 s,
            # inside this 10 s window. Kill and reap the child, then keep cancelling.
            await _kill_and_reap(proc)
            raise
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
        proc = await _spawn(
            *args, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL
        )
        try:
            await proc.wait()
        except asyncio.CancelledError:
            await _kill_and_reap(proc)
            raise
        log.info("ssh master stopped (rc=%s)", proc.returncode)

    # -------- exec --------------------------------------------------------

    async def exec_remote(
        self,
        argv: Iterable[str],
        *,
        env: dict[str, str] | None = None,
        timeout: float = 30.0,
        before_dispatch=None,
    ) -> tuple[int, str, str]:
        """Run a command on the remote host via the master. argv is a *list* —
        each element is individually shlex-quoted, so values cannot inject
        extra shell syntax. Optional env vars are prefixed in front of argv.
        """
        await self.ensure_alive()
        # Job mutations re-check after any SSH reconnect wait. Read-only commands
        # have no callback. This still cannot fence a command already dispatched.
        if before_dispatch is not None:
            await before_dispatch()
        # Build remote shell command: ENV1=v1 ENV2=v2 cmd arg arg
        parts: list[str] = []
        if env:
            for k, v in env.items():
                parts.append(f"{shlex.quote(k)}={shlex.quote(v)}")
        parts.extend(shlex.quote(str(a)) for a in argv)
        remote_cmd = " ".join(parts)

        args = self._base_args() + ["--", remote_cmd]
        log.debug("ssh exec: %s", remote_cmd)
        proc = await _spawn(
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            return proc.returncode or 0, out.decode(errors="replace"), err.decode(errors="replace")
        except (asyncio.TimeoutError, asyncio.CancelledError):
            await _kill_and_reap(proc, drain=True)
            raise

    # -------- dynamic local forwards --------------------------------------

    async def open_forward(self, local_port: int, remote_host: str, remote_port: int) -> None:
        await self.ensure_alive()
        spec = f"{local_port}:{remote_host}:{remote_port}"
        args = self._base_args() + ["-O", "forward", "-L", spec]
        proc = await _spawn(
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
        proc = await _spawn(
            *args, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL
        )
        await proc.wait()
        if proc.returncode == 0:
            log.info("forward cancel: %s", spec)
