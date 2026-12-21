"""Phase B slice B2a: per-job keys for gateway-launched SGLang workers
(the internal user-platform plan).

Before B2a only v0.4.0 identity workers enforced a key; every other worker listened on
0.0.0.0 with none, so anyone on a login node could use it directly -- bypassing the
gateway's authentication, accounting, concurrency and priority -- and call its admin
routes (B0 finding). With [worker_auth] configured:

  * a single-model SGLang launch for a listed group carries the PATH of the worker-key
    secret on the cluster and the fingerprint of the gateway's copy; the job derives its
    own key, HMAC-SHA256(secret, "llmgw-worker-job:" + job id), on the node
    (pbs/_backends/llmgw_worker_key.py), enforces it through the v0.4.0 in-memory shim
    and reports `worker_key: true` in its registration;
  * v0.5.4: a single-model vLLM text launch the same way; vLLM's own key covers only
    /v1-style paths, so the job puts pbs/_backends/vllm_auth/llmgw_vllm_auth.py in front
    of every route (only GET /health and /metrics stay open) and is ready only when a
    non-/v1 route refuses it too;
  * the gateway derives the same key from the job id it already knows, so nothing is
    transported or stored per job, and the standby can talk to the same workers after a
    failover (it holds the same secret);
  * the proxy sends that key to such a worker and never a client credential.

Unlisted groups, cohost jobs (course-101's worker_multi.pbs), other backends and vLLM media
models (their routes call the worker directly, without the key) launch exactly as before. Listing a group changes only its NEW launches; a running worker keeps
the state it registered with.
"""
from __future__ import annotations

import hashlib
import hmac
import logging
import os
import re
import stat
import time
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("llm_gateway.workerauth")

KEY_DOMAIN = b"llmgw-worker-job:"
FP_DOMAIN = b"llmgw-worker-secret-fingerprint"
GROUP_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
CLUSTER_PATH_RE = re.compile(r"^/[A-Za-z0-9._/-]{1,255}$")
JOBID_RE = re.compile(r"^[0-9]{1,12}$")
FP_RE = re.compile(r"^[0-9a-f]{16}$")
CLUSTER_CHECK_SECONDS = 600


def job_key(secret: str, jobid_short: str) -> str:
    """The key a job with this numeric id enforces (same function as the node's helper)."""
    if not secret or not JOBID_RE.match(jobid_short or ""):
        raise ValueError("a worker key needs the secret and a numeric job id")
    return hmac.new(secret.encode(), KEY_DOMAIN + jobid_short.encode(), hashlib.sha256).hexdigest()


def fingerprint(secret: str) -> str:
    """Names WHICH secret a copy holds without revealing it (16 hex)."""
    return hmac.new(secret.encode(), FP_DOMAIN, hashlib.sha256).hexdigest()[:16]


@dataclass(frozen=True)
class WorkerAuthSettings:
    groups: tuple = ()                 # groups whose NEW SGLang launches are keyed
    secret_file: str = ""              # this gateway's copy (0600)
    cluster_secret_file: str = ""      # the same secret on the cluster NFS home (the job reads it)
    # Review of f453bf1, finding 1: a PRESENT but invalid section never means "no keys".
    # `error` names what is wrong; launches it would have keyed are REFUSED. refuse_all: the
    # group list itself is unusable, so every keyable launch (one SGLang model) is refused.
    error: str = ""
    refuse_all: bool = False

    @property
    def configured(self) -> bool:
        return bool(self.secret_file and self.cluster_secret_file and not self.error)


def parse_settings(raw) -> WorkerAuthSettings:
    """[worker_auth]. ABSENT, or `enabled = false`: legacy launches (no keys). Present and
    valid: as configured. Present and INVALID: logged as an error, shown on /health, and every
    launch it would have keyed is refused -- a typo must not silently leave workers open."""
    d = WorkerAuthSettings()
    if raw is None:
        return d
    if not isinstance(raw, dict):
        return _invalid("[worker_auth] is not a table", refuse_all=True)
    enabled = raw.get("enabled", True)
    if enabled is False:
        return d
    if enabled is not True:
        return _invalid("enabled must be true or false", refuse_all=True)
    groups = raw.get("groups", [])
    if isinstance(groups, str):
        groups = [groups]
    if not isinstance(groups, list) or not all(isinstance(g, str) and GROUP_RE.match(g.strip()) for g in groups):
        return _invalid("groups must be a list of group names", refuse_all=True)
    groups = tuple(sorted({g.strip() for g in groups}))
    secret_file = str(raw.get("secret_file", "") or "").strip()
    cluster = str(raw.get("cluster_secret_file", "") or "").strip()
    error = ""
    if groups and not (secret_file and cluster):
        error = "groups need secret_file and cluster_secret_file"
    elif cluster and not CLUSTER_PATH_RE.match(cluster):
        error = "cluster_secret_file must be an absolute plain path"
    if error:
        return _invalid(error, groups=groups, secret_file=secret_file, cluster_secret_file=cluster)
    return WorkerAuthSettings(groups=groups, secret_file=secret_file, cluster_secret_file=cluster)


def _invalid(error: str, **kw) -> WorkerAuthSettings:
    affected = "every single-model SGLang launch" if kw.get("refuse_all") else f"launches for {kw.get('groups')}"
    log.error("[config] [worker_auth] INVALID: %s -- %s will be REFUSED until it is fixed "
              "(remove the section or set enabled = false for legacy launches)", error, affected)
    return WorkerAuthSettings(error=error, **kw)


class WorkerAuth:
    """Runtime side: the local secret (re-read when the file changes), keys per job, and
    the check that the cluster's copy is the same secret before a keyed launch."""

    def __init__(self, settings: WorkerAuthSettings, *, clock=time.monotonic):
        self.settings = settings
        self.clock = clock
        self._secret = None
        self._secret_sig = None
        self._keys: dict = {}
        self._cluster_ok_at = None
        self.cluster_fp = None
        self.last_error = None
        self.keyed_launches = 0

    # -- local secret ------------------------------------------------------------
    def _load(self) -> str:
        """The local secret. Its type, owner and mode are checked on EVERY use, before any
        cached value is returned (review of f453bf1, finding 2: a chmod 0644 after the first
        load changes no inode, mtime or size, and the cache kept serving it). The cache key
        includes ctime, which every chmod, chown and rename touches. lstat: a symlink is
        refused, like on the node."""
        path = Path(self.settings.secret_file).expanduser()
        st = path.lstat()
        if not stat.S_ISREG(st.st_mode) or stat.S_IMODE(st.st_mode) & 0o077 or st.st_uid != os.geteuid():
            self._secret, self._secret_sig = None, None
            self._keys.clear()
            raise RuntimeError(f"worker-key secret {path} must be this account's regular file, mode 0600")
        sig = (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size)
        if self._secret is not None and sig == self._secret_sig:
            return self._secret
        # read through a descriptor that cannot block (a FIFO swapped in after the lstat) and
        # must still be the file just checked (review of 270addb)
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            fst = os.fstat(fd)
            if (fst.st_dev, fst.st_ino) != (st.st_dev, st.st_ino) or not stat.S_ISREG(fst.st_mode) \
                    or stat.S_IMODE(fst.st_mode) & 0o077 or fst.st_uid != os.geteuid():
                raise RuntimeError(f"worker-key secret {path} changed while being read; refused")
            secret = os.read(fd, 4096).decode("utf-8", "replace").strip()
        finally:
            os.close(fd)
        if len(secret) < 32:
            raise RuntimeError(f"worker-key secret {path} is empty or too short")
        if self._secret is not None and secret != self._secret:
            self._keys.clear()
            self._cluster_ok_at = None
        self._secret, self._secret_sig = secret, sig
        return secret

    def local_fingerprint(self) -> "str | None":
        if not self.settings.secret_file:
            return None
        try:
            return fingerprint(self._load())
        except Exception as e:
            self.last_error = str(e)[:200]
            return None

    def key_for(self, jobid_short: str) -> str:
        """The key of a keyed worker; raises when this gateway has no usable secret."""
        if not self.settings.secret_file:
            raise RuntimeError("no [worker_auth] secret_file on this gateway")
        secret = self._load()
        k = self._keys.get(jobid_short)
        if k is None:
            k = job_key(secret, jobid_short)
            if len(self._keys) > 10000:
                self._keys.clear()
            self._keys[jobid_short] = k
        return k

    # -- launches ----------------------------------------------------------------
    @staticmethod
    def keyable(specs) -> bool:
        """A launch that CAN carry a key: one model on the SGLang backend, or (v0.5.4) one
        vLLM text model, whose every request goes through the proxy (never a cohost job,
        never another backend, never a vLLM image/video/audio model: those routes call the
        worker without the key)."""
        if len(specs) != 1:
            return False
        backend = str(getattr(specs[0], "backend_name", "") or "").lower()
        if backend == "sglang":
            return True
        return backend == "vllm" and str(getattr(specs[0], "model_type", "") or "text").lower() == "text"

    def launch_decision(self, group, specs) -> str:
        """'keyed', 'unkeyed', or 'refuse' (the section is invalid and this launch is one it
        would have keyed)."""
        s = self.settings
        if not self.keyable(specs):
            if len(specs) > 1 and group is not None and group.name in s.groups:
                log.info("worker key: not for cohost launch of %s (group %s)", [x.served_name for x in specs],
                         group.name)
            return "unkeyed"
        if s.error and (s.refuse_all or (group is not None and group.name in s.groups)):
            return "refuse"
        if s.configured and group is not None and group.name in s.groups:
            return "keyed"
        return "unkeyed"

    def launches_keyed(self, group, specs) -> bool:
        return self.launch_decision(group, specs) == "keyed"

    def cluster_check_due(self) -> bool:
        return self._cluster_ok_at is None or self.clock() - self._cluster_ok_at > CLUSTER_CHECK_SECONDS

    def note_cluster_fingerprint(self, fp: "str | None", error: "str | None" = None) -> None:
        """The cluster copy's fingerprint, as the node helper printed it. A mismatch or a
        failure leaves the check due (the next keyed launch asks again)."""
        self.cluster_fp = fp
        local = self.local_fingerprint()
        if fp and FP_RE.match(fp) and local and fp == local:
            self._cluster_ok_at = self.clock()
            self.last_error = None
        else:
            self._cluster_ok_at = None
            self.last_error = error or (f"cluster secret fingerprint {fp or '?'} differs from this gateway's "
                                        f"{local or '?'}")

    def launch_env(self) -> str:
        """The env prefix of a keyed submit (paths and a fingerprint only). Raises when this
        gateway's own secret is unusable (the launch is then refused, never sent unkeyed)."""
        import shlex
        fp = self.local_fingerprint()
        if fp is None:
            raise RuntimeError(f"worker key: this gateway's secret is unusable ({self.last_error}); "
                               f"keyed launch refused")
        return (f"LLMGW_WORKER_KEY_SECRET_FILE={shlex.quote(self.settings.cluster_secret_file)} "
                f"LLMGW_WORKER_KEY_FP={fp} ")

    def status(self) -> dict:
        s = self.settings
        return {"groups": list(s.groups), "configured": s.configured, "config_error": s.error or None,
                "refuse_all": s.refuse_all,
                "secret_fingerprint": self.local_fingerprint() if s.secret_file else None,
                "cluster_fingerprint": self.cluster_fp,
                "cluster_checked_age_s": (None if self._cluster_ok_at is None
                                          else round(self.clock() - self._cluster_ok_at, 1)),
                "keyed_launches": self.keyed_launches, "error": self.last_error}
