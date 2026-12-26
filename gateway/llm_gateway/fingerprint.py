"""Runtime fingerprint (v0.3.56): what this gateway deployment actually runs.

Definition (shared with the dashboard, which computes the same value from git for
any commit): the tracked files under the paths listed in
`gateway/runtime-fingerprint.paths` (gateway code, launcher/backend scripts,
model definitions, dependency lockfiles). Fingerprint = sha256 over sorted
"<path> <git blob id>" lines, first 16 hex chars. The blob id is git's content
hash, so a working tree and a commit with the same content give the same value.

Two values, because the deployment updates files without always restarting
(model-only tags hot-reload; code tags restart):
  * code_started  -- the code subset (gateway/llm_gateway, pyproject, lockfile)
                     captured at startup: what this PROCESS loaded;
  * runtime       -- every runtime path as it is on disk NOW (recomputed when a
                     file's size or mtime changes): what the deployment holds.
restart_pending = the code on disk no longer matches what the process started
with. None of this ever raises into a request: failures return None.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
PATHS_FILE = Path("gateway") / "runtime-fingerprint.paths"
CODE_PATHS = ("gateway/llm_gateway", "gateway/pyproject.toml", "gateway/requirements.lock")


def runtime_paths(repo: Path = REPO) -> list[str]:
    for rel in (PATHS_FILE, Path("runtime-fingerprint.paths")):
        try:
            with open(repo / rel) as fh:
                return [ln.strip() for ln in fh if ln.strip() and not ln.lstrip().startswith("#")]
        except OSError:
            continue
    return []


def digest(entries) -> str:
    h = hashlib.sha256()
    for path, blob in sorted(entries):
        h.update(f"{path} {blob}\n".encode())
    return h.hexdigest()[:16]


def blob_id(data: bytes) -> str:
    """git's blob object id for this content (what `git hash-object` prints)."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _under(path: str, prefixes) -> bool:
    return any(path == p or path.startswith(p.rstrip("/") + "/") for p in prefixes)


class Fingerprinter:
    """Tracked-file list from git (refreshed when HEAD moves); content hashes from
    the working tree (re-read only for files whose size or mtime changed)."""

    def __init__(self, repo: Path = REPO):
        self.repo = Path(repo)
        self.paths = runtime_paths(self.repo)
        self._head = None
        self._files: list[str] = []
        self._head_checked = 0.0          # HEAD is re-read at most every HEAD_RECHECK_SEC
        self.HEAD_RECHECK_SEC = 30
        self._cache: dict[str, tuple[int, int, str]] = {}     # path -> (size, mtime_ns, blob)
        self.code_started = None
        self.error = None
        try:
            self.code_started = self.compute(CODE_PATHS)[0]
        except Exception as e:                                  # never fail startup
            self.error = f"{type(e).__name__}: {e}"[:200]

    def _git(self, *a) -> str:
        return subprocess.run(["git", "-C", str(self.repo), *a], capture_output=True,
                              text=True, timeout=5, check=True).stdout

    def _tracked(self) -> list[str]:
        now = time.monotonic()
        if self._files and now - self._head_checked < self.HEAD_RECHECK_SEC:
            return self._files            # /health is polled often; git runs at most every 30 s
        self._head_checked = now
        head = self._git("rev-parse", "HEAD").strip()
        if head != self._head or not self._files:
            out = self._git("ls-files", "-z", "--", *self.paths)
            self._files = [p for p in out.split("\0") if p]
            self._head = head
        return self._files

    def _blob(self, rel: str) -> str | None:
        full = self.repo / rel
        try:
            st = os.lstat(full)
        except OSError:
            return None                                          # deleted on disk: excluded
        key = (st.st_size, st.st_mtime_ns)
        hit = self._cache.get(rel)
        if hit and hit[:2] == key:
            return hit[2]
        data = os.readlink(full).encode() if os.path.islink(full) else full.read_bytes()
        b = blob_id(data)
        self._cache[rel] = (*key, b)
        return b

    def compute(self, prefixes=None) -> tuple[str | None, int]:
        prefixes = prefixes or self.paths
        entries = []
        for rel in self._tracked():
            if _under(rel, prefixes):
                b = self._blob(rel)
                if b:
                    entries.append((rel, b))
        return (digest(entries) if entries else None), len(entries)

    def health(self) -> dict:
        """The /health block. Never raises.

        A value that could not be measured is None AND fingerprint_error says why
        (v0.3.57): consumers must report UNKNOWN for it, never fall back to the
        commit's fingerprint (review 2026-09-25). checkout_sha is the commit the
        tracked-file list was read from -- the checkout's HEAD now, which moves
        on a model-only deploy while git_sha (the process's start) does not."""
        try:
            runtime, n = self.compute()
            code_now, _ = self.compute(CODE_PATHS)
            out = {"runtime_fingerprint": runtime, "runtime_files": n,
                   "code_fingerprint_started": self.code_started,
                   "code_fingerprint_disk": code_now,
                   "restart_pending": (None if not (self.code_started and code_now)
                                       else code_now != self.code_started),
                   "checkout_sha": self._head,
                   "fingerprint_paths": str(PATHS_FILE)}
            errors = []
            if runtime is None:
                errors.append(f"no tracked file matched {PATHS_FILE}" if self.paths
                              else f"{PATHS_FILE} is missing or empty")
            if self.code_started is None:
                errors.append(f"startup code fingerprint not captured: {self.error or 'no code files matched'}")
            if errors:
                out["fingerprint_error"] = "; ".join(errors)[:300]
            return out
        except Exception as e:
            return {"runtime_fingerprint": None, "fingerprint_error": f"{type(e).__name__}: {e}"[:200],
                    "code_fingerprint_started": self.code_started, "restart_pending": None,
                    "fingerprint_paths": str(PATHS_FILE)}


def from_git(repo, sha, paths=None) -> tuple[str | None, int]:
    """The same fingerprint computed from a commit (for ops scripts)."""
    repo = Path(repo)
    paths = paths or runtime_paths(repo)
    out = subprocess.run(["git", "-C", str(repo), "ls-tree", "-r", sha, "--", *paths],
                         capture_output=True, text=True, timeout=15, check=True).stdout
    entries = []
    for ln in out.splitlines():
        meta, _, path = ln.partition("\t")
        parts = meta.split()
        if len(parts) == 3 and parts[1] == "blob":
            entries.append((path, parts[2]))
    return (digest(entries) if entries else None), len(entries)
