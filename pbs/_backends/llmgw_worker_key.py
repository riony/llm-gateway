#!/usr/bin/env python3
"""llmgw_worker_key.py -- a gateway-launched job's own worker key (Phase B slice B2a).

  derive SECRET_FILE JOBID OUTDIR [EXPECTED_FP]
        writes OUTDIR/key (the key) and OUTDIR/hdr ("Authorization: Bearer <key>", for the
        job's own readiness check), both 0600, and prints the secret's fingerprint
  fingerprint SECRET_FILE
        prints the secret's fingerprint (16 hex), never the secret
  state SECRET_FILE
        prints exactly one of: ABSENT (lstat says it does not exist -- the only case that
        counts as absent), FP <fingerprint>, UNREADABLE <reason> (exists, or cannot even be
        looked up, but is not a usable secret); exit 0. `gateway-admin worker-auth push`
        writes only after a confirmed ABSENT or an expected FP (review of f453bf1, finding 3)

The key is HMAC-SHA256(secret, "llmgw-worker-job:" + JOBID) with JOBID the numeric part
of the PBS job id; the gateway derives the same value from the job id in the registry
(llm_gateway/workerauth.py), so the key is never transported or stored per job. The
secret file must be a regular file owned by this account and readable by nobody else.
With EXPECTED_FP the derivation refuses a secret whose fingerprint differs (the gateway
passes the fingerprint of ITS copy; a mismatch would launch a worker it cannot use).

Exit status: 0 ok, 2 refused (bad arguments, unsafe or unreadable secret, mismatch).
Python 3.6 compatible (compute nodes and the cluster2 head).
"""
import hashlib
import hmac
import os
import re
import stat
import sys

JOBID_RE = re.compile(r"^[0-9]{1,12}$")
FP_RE = re.compile(r"^[0-9a-f]{16}$")
KEY_DOMAIN = b"llmgw-worker-job:"
FP_DOMAIN = b"llmgw-worker-secret-fingerprint"


class Refused(Exception):
    pass


def read_secret(path):
    # O_NONBLOCK: opening a FIFO (or another special file) put where the secret should be
    # returns at once instead of blocking; the fstat checks below then refuse it (review of
    # 270addb). On a regular file the flag changes nothing.
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as e:
        raise Refused("secret unreadable: %s" % e.strerror)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise Refused("secret is not a regular file")
        if st.st_uid != os.geteuid():
            raise Refused("secret is not owned by this account")
        if stat.S_IMODE(st.st_mode) & 0o077:
            raise Refused("secret is readable by others (mode %o); expected 0600" % stat.S_IMODE(st.st_mode))
        data = os.read(fd, 4096).decode("utf-8", "replace").strip()
    finally:
        os.close(fd)
    if len(data) < 32:
        raise Refused("secret is empty or too short")
    return data


def job_key(secret, jobid):
    return hmac.new(secret.encode(), KEY_DOMAIN + jobid.encode(), hashlib.sha256).hexdigest()


def fingerprint(secret):
    return hmac.new(secret.encode(), FP_DOMAIN, hashlib.sha256).hexdigest()[:16]


def _write_private(path, text):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        os.write(fd, text.encode())
    finally:
        os.close(fd)


def derive(secret_file, jobid, outdir, expected_fp=""):
    jobid = jobid.split(".", 1)[0]
    if not JOBID_RE.match(jobid):
        raise Refused("bad job id")
    if expected_fp and not FP_RE.match(expected_fp):
        raise Refused("bad expected fingerprint")
    st = os.lstat(outdir)
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.geteuid() or stat.S_IMODE(st.st_mode) & 0o077:
        raise Refused("output directory must be this account's, mode 0700")
    secret = read_secret(secret_file)
    fp = fingerprint(secret)
    if expected_fp and fp != expected_fp:
        raise Refused("secret fingerprint %s differs from the gateway's %s" % (fp, expected_fp))
    key = job_key(secret, jobid)
    _write_private(os.path.join(outdir, "key"), key + "\n")
    _write_private(os.path.join(outdir, "hdr"), "Authorization: Bearer %s\n" % key)
    return fp


def state(path):
    try:
        os.lstat(path)
    except FileNotFoundError:
        return "ABSENT"
    except OSError as e:
        return "UNREADABLE cannot look it up: %s" % e.strerror
    try:
        return "FP " + fingerprint(read_secret(path))
    except Refused as e:
        return "UNREADABLE %s" % e


def main(argv):
    try:
        if len(argv) == 2 and argv[0] == "state":
            print(state(argv[1]))
            return 0
        if len(argv) in (4, 5) and argv[0] == "derive":
            print(derive(argv[1], argv[2], argv[3], argv[4] if len(argv) == 5 else ""))
            return 0
        if len(argv) == 2 and argv[0] == "fingerprint":
            print(fingerprint(read_secret(argv[1])))
            return 0
        raise Refused("usage: derive SECRET_FILE JOBID OUTDIR [EXPECTED_FP] | fingerprint SECRET_FILE | "
                      "state SECRET_FILE")
    except Refused as e:
        sys.stderr.write("llmgw_worker_key: %s\n" % e)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
