#!/usr/bin/env python3
"""Worker-side quarantine. Python 3.6+, no dependencies or credentials.

A verified replacement advertises 'verifying', never 'ready', until a private
approval file matches this operation AND this exact worker incarnation.
A missing/unreadable/stale permit fails closed even after gateway restarts.
"""
import json
import os
import stat


def permitted(record, operation, model_sha256, path):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd) as fh:
            st = os.fstat(fh.fileno())
            if not stat.S_ISREG(st.st_mode) or st.st_uid != os.geteuid() or stat.S_IMODE(st.st_mode) & 0o077:
                return False
            permit = json.loads(fh.read(16384))
        if permit.get("operation") != operation or permit.get("model_sha256") != model_sha256:
            return False
        expected = {k: record[k] for k in ("jobid", "served_model_name", "group", "host", "port", "started_at",
                                           "worker_key", "priority_scheduling")}
        return permit.get("binding") == expected and bool(permit.get("report_id"))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def registry_state(record, env):
    op = env.get("LLMGW_VERIFY_OP", "")
    if not op or record["state"] != "ready":
        return record["state"]
    path = os.path.join(env["REGISTRY_DIR"], record["jobid"].split(".")[0] + ".verify-approved")
    return "ready" if permitted(record, op, env.get("LLMGW_VERIFY_MODEL_SHA256", ""), path) else "verifying"
