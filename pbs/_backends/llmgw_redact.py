#!/usr/bin/env python3
"""llmgw_redact.py ENVVAR -- copy stdin to stdout with a worker's key removed (B2a).

SGLang logs its whole ServerArgs at start-up, api_key included, even when the launcher
keeps the key out of every command line (B0 test, job 88067). A keyed worker's output
therefore passes through this filter before it reaches the job log:

  * every occurrence of the key itself (read from the environment variable ENVVAR, never
    from argv) becomes [redacted];
  * api_key='...' / admin_api_key='...' (and the "..." form) becomes ...='[redacted]',
    whatever the value; api_key=None is left as it is.

Line by line, flushed per line, binary-safe. It never stops early: a line that cannot be
redacted is replaced by a marker (never passed raw), and if the log cannot be written any
more the filter keeps reading and discarding, so the server never blocks or sees a broken
pipe because of it. Python 3.6 compatible.
"""
import os
import re
import sys

PATTERN = re.compile(rb"""\b((?:admin_)?api_key)=('[^']*'|"[^"]*")""")


def redact(line, key):
    if key:
        line = line.replace(key, b"[redacted]")
    return PATTERN.sub(rb"\1='[redacted]'", line)


def main(argv):
    key = os.environ.get(argv[0], "").strip().encode() if argv else b""
    if len(key) < 8:                       # never "redact" a trivially short string everywhere
        key = b""
    out, writable = sys.stdout.buffer, True
    for line in iter(sys.stdin.buffer.readline, b""):
        try:
            line = redact(line, key)
        except Exception:                  # cannot be shown safely: dropped, never passed raw
            line = b"[llmgw_redact: line dropped]\n"
        if not writable:
            continue                       # keep draining: the server must never block or break
        try:
            out.write(line)
            out.flush()
        except OSError:
            writable = False
    # every line was flushed as it went; skip the interpreter's final flush, which would turn
    # an unwritable log into a non-zero exit after the work is done
    os._exit(0)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
