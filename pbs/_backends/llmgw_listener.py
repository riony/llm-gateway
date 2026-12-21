#!/usr/bin/env python3
"""llmgw_listener.py PORT ROOT_PID -- is the listening socket on PORT held by ROOT_PID's tree?

v0.4.0 (review of f2cc64f, finding 3), shared by sglang.sh and vllm.sh since v0.5.4: every
LISTEN socket on the port (/proc/net/tcp{,6}) must belong to our uid and its inode must be
an open fd of a process in ROOT_PID's tree. A keyed job checks this before it ever sends its
key to the port, and again every 10 s while it serves. Exit 0 = ours; otherwise the reason
is on stderr. Python 3.6 compatible (runs on the node, outside the container).
"""
import os, sys
port, root = int(sys.argv[1]), int(sys.argv[2])
inodes = set()
for f in ("/proc/net/tcp", "/proc/net/tcp6"):
    try:
        rows = open(f).read().splitlines()[1:]
    except OSError:
        continue
    for row in rows:
        p = row.split()
        if len(p) < 10 or p[3] != "0A" or int(p[1].rsplit(":", 1)[1], 16) != port:
            continue
        if int(p[7]) != os.getuid():
            sys.exit("port %d is held by uid %s, not this job" % (port, p[7]))
        inodes.add(p[9])
if not inodes:
    sys.exit("nothing listens on port %d" % port)
kids = {}
for d in os.listdir("/proc"):
    if d.isdigit():
        try:
            ppid = int(open("/proc/%s/stat" % d).read().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            continue
        kids.setdefault(ppid, []).append(int(d))
tree, todo = set(), [root]
while todo:
    pid = todo.pop()
    if pid not in tree:
        tree.add(pid)
        todo.extend(kids.get(pid, []))
held = set()
for pid in tree:
    try:
        fds = os.listdir("/proc/%d/fd" % pid)
    except OSError:
        continue
    for fd in fds:
        try:
            t = os.readlink("/proc/%d/fd/%s" % (pid, fd))
        except OSError:
            continue
        if t.startswith("socket:["):
            held.add(t[8:-1])
if not inodes <= held:
    sys.exit("port %d's listening socket is not held by this job's server (pid %d)" % (port, root))
