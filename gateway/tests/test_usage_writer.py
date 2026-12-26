"""v0.8.0 (AD-20261103-02): UsageDB writes through one long-lived connection, synchronous=FULL.

A connection per write meant every close, when it was the only connection open, checkpointed
the WAL and deleted it (4 fsync + 2 unlink per write). That capped writes near the B4 request
rate, and the backlog in the default executor queued the priority readiness read behind it."""
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest

from llm_gateway.usage import UsageDB

KW = dict(user="u", group="g", token_prefix="p", model="m", prompt_tokens=1, completion_tokens=2,
          cached_tokens=0, latency_ms=3, status=200)


def _count(path, table="usage"):
    con = sqlite3.connect(path)
    try:
        return con.execute(f"select count(*) from {table}").fetchone()[0]
    finally:
        con.close()


class _Broken:
    """A write connection whose statements fail (disk error, lock timeout)."""
    def __init__(self):
        self.closed = self.rolled_back = False

    def execute(self, *a):
        raise sqlite3.OperationalError("disk I/O error")

    def rollback(self):
        self.rolled_back = True

    def close(self):
        self.closed = True


def test_writes_share_one_full_sync_connection_and_are_committed_on_return(tmp_path):
    db = UsageDB(tmp_path / "usage.db")
    assert db._wcon is None                                    # opened by the first write, not by readers
    db.record(**KW)
    con = db._wcon
    assert con.execute("PRAGMA synchronous").fetchone()[0] == 2           # FULL: the WAL is synced per commit
    assert con.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    for _ in range(5):
        db.record(**KW)
    db.record_estimate(group="g", user="u", model="m", tokens=10, request_id="r1")
    assert db._wcon is con
    assert _count(db.path) == 6 and _count(db.path, "priority_estimates") == 1   # visible to a new connection
    assert (tmp_path / "usage.db-wal").exists()                # no longer checkpointed away per write


def test_a_failed_write_drops_the_connection_and_the_next_one_reopens(tmp_path):
    db = UsageDB(tmp_path / "usage.db")
    db.record(**KW)
    db._wcon.close()
    db._wcon = broken = _Broken()
    db.record(**KW)                                            # non-fatal, as before: logged and dropped
    assert broken.rolled_back and broken.closed and db._wcon is None
    db._wcon = broken = _Broken()
    with pytest.raises(sqlite3.OperationalError):
        db.record_estimate(group="g", user="u", model="m", tokens=1)       # raises to its caller, as before
    assert broken.closed and db._wcon is None
    db.record(**KW)
    assert _count(db.path) == 2 and db._wcon is not None


def test_twenty_threads_lose_and_duplicate_nothing_and_the_mirror_gets_each_rowid(tmp_path):
    db = UsageDB(tmp_path / "usage.db")
    sent = []
    db.pg = type("PG", (), {"record_usage": lambda self, **kw: sent.append(kw["src_id"])})()
    with ThreadPoolExecutor(20) as ex:
        list(ex.map(lambda i: db.record(**{**KW, "latency_ms": i}), range(400)))
    con = sqlite3.connect(db.path)
    ids = sorted(r[0] for r in con.execute("select id from usage"))
    con.close()
    assert len(ids) == 400 and sorted(sent) == ids


def test_close_checkpoints_and_a_later_write_reopens(tmp_path):
    db = UsageDB(tmp_path / "usage.db")
    for _ in range(10):
        db.record(**KW)
    db.close()
    assert db._wcon is None
    wal = tmp_path / "usage.db-wal"
    assert not wal.exists() or wal.stat().st_size == 0         # the last close folded the WAL in
    db.close()                                                  # idempotent
    db.record(**KW)
    assert _count(db.path) == 11


# ---- v0.8.1 (v0.8.0 review follow-ups 6, 7, 10) ----

def test_short_connections_sync_fully_too(tmp_path):
    """Job-history and job-identity writes use _connect: on disk at their own commit."""
    db = UsageDB(tmp_path / "usage.db")
    con = db._connect()
    try:
        assert con.execute("PRAGMA synchronous").fetchone()[0] == 2
    finally:
        con.close()


def test_the_cursor_is_closed_while_the_lock_is_held(tmp_path):
    db = UsageDB(tmp_path / "usage.db")
    seen = []

    class Cur:
        lastrowid = 7

        def close(self):
            seen.append(db._lock.locked())

    class Con:
        def execute(self, *a):
            return Cur()

        def commit(self):
            pass

    db._wcon = Con()
    assert db._write("insert", ()) == 7 and seen == [True]


def test_estimates_mirror_their_own_rowid_beside_usage_rows(tmp_path):
    db = UsageDB(tmp_path / "usage.db")
    sent = {"usage": [], "est": []}
    db.pg = type("PG", (), {
        "record_usage": lambda self, **kw: sent["usage"].append(kw["src_id"]),
        "record_estimate": lambda self, **kw: sent["est"].append((kw["src_id"], kw["request_id"])),
    })()

    def one(i):
        if i % 3:
            db.record(**{**KW, "latency_ms": i})
        else:
            db.record_estimate(group="g", user="u", model="m", tokens=i, request_id=f"r{i}")

    with ThreadPoolExecutor(12) as ex:
        list(ex.map(one, range(300)))
    con = sqlite3.connect(db.path)
    usage_ids = sorted(r[0] for r in con.execute("select id from usage"))
    est = sorted(con.execute("select id, request_id from priority_estimates"))
    con.close()
    assert len(usage_ids) == 200 and sorted(sent["usage"]) == usage_ids
    assert len(est) == 100 and sorted(sent["est"]) == est


def test_two_writers_on_one_file_share_it_without_loss(tmp_path):
    """Blue-green hand-over: the old and the new instance each hold a write connection."""
    a, b = UsageDB(tmp_path / "usage.db"), UsageDB(tmp_path / "usage.db")
    sent = {"a": [], "b": []}
    a.pg = type("PG", (), {"record_usage": lambda self, **kw: sent["a"].append(kw["src_id"])})()
    b.pg = type("PG", (), {"record_usage": lambda self, **kw: sent["b"].append(kw["src_id"])})()
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(lambda i: (a if i % 2 else b).record(**{**KW, "latency_ms": i}), range(400)))
    assert a._wcon is not None and b._wcon is not None
    con = sqlite3.connect(a.path)
    ids = sorted(r[0] for r in con.execute("select id from usage"))
    con.close()
    assert len(ids) == 400 and len(sent["a"]) == len(sent["b"]) == 200
    assert not set(sent["a"]) & set(sent["b"]) and sorted(sent["a"] + sent["b"]) == ids


def test_the_write_connection_checkpoints_while_readers_come_and_go(tmp_path):
    """Nothing checkpoints at close any more, so the writer's auto-checkpoint must keep the WAL
    bounded with short readers in between (threshold lowered so the test stays small)."""
    db = UsageDB(tmp_path / "usage.db")
    db.record(**KW)
    db._wcon.execute("PRAGMA wal_autocheckpoint=8")
    for i in range(300):
        db.record(**KW)
        if i % 10 == 0:
            db.report()
    page = db._wcon.execute("PRAGMA page_size").fetchone()[0]
    assert (tmp_path / "usage.db-wal").stat().st_size < 40 * page      # unchecked: 300+ frames
    assert _count(db.path) == 301
