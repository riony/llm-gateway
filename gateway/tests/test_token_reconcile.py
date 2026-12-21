"""Token-sync repair (2026-11), unit level: no database. The Postgres-backed scenarios are in
test_db.py (section "token-sync repair"), which the CI Postgres job runs."""
import fcntl
import json
import os
import subprocess
import sys
import threading
import time
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from llm_gateway import token_reconcile as tr
from llm_gateway.tokens import TokenStore


def _rec(**kw):
    base = dict(prefix="lgw_aaaaaaaa", hash="h1", user="u", group="g", role="member", label=None,
                allowed_models=[], created_at="2026-11-01T00:00:00+00:00", revoked_at=None)
    base.update(kw)
    return types.SimpleNamespace(**base)


def _pg(**kw):
    base = dict(hash="h1", user="u", group="g", role="member", label="", allowed_models=[],
                created_at=datetime(2026, 11, 1, 8, tzinfo=timezone(timedelta(hours=8))), revoked_at=None)
    base.update(kw)
    return base


# ------------------------------------------------------------------ comparison rules
def test_comparison_normalises_timestamps_labels_and_lists():
    assert tr.token_field_diffs(_rec(), _pg()) == []                    # same instant, other zone; None == ""
    assert tr.token_field_diffs(_rec(allowed_models=["a", "b"]), _pg(allowed_models=["b", "a"])) == ["allowed_models"]
    assert tr.token_field_diffs(_rec(created_at="2026-11-01T00:00:01+00:00"), _pg()) == ["created_at"]
    assert tr.instant("2026-11-01T00:00:00Z") == tr.instant(datetime(2026, 11, 1, tzinfo=timezone.utc))
    assert tr.instant(None) is None and tr.instant("") is None


def test_diff_tokens_classifies_every_case():
    file_recs = [_rec(prefix="lgw_missing0"), _rec(prefix="lgw_differs0", role="admin"),
                 _rec(prefix="lgw_conflict", hash="other"), _rec(prefix="lgw_resurrec"),
                 _rec(prefix="lgw_bothrevk", revoked_at="2026-11-02T00:00:00+00:00"), _rec(prefix="lgw_equal000")]
    pg = {"lgw_differs0": _pg(), "lgw_conflict": _pg(), "lgw_resurrec": _pg(revoked_at=datetime(2026, 11, 3, tzinfo=timezone.utc)),
          "lgw_bothrevk": _pg(revoked_at=datetime(2026, 11, 4, tzinfo=timezone.utc)), "lgw_equal000": _pg(),
          "lgw_pgonly00": _pg()}
    d = tr.diff_tokens(file_recs, pg)
    assert d["missing"] == ["lgw_missing0"]
    assert d["differing"] == [("lgw_differs0", ["role"])]
    assert d["hash_conflicts"] == ["lgw_conflict"]
    assert [p for p, _h, _t in d["resurrect"]] == ["lgw_resurrec"]
    assert d["revoked_at_differs"] == ["lgw_bothrevk"]
    assert d["pg_only"] == ["lgw_pgonly00"]


def test_audit_gaps_cutoff_grace_backlog_and_unparseable(tmp_path):
    p = tmp_path / "a.audit"
    lines = [json.dumps({"ts": "2026-11-01T00:00:00+00:00", "action": "issue", "actor": "cli:x"}),   # backlog
             json.dumps({"ts": "2026-11-05T00:00:00+00:00", "action": "issue", "actor": "cli:x"}),   # == cutoff
             "", "not json",
             json.dumps({"action": "issue"}),                                                       # no ts
             json.dumps({"ts": "2026-11-06T00:00:00+00:00", "action": "revoke", "actor": "cli:x"})]
    p.write_text("\n".join(lines) + "\n")
    entries = tr.read_audit(p)
    assert [n for n, _ in entries] == [1, 2, 4, 5, 6]                  # physical numbering, empty skipped
    since = tr.instant("2026-11-05T00:00:00+00:00")
    now = tr.instant("2026-11-06T00:00:10+00:00")
    g = tr.audit_gaps(entries, set(), since, now, grace=30)
    assert [n for n, _ in g["backlog"]] == [1]
    assert [n for n, _ in g["deliver"]] == [2]                         # boundary inclusive
    assert [n for n, _ in g["young"]] == [6]                           # inside the grace
    assert g["unparseable"] == [4, 5]
    g2 = tr.audit_gaps(entries, set(), None, now, grace=0)
    assert g2["deliver"] == [] and len(g2["backlog"]) == 3             # no cutoff: nothing deliverable
    g3 = tr.audit_gaps(entries, {tr.audit_hash(entries[1][1])}, since, now, grace=0)
    assert [n for n, _ in g3["deliver"]] == [6]                        # present in Postgres: skipped


def test_error_label_never_carries_message_text():
    secret = "ab" * 32
    e = ValueError(f"duplicate key value (hash)=({secret})")
    assert tr.error_label(e) == "ValueError" and secret not in tr.error_label(e)

    class UniqueViolation(Exception):
        sqlstate = "23505"
    assert tr.error_label(UniqueViolation(secret)) == "UniqueViolation/23505"

    class Weird(Exception):
        sqlstate = "x'; drop"
    assert tr.error_label(Weird(secret)) == "Error"


def test_effective_mode_requires_a_past_cutoff_for_on():
    now = time.time()
    past = datetime.fromtimestamp(int(now) - 3600, timezone.utc).isoformat()
    future = datetime.fromtimestamp(int(now) + 3600, timezone.utc).isoformat()
    fractional = datetime.fromtimestamp(int(now) - 3600 + 0.5, timezone.utc).isoformat()
    R = lambda mode, since: tr.TokenReconciler(None, "", mode, since).effective(now)
    assert R("on", past)[0] == "on" and R("on", past)[2] is None
    assert R("on", None) == ("observe", None, "ConfigError")
    assert R("on", future)[0] == "observe" and R("on", future)[2] == "ConfigError"
    assert R("on", "garbage")[0] == "observe"
    # review r1 #3: audit timestamps have 1 s resolution, so the cutoff must be a whole second
    assert R("on", fractional) == ("observe", None, "ConfigError")
    assert R("on", "2026-11-01T00:00:00.0001+08:00") == ("observe", None, "ConfigError")   # below 1 ms
    assert R("on", "2026-11-01T00:00:00+08:00")[0] == "on"
    assert R("observe", None) == ("observe", None, None)
    assert R("off", past)[0] == "off"
    assert R("bogus", None)[0] == "off"


# ------------------------------------------------------------------ the token store
def test_snapshot_refuses_a_bad_current_file_even_with_a_good_cache(tmp_path):
    store = TokenStore(tmp_path / "tokens.json")
    store.issue("u")
    recs, _ = store.snapshot()
    assert len(recs) == 1
    (tmp_path / "tokens.json").write_text("{corrupt")
    with pytest.raises(RuntimeError):
        store.snapshot()
    assert len(store.list_all()) == 1                                  # the cache list_all() would have used
    (tmp_path / "tokens.json").unlink()
    with pytest.raises(RuntimeError):
        store.snapshot()


def test_reapply_revocation_exact_identity_stop_flag_and_no_mirror(tmp_path):
    store = TokenStore(tmp_path / "tokens.json")
    calls = []
    store.pg = types.SimpleNamespace(upsert_token=lambda r: calls.append("tok"), audit=lambda e: calls.append("aud"))
    _, rec = store.issue("u")
    calls.clear()
    pg_ts = "2026-11-08T01:02:03+00:00"
    assert store.reapply_revocation(rec.prefix, "wrong-hash", pg_ts) == (False, None)
    stop = threading.Event(); stop.set()
    assert store.reapply_revocation(rec.prefix, rec.hash, pg_ts, stop=stop) == (False, None)
    assert store.list_all()[0].revoked_at is None
    applied, entry = store.reapply_revocation(rec.prefix, rec.hash, pg_ts)
    assert applied and entry["action"] == "revoke_reapplied" and entry["pg_revoked_at"] == pg_ts
    assert store.list_all()[0].revoked_at == pg_ts
    assert calls == []                                                 # no mirror side effects (B3)
    assert store.reapply_revocation(rec.prefix, rec.hash, pg_ts) == (False, None)   # only active -> revoked


def test_reapply_revocation_lock_is_bounded(tmp_path):
    store = TokenStore(tmp_path / "tokens.json")
    _, rec = store.issue("u")
    holder = subprocess.Popen([sys.executable, "-c",
                               "import fcntl,os,sys,time; fd=os.open(sys.argv[1], os.O_RDWR|os.O_CREAT, 0o600); "
                               "fcntl.flock(fd, fcntl.LOCK_EX); print('held', flush=True); time.sleep(30)",
                               str(store.lock_path)], stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        t0 = time.monotonic()
        with pytest.raises(TimeoutError):
            store.reapply_revocation(rec.prefix, rec.hash, "2026-11-08T00:00:00+00:00", lock_timeout=0.5)
        assert time.monotonic() - t0 < 3
    finally:
        holder.kill(); holder.wait()
    assert store.list_all()[0].revoked_at is None                      # nothing written, then or later


def test_every_mutation_appends_its_audit_line_inside_the_file_lock(tmp_path):
    """B5: while a mutation appends its audit line, another holder cannot take the lock."""
    store = TokenStore(tmp_path / "tokens.json")
    seen = []
    orig = store._append_audit_line

    def probe(entry):
        fd = os.open(store.lock_path, os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            seen.append((entry["action"], "UNLOCKED"))
            fcntl.flock(fd, fcntl.LOCK_UN)
        except BlockingIOError:
            seen.append((entry["action"], "locked"))
        finally:
            os.close(fd)
        orig(entry)
    store._append_audit_line = probe
    _, a = store.issue("a", group="g1")
    _, b = store.issue("b", group="g1")
    store.set_group(a.prefix, "g2")
    store.set_allowed_models(a.prefix, ["m"])
    store.revoke_scoped(b.prefix, "g1")
    store.revoke(prefix=a.prefix)
    store.purge_revoked()
    assert [s for _, s in seen] == ["locked"] * 7, seen
    assert [a for a, _ in seen] == ["issue", "issue", "set_group", "set_allowed_models", "revoke_scoped",
                                    "revoke", "purge_revoked"]


def test_audit_append_is_fsynced_and_returns_the_entry(tmp_path, monkeypatch):
    store = TokenStore(tmp_path / "tokens.json")
    synced = []
    real = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (synced.append(fd), real(fd)))
    e = store._audit("note", "cli:test", mirror=False, x=1)
    assert e["action"] == "note" and synced
    assert json.loads(store.audit_path.read_text().splitlines()[-1])["x"] == 1
    monkeypatch.setattr(store, "_append_audit_line", lambda entry: (_ for _ in ()).throw(OSError("disk")))
    assert store._audit("note", "cli:test") is None                    # never raises
    with pytest.raises(OSError):
        store.append_audit_strict({"ts": "x"})                         # the strict path does


def test_purge_keeps_due_revocations_postgres_does_not_hold(tmp_path):
    store = TokenStore(tmp_path / "tokens.json")
    _, a = store.issue("a"); _, b = store.issue("b"); _, c = store.issue("c")
    store.revoke(prefix=a.prefix); store.revoke(prefix=b.prefix)
    n = store.purge_revoked(durable={(a.prefix, a.hash), (b.prefix, "not-b's-hash")})
    assert n == 1 and store.last_purge_kept_not_durable == [b.prefix]
    left = {r.prefix for r in store.list_all()}
    assert left == {b.prefix, c.prefix}
    last = json.loads(store.audit_path.read_text().splitlines()[-1])
    assert last["action"] == "purge_revoked" and last["kept_not_durable"] == [b.prefix]
    # older_than: a recent revocation is not "due", so it is neither purged nor reported
    store.revoke(prefix=c.prefix)
    assert store.purge_revoked(older_than_days=30, durable=set()) == 0
    assert store.last_purge_kept_not_durable == []


# ------------------------------------------------------------------ CLI guards
def _cli(tmp_path, monkeypatch, passive, role, *argv):
    from llm_gateway import admin
    cfgf = tmp_path / "gw.toml"
    cfgf.write_text(f"[gateway]\npassive = {'true' if passive else 'false'}\n")
    role_file = tmp_path / "role"
    if role:
        role_file.write_text(role + "\n")
    monkeypatch.setattr(admin, "ROLE_FILE", role_file)
    return admin.main(["--config", str(cfgf), "--tokens-file", str(tmp_path / "tokens.json"), *argv])


def test_cli_refuses_token_mutations_on_a_standby(tmp_path, monkeypatch, capsys):
    assert _cli(tmp_path, monkeypatch, True, "passive", "issue", "--user", "x") == 2
    assert "REFUSED" in capsys.readouterr().err
    assert not (tmp_path / "tokens.json").exists() or "x" not in (tmp_path / "tokens.json").read_text()
    assert _cli(tmp_path, monkeypatch, True, "", "revoke", "--user", "x", "--yes") == 2
    # promoted standby: allowed, with a warning
    assert _cli(tmp_path, monkeypatch, True, "active-promoted", "issue", "--user", "y") == 0
    out = capsys.readouterr()
    assert "PROMOTED standby" in out.err
    # mirror writers: refused on any configured standby, promoted or not
    assert _cli(tmp_path, monkeypatch, True, "active-promoted", "pg-backfill", "--dsn", "postgresql://u@127.0.0.1:1/x") == 2
    assert _cli(tmp_path, monkeypatch, True, "passive", "pg-audit-reconcile", "--dsn", "postgresql://u@127.0.0.1:1/x") == 2
    # the primary: allowed
    assert _cli(tmp_path, monkeypatch, False, "", "issue", "--user", "z") == 0


def test_cli_purge_refused_without_postgres(tmp_path, monkeypatch, capsys):
    store = TokenStore(tmp_path / "tokens.json")
    _, a = store.issue("a"); store.revoke(prefix=a.prefix)
    rc = _cli(tmp_path, monkeypatch, False, "", "purge-revoked", "--dsn", "postgresql://u@127.0.0.1:1/x")
    assert rc == 2 and "REFUSED" in capsys.readouterr().err
    assert [r.prefix for r in TokenStore(tmp_path / "tokens.json").list_all()] == [a.prefix]


# ------------------------------------------------------------------ the loop
def test_loop_stops_promptly_and_passes_never_overlap():
    import asyncio
    rec = tr.TokenReconciler(None, "postgresql://u@127.0.0.1:1/x", "observe", None, interval=0.05)
    running, overlaps = [0], []

    async def fake_pass():
        running[0] += 1
        if running[0] > 1:
            overlaps.append(1)
        await asyncio.sleep(0.02)
        running[0] -= 1
        return {}
    rec.run_pass = fake_pass

    async def go():
        stop = asyncio.Event()
        task = asyncio.create_task(rec.loop(stop))
        await asyncio.sleep(0.3)
        stop.set()
        await asyncio.wait_for(task, timeout=2)
    asyncio.new_event_loop().run_until_complete(go())
    assert overlaps == []


def test_unreachable_postgres_is_reported_as_a_class_only():
    import asyncio
    store = types.SimpleNamespace(snapshot=lambda: ([], None), audit_path=Path("/nonexistent"))
    rec = tr.TokenReconciler(store, "postgresql://user@127.0.0.1:1/db", "observe", None)
    asyncio.new_event_loop().run_until_complete(rec.run_pass())
    err = rec.health()["last_error"]
    assert err.split("/")[0] in tr._ERROR_CLASSES and "127.0.0.1" not in err and "user" not in err


# ------------------------------------------------------------------ shutdown (review r1 #1)
def _shutdown_case(fake_pass, *, wait, cancel_wait=1.0, settle=0.1):
    import asyncio
    rec = tr.TokenReconciler(None, "postgresql://u@127.0.0.1:1/x", "observe", None, interval=3600)
    rec.run_pass = fake_pass

    async def go():
        task = asyncio.create_task(rec.loop(asyncio.Event()))
        await asyncio.sleep(settle)
        t0 = time.monotonic()
        outcome = await rec.shutdown(task, wait=wait, cancel_wait=cancel_wait)
        return outcome, time.monotonic() - t0, task.done()
    return rec, asyncio.new_event_loop().run_until_complete(go())


def test_shutdown_between_passes_cancels_the_sleep_at_once():
    import asyncio

    async def quick():
        return {}
    rec, (outcome, took, done) = _shutdown_case(quick, wait=10)
    assert outcome == "finished" and done and took < 1 and rec.stop.is_set()


def test_shutdown_waits_for_a_pass_that_honours_stop():
    import asyncio
    rec_box = []

    async def honours():
        while not rec_box[0].stop.is_set():
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.2)                  # finishing its last statement, then rollback
        return {}
    rec = tr.TokenReconciler(None, "", "observe", None, interval=3600)
    rec_box.append(rec)
    rec.run_pass = honours

    async def go():
        task = asyncio.create_task(rec.loop(asyncio.Event()))
        await asyncio.sleep(0.05)
        assert rec._in_pass
        return await rec.shutdown(task, wait=5), task.done()
    outcome, done = asyncio.new_event_loop().run_until_complete(go())
    assert outcome == "finished" and done


def test_shutdown_cancels_a_pass_that_overruns_the_wait():
    import asyncio
    unwound = []

    async def stuck():
        try:
            await asyncio.sleep(3600)
        finally:
            unwound.append(1)                     # the connection's context exits here: server rollback
    rec, (outcome, took, done) = _shutdown_case(stuck, wait=0.3)
    assert outcome == "cancelled" and done and unwound == [1] and took < 2


def test_shutdown_waits_for_a_running_file_worker_and_cancels_queued_ones():
    import asyncio
    rec = tr.TokenReconciler(None, "", "observe", None)
    started, ran = threading.Event(), []

    def slow():
        started.set(); time.sleep(0.5); ran.append("slow")

    async def go():
        a = asyncio.ensure_future(rec._in_thread(slow))
        b = asyncio.ensure_future(rec._in_thread(lambda: ran.append("queued")))
        await asyncio.get_running_loop().run_in_executor(None, started.wait)
        outcome = await rec.shutdown(None)
        await asyncio.gather(a, b, return_exceptions=True)
        return outcome
    outcome = asyncio.new_event_loop().run_until_complete(go())
    assert outcome == "idle" and ran == ["slow"]


def test_shutdown_never_returns_while_a_file_worker_runs():
    """Review r2 #1, unit level: a worker that is already running is waited for (held 0.8 s,
    eight warning intervals); shutdown returns only after it has finished. This proves the
    ordering, not the absence of a deadline: that rests on reading shutdown() (review r3
    note 2)."""
    import asyncio
    rec = tr.TokenReconciler(None, "", "observe", None)
    started, release, order = threading.Event(), threading.Event(), []

    def stalled():
        started.set(); release.wait(30); order.append("worker done")

    async def go():
        w = asyncio.ensure_future(rec._in_thread(stalled))
        await asyncio.get_running_loop().run_in_executor(None, started.wait, 10)
        sd = asyncio.create_task(rec.shutdown(None, worker_warn=0.1))
        await asyncio.sleep(0.8)
        early = sd.done()
        release.set()
        outcome = await asyncio.wait_for(sd, 10)
        order.append("shutdown returned")
        await w
        return early, outcome
    early, outcome = asyncio.new_event_loop().run_until_complete(go())
    assert not early and order == ["worker done", "shutdown returned"]
    assert outcome == "idle, waited for the file worker"
