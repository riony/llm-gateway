"""Phase 0 guards (2026-09-06): R8 loop liveness + usage write off the event loop."""
import asyncio, sqlite3, tempfile, time, logging
from pathlib import Path
import pytest

from llm_gateway.main import _loop_status, _on_loop_done
from llm_gateway.usage import UsageDB, UsageScanner


# ---------------------------------------------------------------- R8 ----
def _run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


def test_loop_status_states():
    async def scenario():
        stop = asyncio.Event()
        async def ok(): return None
        async def boom(): raise RuntimeError("tick failed outside the try")
        async def forever(): await asyncio.sleep(3600)

        t_ok, t_boom, t_run = (asyncio.create_task(ok(), name="ok"),
                               asyncio.create_task(boom(), name="boom"),
                               asyncio.create_task(forever(), name="run"))
        await asyncio.sleep(0)            # let ok/boom finish
        await asyncio.sleep(0)
        assert _loop_status(None, stop) == "not-started"
        assert _loop_status(t_run, stop) == "running"
        assert _loop_status(t_ok, stop) == "exited"      # normal return != degraded
        assert _loop_status(t_boom, stop) == "dead"      # exception == degraded
        t_run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t_run
        assert _loop_status(t_run, stop) == "cancelled"
    _run(scenario())


def test_on_loop_done_logs_death_loudly(caplog):
    async def scenario():
        async def boom(): raise ValueError("silent no more")
        t = asyncio.create_task(boom(), name="replacement_loop")
        t.add_done_callback(_on_loop_done)
        with pytest.raises(ValueError):
            await t
        await asyncio.sleep(0)            # callbacks run on the next loop step
    with caplog.at_level(logging.ERROR, logger="llm_gateway.main"):
        _run(scenario())
    msgs = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert any("replacement_loop DIED" in m for m in msgs), msgs


# ------------------------------------------------ usage write off-loop ----
def _fresh_db():
    d = Path(tempfile.mkdtemp())
    return UsageDB(d / "usage.db")


def _scanner(db):
    sc = UsageScanner(db, user="u", group="g", token_prefix="lgw_test", model="m",
                      jobid="1", requested_model="m")
    sc.feed(b'{"usage":{"prompt_tokens":3,"completion_tokens":5}}')
    return sc


def _rows(db):
    return sqlite3.connect(db.path).execute("select count(*) from usage").fetchone()[0]


def test_finish_inline_when_no_event_loop():
    db = _fresh_db()
    _scanner(db).finish(200)
    assert _rows(db) == 1


def test_finish_offloads_when_loop_running():
    """With a running loop, finish() must return without doing the SQLite
    write inline; the row lands via the executor shortly after."""
    db = _fresh_db()
    async def scenario():
        sc = _scanner(db)
        # Make the write observably slow so an inline call would be measurable.
        real = db.record
        def slow(**kw):
            time.sleep(0.25); return real(**kw)
        db.record = slow
        t0 = time.monotonic()
        sc.finish(200)
        assert time.monotonic() - t0 < 0.1, "finish() blocked the event loop"
        assert _rows(db) == 0                      # not yet — it's in the executor
        for _ in range(40):                        # <= 2 s
            await asyncio.sleep(0.05)
            if _rows(db) == 1:
                break
        assert _rows(db) == 1
    _run(scenario())


def test_finish_offload_failure_is_logged_not_raised(caplog):
    db = _fresh_db()
    async def scenario():
        sc = _scanner(db)
        def broken(**kw): raise sqlite3.OperationalError("disk I/O error")
        db.record = broken
        sc.finish(200)                              # must not raise
        await asyncio.sleep(0.2)
    with caplog.at_level(logging.WARNING, logger="llm_gateway.usage"):
        _run(scenario())
    assert any("usage record failed" in r.getMessage() for r in caplog.records)


# ------------------------------------------------ /health integration ----
# Reuse the RBAC fixtures (pytest prepends tests/ to sys.path).
from test_rbac import test_env, client  # noqa: E402,F401


def test_health_reports_loops_and_degrades_on_dead_loop(client):
    body = client.get("/health").json()
    assert "loops" in body and {"replacement", "failover"} <= set(body["loops"])
    from llm_gateway import __version__
    assert body["version"] == __version__
    # The fixture mocks background tasks; whatever their state, nothing is 'dead'.
    assert body["status"] != "degraded" or not any(v == "dead" for v in body["loops"].values())

    # Simulate the R8 failure: the replacement loop task ended with an exception.
    app = client.app
    async def boom(): raise RuntimeError("loop died")
    async def make():
        t = asyncio.create_task(boom(), name="replacement_loop")
        try: await t
        except RuntimeError: pass
        return t
    original = app.state.replacement_task
    app.state.replacement_task = asyncio.new_event_loop().run_until_complete(make())
    try:
        body = client.get("/health").json()
        assert body["loops"]["replacement"] == "dead"
        assert body["status"] == "degraded"
    finally:
        app.state.replacement_task = original


def test_shutdown_survives_a_dead_loop(client):
    """A loop that died must not make gateway shutdown raise (it did: awaiting
    a task that finished with an exception re-raises it)."""
    app = client.app
    async def boom(): raise RuntimeError("loop died")
    async def make():
        t = asyncio.create_task(boom(), name="failover_loop")
        try: await t
        except RuntimeError: pass
        return t
    app.state.failover_task = asyncio.new_event_loop().run_until_complete(make())
    # TestClient's context exit runs the shutdown handlers; must not raise.
    with client:
        pass


# ------------------------------------------------------- hot reload ----
def test_reload_noop_when_nothing_changed(test_env):
    cfg = test_env["cfg"]
    cfg.reload_if_changed()            # prime fingerprints
    assert cfg.reload_if_changed() == {}


def test_reload_picks_up_new_model_and_reloads_groups(test_env):
    cfg = test_env["cfg"]
    cfg.reload_if_changed()
    before = set(cfg.models)
    (cfg.models_dir / "new-model.toml").write_text("""
[model]
name = "new-model"
[backend]
name = "sglang"
[pbs]
project = "hpc_test"
queue = "SCHEDULER_QUEUE"
nodes = 1
gpus_per_node = 1
ncpus = 8
mem = "64gb"
walltime = "01:00:00"
[gateway]
served_model_name = "new-model"
""")
    summary = cfg.reload_if_changed()
    assert "new-model" in cfg.models and "new-model" not in before
    assert summary["models"]["added"] == ["new-model"]
    assert summary["groups"]["reason"] == "models changed"   # groups re-validated


def test_reload_group_edit_without_models_change(test_env):
    cfg = test_env["cfg"]
    cfg.reload_if_changed()
    gfile = next(cfg.groups_dir.glob("*.toml"))
    name = gfile.stem
    txt = gfile.read_text()
    # bump mtime + content: add a serving alias pointing at an existing model
    model = next(iter(cfg.groups[name].models))
    if "[serving.aliases]" not in txt:
        txt += f'\n[serving.aliases]\n"{name}-hot" = "{model}"\n'
    else:
        txt += f'\n"{name}-hot" = "{model}"\n'
    import os, time as _t
    gfile.write_text(txt)
    os.utime(gfile, ns=(_t.time_ns(), _t.time_ns()))
    summary = cfg.reload_if_changed()
    assert "groups" in summary and "models" not in summary
    assert cfg.groups[name].aliases.get(f"{name}-hot") == model


def test_reload_keeps_old_table_when_every_file_is_broken(test_env, caplog):
    cfg = test_env["cfg"]
    cfg.reload_if_changed()
    good = dict(cfg.models)
    assert good
    for p in cfg.models_dir.glob("*.toml"):
        p.write_text("this is = not [valid toml")
    with caplog.at_level(logging.ERROR, logger="llm_gateway.config"):
        cfg.reload_if_changed()
    assert dict(cfg.models) == good, "a total parse failure must not wipe the fleet"
    assert any("keeping the previous" in r.getMessage() for r in caplog.records)


def test_health_has_config_reload_loop_and_git_sha(client):
    body = client.get("/health").json()
    assert "config_reload" in body["loops"]
    assert body["git_sha"] and body["git_sha"] != ""


def test_reload_keeps_previous_group_when_its_file_breaks(test_env, caplog):
    """2026-09-07 incident: an invalid edit to gateway-admin.toml unloaded the
    production group. A broken file must keep the last valid spec, loudly."""
    cfg = test_env["cfg"]; cfg.reload_if_changed()
    gfile = next(cfg.groups_dir.glob("*.toml")); name = gfile.stem
    good = cfg.groups[name]
    import os, time as _t
    gfile.write_text('models = [\\"broken\\", "x"]\n[serving]\n'); os.utime(gfile, ns=(_t.time_ns(), _t.time_ns()))
    with caplog.at_level(logging.ERROR, logger="llm_gateway.config"):
        cfg.reload_if_changed()
    assert cfg.groups[name] is good                       # still served
    assert any("INVALID" in r.getMessage() and name in r.getMessage() for r in caplog.records)
