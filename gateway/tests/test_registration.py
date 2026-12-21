"""Phase 2 worker self-registration: endpoint auth + storage, and refresh()'s
shadow compare / enforce against self-registered rows. Loopback Postgres only."""
import asyncio, functools, json, os, time
from unittest.mock import AsyncMock, patch
import pytest
from test_db import DSN, _psql          # loopback guard + helper
from test_rbac import test_env, client, hdr  # noqa: F401

pytestmark = pytest.mark.skipif(not DSN, reason="set LLMGW_TEST_DSN to run against Postgres")

REC = {"jobid": "70001.PBS_SERVER", "model": "glm-5.2", "served_model_name": "glm-5.2", "host": "10.0.0.5",
       "port": 30001, "state": "ready", "started_at": "2026-09-07T07:00:00+08:00", "last_activity": 1,
       "idle_timeout_minutes": 60, "walltime_seconds": 3600, "group": "cs101", "reg_file": "70001.json"}


@pytest.fixture
def reg_env(test_env, tmp_path):
    cfg = test_env["cfg"]; cfg.postgres_dsn = DSN; cfg.registry_mode = "shadow"
    sf = tmp_path / "reg.secret"; sf.write_text("s3cret-for-tests"); sf.chmod(0o600)
    cfg.worker_registration_secret_file = str(sf)
    cfg.registration_url = "https://gw.example/v1/workers/register"
    _psql("truncate workers")
    return test_env


def _wait(pred, n=60):
    for _ in range(n):
        if pred(): return True
        time.sleep(0.05)
    return False


def test_register_requires_the_secret_and_stores_source_self(reg_env, client):
    assert client.post("/v1/workers/register", json=REC).status_code == 401
    assert client.post("/v1/workers/register", json=REC, headers={"Authorization": "Bearer wrong"}).status_code == 401
    r = client.post("/v1/workers/register", json=REC, headers={"Authorization": "Bearer s3cret-for-tests"})
    assert r.status_code == 200 and r.json()["reg_file"] == "70001.json"
    assert _wait(lambda: _psql("select source, state from workers where reg_file='70001.json'") == [("self", "ready")])
    body = client.get("/health").json()
    assert body["registry"]["mode"] == "shadow" and body["registry"]["self_registrations"] == 1


def test_register_rejects_bad_state_and_is_404_when_disabled(reg_env, client):
    bad = dict(REC, state="booting")
    assert client.post("/v1/workers/register", json=bad, headers={"Authorization": "Bearer s3cret-for-tests"}).status_code == 400
    reg_env["cfg"].worker_registration_secret_file = ""
    assert client.post("/v1/workers/register", json=REC, headers={"Authorization": "Bearer s3cret-for-tests"}).status_code == 404


def test_mirror_never_overwrites_a_self_registered_row(reg_env, client):
    client.post("/v1/workers/register", json=REC, headers={"Authorization": "Bearer s3cret-for-tests"})
    assert _wait(lambda: _psql("select count(*) from workers where source='self'") == [(1,)])
    from llm_gateway.workers import WorkerInfo
    stale = WorkerInfo(jobid="70001.PBS_SERVER", model="glm-5.2", served_model_name="glm-5.2", host="10.0.0.5", port=30001,
                       state="pending", started_at="", last_activity=None, idle_timeout_minutes=60,
                       walltime_seconds=3600, group="cs101", reg_file="70001.json")
    client.app.state.pg.upsert_worker(stale, source="mirror")          # the file scrape, lagging
    time.sleep(0.4)
    assert _psql("select source, state from workers where reg_file='70001.json'") == [("self", "ready")]


def _fs_chunk(d):
    return json.dumps(d) + "\n---END---\n"


def test_refresh_shadow_counts_agreement_and_disagreement(reg_env, client):
    reg = client.app.state.registry
    client.post("/v1/workers/register", json=REC, headers={"Authorization": "Bearer s3cret-for-tests"})
    assert _wait(lambda: _psql("select count(*) from workers where source='self'") == [(1,)])
    # refresh() awaits an asyncio.Lock bound to the APP's loop: drive it through
    # the TestClient portal (same loop), never from a fresh loop (that hangs).
    # The app's background loops also call refresh() concurrently, so assert on
    # DELTAS of the counters around each call, not absolute values.
    b = dict(reg.registry_stats)
    with patch.object(reg.ssh, "exec_remote", AsyncMock(return_value=(0, _fs_chunk(REC), ""))):
        client.portal.call(functools.partial(reg.refresh, force=True))               # shared storage == self -> agree
    a = dict(reg.registry_stats); assert a["agree"] > b["agree"]
    with patch.object(reg.ssh, "exec_remote", AsyncMock(return_value=(0, _fs_chunk(dict(REC, state="stopped")), ""))):
        client.portal.call(functools.partial(reg.refresh, force=True))               # shared storage stopped vs self ready -> disagree
    st = reg.registry_stats
    assert st["disagree"] > a["disagree"] and "70001__glm-5.2" in st["last_diff"]


def test_refresh_enforce_serves_from_db_and_survives_scrape_failure(reg_env, client):
    reg = client.app.state.registry; reg.cfg.registry_mode = "enforce"
    client.post("/v1/workers/register", json=REC, headers={"Authorization": "Bearer s3cret-for-tests"})
    assert _wait(lambda: _psql("select count(*) from workers where source='self'") == [(1,)])
    with patch.object(reg.ssh, "exec_remote", AsyncMock(return_value=(0, "", ""))):        # shared storage empty
        c1 = client.portal.call(functools.partial(reg.refresh, force=True))
    with patch.object(reg.ssh, "exec_remote", AsyncMock(return_value=(255, "", "ssh: connect failed"))):
        c2 = client.portal.call(functools.partial(reg.refresh, force=True))                 # SSH master dead
    st = reg.registry_stats
    assert "70001__glm-5.2" in c1 and c1["70001__glm-5.2"].state == "ready"                 # DB is the registry
    assert "70001__glm-5.2" in c2                                                            # and it outlives the SSH path
    assert st["fallbacks"] == 0 and st["db_errors"] == 0


def test_unregistered_legacy_workers_are_fs_only_not_disagreement(reg_env, client):
    """A worker that booted before self-registration is on shared storage but not in the
    DB: that is fs_only (a readiness gauge), never a disagreement."""
    reg = client.app.state.registry
    legacy = dict(REC, jobid="51755.PBS_SERVER", served_model_name="deepseek-v4-flash-0731", reg_file="51755.json")
    b = dict(reg.registry_stats)
    with patch.object(reg.ssh, "exec_remote", AsyncMock(return_value=(0, _fs_chunk(legacy), ""))):
        client.portal.call(functools.partial(reg.refresh, force=True))
    st = reg.registry_stats
    assert st["fs_only"] == 1 and st["disagree"] == b["disagree"] and st["agree"] > b["agree"]


def test_ready_rows_never_age_out_but_pending_ones_do(reg_env):
    """A healthy idle worker writes nothing after 'ready' — it must not vanish
    from the DB registry; a pending row with no progress must."""
    from llm_gateway.db.registry import read_self_registered
    _psql("insert into workers (reg_file, jobid, model, served_model_name, host, port, state, grp, source, heartbeat_at) values "
          "('old-ready.json','1.PBS_SERVER','m','m','h',1,'ready','g','self', now() - interval '2 hours'), "
          "('old-pending.json','2.PBS_SERVER','m','m','pending',0,'pending','g','self', now() - interval '2 hours'), "
          "('new-pending.json','3.PBS_SERVER','m','m','pending',0,'pending','g','self', now()), "
          "('old-stopped.json','4.PBS_SERVER','m','m','h',1,'stopped','g','self', now() - interval '2 hours'), "
          "('new-stopped.json','5.PBS_SERVER','m','m','h',1,'stopped','g','self', now())")
    rows = asyncio.new_event_loop().run_until_complete(read_self_registered(DSN, stale_after_seconds=900))
    # ready persists forever; fresh pending/stopped visible; stale pending/stopped gone
    assert sorted(r["reg_file"] for r in rows) == ["new-pending.json", "new-stopped.json", "old-ready.json"]


def test_enforce_is_hybrid_legacy_fs_only_workers_stay_routable(reg_env, client):
    """D12 hybrid (v0.3.21): in enforce, DB rows win for keys the DB knows, but a
    worker that only exists on shared storage (legacy launcher, never self-registered) is
    still served — and counted on hybrid_fs — instead of vanishing."""
    reg = client.app.state.registry; reg.cfg.registry_mode = "enforce"
    client.post("/v1/workers/register", json=REC, headers={"Authorization": "Bearer s3cret-for-tests"})
    assert _wait(lambda: _psql("select count(*) from workers where source='self'") == [(1,)])
    legacy = dict(REC, jobid="59192.PBS_SERVER", served_model_name="qwen3-4b", model="qwen3-4b", reg_file="59192__qwen3-4b.json", group="course-101")
    stale_db_view = dict(REC, state="stopped")            # shared storage says stopped for the self-registered one; DB (ready) must win
    with patch.object(reg.ssh, "exec_remote", AsyncMock(return_value=(0, _fs_chunk(stale_db_view) + _fs_chunk(legacy), ""))):
        c = client.portal.call(functools.partial(reg.refresh, force=True))
    assert c["70001__glm-5.2"].state == "ready", "DB row wins over the shared storage copy of the same key"
    assert "59192__qwen3-4b" in c and c["59192__qwen3-4b"].group == "course-101", "file-only worker still routable"
    assert reg.registry_stats["hybrid_fs"] == 1
    # SSH blip in enforce: DB rows + last-known file-only keys, nothing vanishes
    with patch.object(reg.ssh, "exec_remote", AsyncMock(return_value=(255, "", "ssh: connect failed"))):
        c2 = client.portal.call(functools.partial(reg.refresh, force=True))
    assert "70001__glm-5.2" in c2 and "59192__qwen3-4b" in c2


def test_the_priority_flag_survives_registration_and_the_db_read(reg_env, client):
    """v0.3.62 review (a700086): a worker launched with priority scheduling registers
    priority_scheduling; registration -> workers row (schema v5) -> the registry's DB
    read must keep it, or a Postgres-authoritative registry sends no levels."""
    from llm_gateway.db.registry import read_self_registered
    from llm_gateway.workers import WorkerRegistry
    hdrs = {"Authorization": "Bearer s3cret-for-tests"}
    flagged = dict(REC, jobid="70009.PBS_SERVER", reg_file="70009.json", priority_scheduling=True)
    plain = dict(REC, jobid="70010.PBS_SERVER", reg_file="70010.json")
    assert client.post("/v1/workers/register", json=flagged, headers=hdrs).status_code == 200
    assert client.post("/v1/workers/register", json=plain, headers=hdrs).status_code == 200
    assert _wait(lambda: _psql("select reg_file, priority_scheduling from workers where reg_file in "
                               "('70009.json','70010.json') order by 1")
                 == [("70009.json", True), ("70010.json", False)])
    rows = asyncio.run(read_self_registered(DSN))
    cache = WorkerRegistry._cache_from_rows([r for r in rows if r["reg_file"] in ("70009.json", "70010.json")])
    assert {w.reg_file: w.priority_scheduling for w in cache.values()} == {"70009.json": True, "70010.json": False}
    # a re-registration without the flag (e.g. a relaunch) clears it
    assert client.post("/v1/workers/register", json=dict(flagged, priority_scheduling=False),
                       headers=hdrs).status_code == 200
    assert _wait(lambda: _psql("select priority_scheduling from workers where reg_file='70009.json'") == [(False,)])
