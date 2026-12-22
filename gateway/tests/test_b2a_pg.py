"""Phase B (B2a) schema v10: workers.worker_key, written by the mirror from a worker's own
registration and read back by the DB registry. Loopback Postgres only (CI test-postgres)."""
import asyncio

import pytest

from test_db import DSN, _psql, _run_writer

pytestmark = pytest.mark.skipif(not DSN, reason="set LLMGW_TEST_DSN to run against Postgres")


def test_schema_v10_worker_key_round_trip():
    from llm_gateway.db import migrate
    from llm_gateway.db.registry import read_self_registered
    from llm_gateway.workers import WorkerInfo
    assert migrate(DSN) >= 10
    _psql("delete from workers where reg_file in ('92001.json', '92002.json')")

    def w(jid, keyed):
        return WorkerInfo(jobid=f"{jid}.PBS_SERVER", model="glm-5.2", served_model_name="glm-5.2", host="10.0.0.1",
                          port=30000, state="ready", started_at="", last_activity=None, idle_timeout_minutes=60,
                          group="gateway-admin", reg_file=f"{jid}.json", worker_key=keyed)
    _run_writer(lambda pg: (pg.upsert_worker(w(92001, True), source="self"),
                            pg.upsert_worker(w(92002, False), source="self")))
    rows = {r["reg_file"]: r for r in asyncio.run(read_self_registered(DSN))
            if r["reg_file"] in ("92001.json", "92002.json")}
    assert rows["92001.json"]["worker_key"] is True and rows["92002.json"]["worker_key"] is False
    # an update keeps it current (a relaunch under the same reg_file never inherits a stale flag)
    _run_writer(lambda pg: pg.upsert_worker(w(92001, False), source="self"))
    assert _psql("select worker_key from workers where reg_file = '92001.json'") == [(False,)]
    _psql("delete from workers where reg_file in ('92001.json', '92002.json')")


def test_verification_quarantine_survives_postgres_and_migration_replay():
    from llm_gateway.db import migrate
    from llm_gateway.db.registry import read_self_registered
    from llm_gateway.workers import WorkerInfo, WorkerRegistry
    from types import SimpleNamespace
    assert migrate(DSN) >= 11
    w = WorkerInfo(jobid="92991.PBS_SERVER", model="synthetic", served_model_name="synthetic", host="127.0.0.1",
                   port=31001, state="verifying", started_at="test-incarnation", last_activity=None,
                   idle_timeout_minutes=20, group="gateway-admin", reg_file="92991.json", worker_key=True)
    try:
        _run_writer(lambda pg: pg.upsert_worker(w, source="self"))
        assert migrate(DSN) >= 11  # idempotent, keeps quarantine
        rows = [r for r in asyncio.run(read_self_registered(DSN)) if r["reg_file"] == "92991.json"]
        assert len(rows) == 1 and rows[0]["state"] == "verifying" and rows[0]["worker_key"]
        reg = WorkerRegistry(cfg=SimpleNamespace(), ssh=None)
        assert reg.select_candidates({"92991": w}, "synthetic", {"gateway-admin"}) == []
    finally:
        _psql("delete from workers where reg_file = '92991.json'")
