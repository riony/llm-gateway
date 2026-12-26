"""v0.4.0 schema v7: job_identities in Postgres (first write wins) and the read the
other gateway uses to find a job's submit identity. Loopback Postgres only (CI job
test-postgres; refuses to run against anything else, like test_db.py)."""
import asyncio

import pytest

from test_db import DSN, _psql

pytestmark = pytest.mark.skipif(not DSN, reason="set LLMGW_TEST_DSN to run against Postgres")


def test_postgres_schema_v7_job_identities(tmp_path):
    from llm_gateway.db import migrate
    from llm_gateway.db.identity import read_job_identity
    assert migrate(DSN) >= 7
    _psql("delete from job_identities where jobid_short = '99001'")
    _psql("insert into job_identities (jobid_short, grp, account, key_id, claim_id, gateway_id) "
          "values ('99001','pilot-v040','cluster-support','k1','c1','gateway-a')")
    _psql("insert into job_identities (jobid_short, grp, account, key_id, claim_id, gateway_id) "
          "values ('99001','x','y','k2','c2','z') on conflict (jobid_short) do nothing")
    row = asyncio.run(read_job_identity(DSN, "99001"))
    assert (row["grp"], row["account"], row["key_id"], row["claim_id"]) == ("pilot-v040", "cluster-support", "k1", "c1")
    assert asyncio.run(read_job_identity(DSN, "99002")) is None


def test_backfill_repair_pass_against_postgres(tmp_path):
    """v0.4.2 (review of b976b16): the repair pass runs against real Postgres -- typed
    parameters, NULL timing fields included; first run repairs the row, second repairs none."""
    import io
    from llm_gateway.db import migrate
    from llm_gateway.db.backfill import backfill, HOST
    from llm_gateway.usage import UsageDB
    assert migrate(DSN) >= 8
    db = UsageDB(tmp_path / "usage.db")
    db.record(user="u", group="g", token_prefix="fixture", model="m", prompt_tokens=1, completion_tokens=2, cached_tokens=0,
              latency_ms=10, status=200, request_id="req_fixture", usage_quality="reported", stream=True,
              finish_reason="stop", error_class="ok", timings={"closed": 10})           # most t_* columns NULL
    (tmp_path / "tokens.json").write_text('{"tokens":[]}')
    _psql("delete from usage where src_gateway = %s", (HOST,))
    _psql("insert into usage (ts, username, grp, token_prefix, model, status, src_gateway, src_id) "
          "values (1, 'u', 'g', 'fixture', 'm', 200, %s, 1)", (HOST,))                   # contiguous, no metadata
    first = backfill(DSN, db.path, tmp_path / "tokens.json", out=io.StringIO())
    assert first["usage_scanned"] == 0 and first["usage_repaired"] == 1
    row = _psql("select request_id, usage_quality, stream, finish_reason, t_closed_ms, t_first_output_ms, prompt_tokens "
                "from usage where src_gateway = %s and src_id = 1", (HOST,))[0]
    assert row == ("req_fixture", "reported", True, "stop", 10, None, 0)                 # counts untouched
    second = backfill(DSN, db.path, tmp_path / "tokens.json", out=io.StringIO())
    assert second["usage_repaired"] == 0
    _psql("delete from usage where src_gateway = %s", (HOST,))
