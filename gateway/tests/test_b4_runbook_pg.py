"""B4 runbook tooling against a throwaway loopback Postgres (CI job test-postgres): the audit
search finds everything recorded about an account, a token prefix or a request id -- account
changes, slot events (by the slot's id or the gateway request id), ledger rows and priority
estimates -- and nothing about anyone else. Read-only; no token, hash or content appears."""
import asyncio
import subprocess
import sys

import pytest

from test_db import DSN, _psql

pytestmark = pytest.mark.skipif(not DSN, reason="set LLMGW_TEST_DSN to run against Postgres")

A = "11111111-1111-1111-1111-111111111111"
B = "22222222-2222-2222-2222-222222222222"
M = "glm-5.3"


def _run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


@pytest.fixture(autouse=True)
def seeded():
    from llm_gateway.db import migrate
    from llm_gateway.db import slots as S
    from llm_gateway.db import scheme as store
    assert migrate(DSN) >= 13
    _psql("truncate scheme_slot_events, scheme_slots, scheme_tokens, scheme_audit, scheme_accounts cascade")
    _psql("delete from usage where request_id like %s", ("req_audit%",))
    _psql("delete from priority_estimates where request_id like %s or src_gateway = 'slot'", ("req_audit%",))
    for acct, name in ((A, "alice"), (B, "bob")):
        _psql("insert into scheme_accounts (account_id, username) values (%s, %s)", (acct, name))
        _psql("insert into scheme_tokens (hash, prefix, account_id, expires_at) values (%s, %s, %s, now() + interval '1 day')",
              (f"hash-{name}", f"lgu_{name}0000", acct))
    _run(store.set_suspension(DSN, A, "administrative", "audit test", actor="admin:op"))
    _run(store.revoke_token(DSN, actor="admin:op", reason="audit test", account_id=A))
    _run(store.revoke_token(DSN, actor="admin:op", reason="other account", account_id=B))
    for acct, ref in ((A, "req_audit_a"), (B, "req_audit_b")):
        gen = _run(S.acquire(DSN, acct, M, request_id="f" * 32 if acct == A else "e" * 32, holder="gw-a",
                             route="v1/chat/completions",
                             charge={"grp": "scheme-users", "request_ref": ref, "est_prompt_tokens": 10,
                                     "est_max_tokens": None, "est_tokens": 20010}))
        assert _run(S.mark_dispatched(DSN, acct, M, gen, "gw-a", "91000"))
        assert _run(S.mark_uncertain(DSN, acct, M, gen, "gw-a", "holder_lost"))
        assert _run(S.release_with_evidence(DSN, acct, M, gen, "job 91000 ended", "gw-b"))
        _psql("insert into usage (ts, username, grp, token_prefix, model, status, request_id, usage_quality, "
              "src_gateway, src_id) values (extract(epoch from now())::bigint, %s, 'scheme-users', %s, %s, 499, %s, "
              "'unreported', 'gw-a', %s)", (acct, f"lgu_{'alice' if acct == A else 'bob'}0000", M, ref,
                                           880001 if acct == A else 880002))


def _search(**kw):
    from llm_gateway.db import scheme as store
    return _run(store.audit_search(DSN, **kw))


def test_by_account_every_source_and_only_that_account():
    rows = _search(account_id=A)
    assert {r[1] for r in rows} == {"account", "slot", "usage", "priority"}
    assert all(B not in str(r) and "bob" not in str(r) for r in rows)
    assert [r[0] for r in rows] == sorted(r[0] for r in rows)
    assert any(r[1] == "slot" and r[2] == "auto_released" and r[3]["charged_tokens"] == 20010 for r in rows)


def test_by_token_prefix():
    rows = _search(prefix="lgu_alice0000")
    assert {r[1] for r in rows} == {"account", "usage"} and all("bob" not in str(r) for r in rows)


def test_by_the_request_id_a_user_reports():
    rows = _search(request_id="req_audit_a")
    assert {r[1] for r in rows} == {"slot", "usage", "priority"}
    assert all(B not in str(r) for r in rows)
    assert {r[2] for r in rows if r[1] == "slot"} == {"uncertain", "auto_released"}
    assert _search(request_id="f" * 32) and all(r[1] == "slot" for r in _search(request_id="f" * 32))


def test_the_search_writes_nothing_and_needs_a_key():
    before = _psql("select count(*) from scheme_audit")[0][0]
    _search(account_id=A)
    assert _psql("select count(*) from scheme_audit")[0][0] == before
    with pytest.raises(ValueError):
        _search()


def test_the_cli_prints_no_token_material(tmp_path):
    out = subprocess.run([sys.executable, "-m", "llm_gateway.admin", "scheme", "--dsn", DSN, "audit",
                          "--account", "alice"], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert "auto_released" in out.stdout and "hash-alice" not in out.stdout and "record(s)" in out.stdout


def test_a_limit_keeps_the_newest_records_across_sources():
    """Review of 1a4c668, finding 3: every source was read oldest first, so a limit hid the
    latest events."""
    for i in range(3):
        _psql("insert into scheme_audit (ts, action, actor, account_id, token_prefix, detail) values "
              "(now() + make_interval(secs => %s), %s, 'review', %s, 'lgu_alice0000', '{}'::jsonb)",
              (60 + i, f"later_{i}", A))
    rows = _search(account_id=A, limit=2)
    assert [r[2] for r in rows] == ["later_1", "later_2"]               # newest two, oldest first
    rows = _search(prefix="lgu_alice0000", limit=2)
    assert [r[2] for r in rows] == ["later_1", "later_2"]
    everything = _search(account_id=A)
    assert [r[0] for r in everything] == sorted(r[0] for r in everything)
    assert everything[-1][2] == "later_2" and len(everything) > 3
