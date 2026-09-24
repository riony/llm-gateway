"""v0.3.45: authentication fails closed, and token-store mutations are safe across processes.

Review 2026-09-17 findings 1 and 2, reproduced on v0.3.44 with synthetic files:
  1. revoking the LAST active token, or a tokens file that failed to parse at startup,
     made every request anonymous (inference included);
  2. an overlapping `gateway-admin` issue in another process wrote back a stale list
     and un-revoked a token.
All files live in pytest tmp dirs; no gateway token store is touched."""
import json
import logging
import os
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from llm_gateway.auth import verify_request_ctx
from llm_gateway.tokens import TokenStore

GATEWAY_DIR = str(Path(__file__).resolve().parents[1])


def _req(token=None):
    headers = [(b"authorization", f"Bearer {token}".encode())] if token else []
    return Request({"type": "http", "headers": headers})


def _cfg(store=None, dev=(), allow_anonymous=False):
    return SimpleNamespace(token_store=store, bearer_tokens=list(dev), default_group="gateway-admin",
                           allow_anonymous=allow_anonymous)


def _status(fn):
    try:
        fn()
    except HTTPException as e:
        return e.status_code
    return 200


# ---------------------------------------------------------------- finding 1: fail closed
def test_revoking_the_last_token_denies_instead_of_opening(tmp_path):
    store = TokenStore(tmp_path / "tokens.json")
    tok, rec = store.issue("u")
    cfg = _cfg(store)
    assert verify_request_ctx(_req(tok), cfg).user == "u"
    store.revoke(prefix=rec.prefix)
    assert store.empty()
    assert _status(lambda: verify_request_ctx(_req(), cfg)) == 401
    assert _status(lambda: verify_request_ctx(_req(tok), cfg)) == 401


def test_brand_new_empty_store_denies(tmp_path):
    cfg = _cfg(TokenStore(tmp_path / "tokens.json"))
    assert _status(lambda: verify_request_ctx(_req(), cfg)) == 401
    assert _status(lambda: verify_request_ctx(_req("lgw_" + "x" * 32), cfg)) == 401


def test_corrupt_file_at_startup_is_503_for_tokens_and_logged_once(tmp_path, caplog):
    p = tmp_path / "tokens.json"
    p.write_text("not valid JSON")
    with caplog.at_level(logging.ERROR, logger="llm_gateway.tokens"):
        store = TokenStore(p)
        cfg = _cfg(store)
        assert store.available() is False
        for _ in range(5):
            assert _status(lambda: verify_request_ctx(_req("lgw_" + "a" * 32), cfg)) == 503
        assert _status(lambda: verify_request_ctx(_req(), cfg)) == 401
    assert sum("unreadable" in r.getMessage() for r in caplog.records) == 1
    assert p.read_text() == "not valid JSON"                          # never overwritten


@pytest.mark.parametrize("body", ['{"tokens": [{"hash": "x"}]}', '["a list"]', '{"tokens": "nope"}'])
def test_wrong_shape_files_are_unreadable_not_empty(tmp_path, body):
    p = tmp_path / "tokens.json"
    p.write_text(body)
    store = TokenStore(p)
    assert store.available() is False
    assert _status(lambda: verify_request_ctx(_req("lgw_" + "b" * 32), _cfg(store))) == 503


def test_corrupt_update_keeps_last_good_list_and_refuses_mutations(tmp_path):
    p = tmp_path / "tokens.json"
    store = TokenStore(p)
    tok, rec = store.issue("u")
    good = p.read_text()
    p.write_text('{"tokens": [')                                      # half-written by hand
    cfg = _cfg(store)
    assert verify_request_ctx(_req(tok), cfg).user == "u"             # last good list serves
    with pytest.raises(RuntimeError, match="unreadable"):
        store.issue("v")
    with pytest.raises(RuntimeError, match="unreadable"):
        store.revoke(prefix=rec.prefix)
    assert p.read_text() == '{"tokens": ['
    p.write_text(good)                                                # restored
    store.issue("v")
    assert len(json.loads(p.read_text())["tokens"]) == 2


def test_deleted_file_keeps_last_good_list_and_refuses_mutations(tmp_path):
    p = tmp_path / "tokens.json"
    store = TokenStore(p)
    tok, _ = store.issue("u")
    p.unlink()
    assert verify_request_ctx(_req(tok), _cfg(store)).user == "u"
    with pytest.raises(RuntimeError, match="missing"):
        store.issue("v")
    assert not p.exists()


def test_no_credentials_configured_is_401_unless_explicitly_open():
    assert _status(lambda: verify_request_ctx(_req(), _cfg())) == 401
    ctx = verify_request_ctx(_req(), _cfg(allow_anonymous=True))
    assert ctx.role == "anonymous"


def test_allow_anonymous_never_applies_when_credentials_exist(tmp_path):
    store = TokenStore(tmp_path / "tokens.json")                      # configured but empty
    assert _status(lambda: verify_request_ctx(_req(), _cfg(store, allow_anonymous=True))) == 401
    assert _status(lambda: verify_request_ctx(_req(), _cfg(dev=["devtok"], allow_anonymous=True))) == 401
    assert verify_request_ctx(_req("devtok"), _cfg(dev=["devtok"])).role == "dev"
    assert _status(lambda: verify_request_ctx(_req("other"), _cfg(dev=["devtok"]))) == 401


def test_dev_token_still_works_while_store_unreadable(tmp_path):
    p = tmp_path / "tokens.json"
    p.write_text("{")
    cfg = _cfg(TokenStore(p), dev=["devtok"])
    assert verify_request_ctx(_req("devtok"), cfg).role == "dev"
    assert _status(lambda: verify_request_ctx(_req("lgw_" + "c" * 32), cfg)) == 503


def test_config_parses_allow_anonymous():
    from llm_gateway.config import GatewayConfig, _apply
    cfg = GatewayConfig()
    assert cfg.allow_anonymous is False
    _apply(cfg, {"auth": {"allow_anonymous": True}})
    assert cfg.allow_anonymous is True


from test_rbac import test_env, client, hdr  # noqa: E402,F401


def test_http_inference_and_models_denied_once_every_token_is_revoked(client, test_env):
    store = test_env["cfg"].token_store
    tok = test_env["tokens"]["member"]
    assert client.get("/v1/models", headers=hdr(tok)).status_code == 200
    for r in store.list_all():
        store.revoke(prefix=r.prefix)
    assert client.get("/v1/models").status_code == 401
    assert client.get("/v1/models", headers=hdr(tok)).status_code == 401
    assert client.post("/v1/chat/completions", json={"model": "glm-5.2", "messages": []}).status_code == 401


# ---------------------------------------------------------------- finding 2: cross-process
def _child(code: str, *args: str) -> subprocess.Popen:
    env = dict(os.environ, PYTHONPATH=GATEWAY_DIR + os.pathsep + os.environ.get("PYTHONPATH", ""))
    return subprocess.Popen([sys.executable, "-c", textwrap.dedent(code), *args], env=env,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)


def test_mutation_waits_for_another_process_holding_the_store_lock(tmp_path):
    p = tmp_path / "tokens.json"
    store = TokenStore(p)
    tok, rec = store.issue("u")
    holder = _child("""
        import fcntl, os, sys
        fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX)
        print("locked", flush=True)
        sys.stdin.readline()
    """, str(store.lock_path))
    try:
        assert holder.stdout.readline().strip() == "locked"
        done = threading.Event()
        t = threading.Thread(target=lambda: (store.revoke(prefix=rec.prefix), done.set()), daemon=True)
        t.start()
        time.sleep(0.4)
        assert not done.is_set(), "revoke must wait while another process holds the store lock"
        holder.stdin.write("\n")
        holder.stdin.flush()
        assert done.wait(5)
    finally:
        holder.kill()
        holder.wait()
    assert store.verify(tok) is None


def test_concurrent_cli_issue_never_resurrects_a_revocation(tmp_path):
    """The reviewer's scenario, with real processes: one keeps issuing while the other
    revokes. Every revocation must survive and every issued token must be present."""
    p = tmp_path / "tokens.json"
    seed = TokenStore(p)
    victims = [seed.issue(f"victim{i}")[1].prefix for i in range(10)]
    issuer = _child("""
        import sys
        from llm_gateway.tokens import TokenStore
        s = TokenStore(sys.argv[1])
        for i in range(60):
            s.issue(f"cli{i}")
        print("ok", flush=True)
    """, str(p))
    revoker = _child("""
        import sys, json
        from llm_gateway.tokens import TokenStore
        s = TokenStore(sys.argv[1])
        for prefix in json.loads(sys.argv[2]):
            s.revoke(prefix=prefix)
            s.issue("gw-" + prefix)
        print("ok", flush=True)
    """, str(p), json.dumps(victims))
    assert issuer.stdout.readline().strip() == "ok"
    assert revoker.stdout.readline().strip() == "ok"
    issuer.wait(30)
    revoker.wait(30)
    final = {r["prefix"]: r for r in json.loads(p.read_text())["tokens"]}
    assert all(final[v]["revoked_at"] for v in victims), "a revocation was lost"
    users = sorted(r["user"] for r in final.values())
    assert len(users) == 10 + 60 + 10
    assert [f for f in os.listdir(tmp_path) if f.endswith(".tmp")] == []


def test_writes_leave_no_temp_files_and_keep_0600(tmp_path):
    p = tmp_path / "tokens.json"
    store = TokenStore(p)
    for i in range(5):
        store.issue(f"u{i}")
    assert [f for f in os.listdir(tmp_path) if f.endswith(".tmp")] == []
    assert oct(p.stat().st_mode & 0o777) == "0o600"
