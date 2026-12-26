"""Phase B slice B1: the free scheme, without a database (the internal user-platform plan).

  SETTINGS   [scheme] absent / invalid / enabled without a cluster = disabled
  CACHE      lgu_ verification from memory; revocation, expiry, suspension, closure;
             FAILS CLOSED past the maximum disconnected lifetime and before the first
             refresh; a missing or bootable scheme group refuses scheme tokens
  AUTH       an lgu_ token never reaches tokens.json and a legacy token never reaches the
             scheme cache; scheme disabled = 401, enabled but not running = 503
  PROBE      the cluster helper: eligibility outcomes from adquery/getent replies (an
             outage is 'unknown', never 'ineligible'); proof-file spoofing (symlink, hard
             link, wrong mode, gateway-owned, foreign directory); forced-command pinning
  ENROLMENT  wrong owner, invalid proof, not found, cluster down, ineligible, unknown,
             and the success path's arguments to the store
  PORTAL     404 while disabled; x-portal / CSRF; enumeration-safe challenge replies;
             token shown once with an L2 session; step-up for revoke
"""
import asyncio
import hashlib
import importlib.machinery
import importlib.util
import json
import os
import stat
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from llm_gateway import enrolment as enr
from llm_gateway import scheme as sch
from llm_gateway.db import scheme as store
from test_rbac import client, hdr, test_env  # noqa: F401 (fixtures)

PROBE = Path(__file__).resolve().parents[2] / "scripts" / "cluster" / "llmgw-scheme-probe"
GUID = "6f1c2a3b-4d5e-4f60-8a71-92b3c4d5e6f7"
AUP = {"version": "v1", "sha256": hashlib.sha256(b"policy text").hexdigest(), "body": "policy text"}


def _run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


def _settings(**kw):
    raw = {"enabled": True, "clusters": {"cluster1": {"via": "admin", "drop_dir": "/scratch/x/llmgw-enrol",
                                                  "probe": "/home/x/llmgw-scheme-probe"}}}
    raw.update(kw)
    return sch.parse_settings(raw)


# ------------------------------------------------------------------ settings
def test_settings_default_disabled_and_invalid_is_disabled():
    assert sch.parse_settings(None).enabled is False
    assert sch.parse_settings({}).enabled is False
    assert sch.parse_settings({"enabled": "yes"}).enabled is False             # only a real true
    assert sch.parse_settings({"enabled": True}).enabled is False              # no cluster -> off
    assert sch.parse_settings({"enabled": True, "token_days": "x",
                               "clusters": {"cluster1": {"via": "admin", "drop_dir": "/d", "probe": "/p"}}}).enabled is False
    s = _settings()
    assert s.enabled and s.group == "scheme-users" and s.token_days == 180 and s.max_disconnected_seconds == 900
    assert s.cluster("cluster1").via == "admin" and s.cluster("cluster1").issuer == "staff.main.example.edu"


def test_settings_cluster_validation():
    s = sch.parse_settings({"enabled": True, "clusters": {
        "cluster1": {"via": "admin", "drop_dir": "relative/path", "probe": "/p"},         # not absolute
        "wf": {"via": "ssh", "drop_dir": "/scratch/llmgw-enrol"},                     # no host/user/key
        "Bad Name": {"via": "admin", "drop_dir": "/d", "probe": "/p"},
        "ok": {"via": "ssh", "drop_dir": "/scratch/llmgw-enrol", "host": "h", "user": "u", "key": "~/k"}}})
    assert [c.name for c in s.clusters] == ["ok"] and s.enabled


def test_token_format():
    t = sch.new_token()
    assert t.startswith("lgu_") and len(t) == 36 and sch.is_scheme_token(t)
    assert sch.token_prefix(t) == t[:12] and len(sch.token_hash(t)) == 64
    assert not sch.is_scheme_token("lgw_abc") and not sch.is_scheme_token("")
    assert sch.norm_username(" Svc-Llmgw ") == "svc-llmgw"
    for bad in ("", "a b", "../x", "x" * 70, "-x", "a;b"):
        with pytest.raises(ValueError):
            sch.norm_username(bad)


# ------------------------------------------------------------------ cache
class FakeReader:
    def __init__(self):
        self.rev, self.rows, self.fail, self.loads, self.touched = 1, [], False, 0, []

    async def read_revision(self, dsn):
        if self.fail:
            raise store.SchemeStoreError("connection refused")
        return self.rev

    async def load_active_tokens(self, dsn):
        self.loads += 1
        return list(self.rows)

    async def load_snapshot(self, dsn):
        self.loads += 1
        return self.rev, list(self.rows)

    async def touch_tokens(self, dsn, used):
        self.touched += used


def _row(token, account="11111111-1111-1111-1111-111111111111", username="alice", expires=None, **susp):
    return {"hash": sch.token_hash(token), "prefix": sch.token_prefix(token), "account_id": account,
            "username": username, "expires_at": expires if expires is not None else time.time() + 86400,
            "susp_eligibility": susp.get("eligibility"), "susp_administrative": susp.get("administrative"),
            "susp_aup": susp.get("aup"), "closed_at": susp.get("closed")}


def _cfg(models=()):
    return SimpleNamespace(groups={"scheme-users": SimpleNamespace(models=tuple(models))}, default_group="gateway-admin")


@pytest.fixture
def clocked():
    t = {"mono": 1000.0}
    cache = sch.SchemeCache(_settings(), "postgresql://unused", clock=lambda: t["mono"])
    return cache, FakeReader(), t


def test_cache_fails_closed_before_first_refresh(clocked):
    cache, _r, _t = clocked
    with pytest.raises(HTTPException) as e:
        cache.verify(sch.new_token(), _cfg())
    assert e.value.status_code == 503


def test_cache_verifies_and_carries_the_account(clocked):
    cache, r, _t = clocked
    tok = sch.new_token()
    r.rows = [_row(tok)]
    _run(cache.refresh(reader=r))
    ctx = cache.verify(tok, _cfg())
    assert ctx.scheme and ctx.user == ctx.account_id == "11111111-1111-1111-1111-111111111111"
    assert ctx.group == "scheme-users" and ctx.role == "member" and ctx.display_name == "alice"
    assert not ctx.is_superadmin and not ctx.is_owner_level
    with pytest.raises(HTTPException) as e:
        cache.verify(sch.new_token(), _cfg())
    assert e.value.status_code == 401
    _run(cache.refresh(reader=r))
    assert r.touched and r.touched[0][0] == sch.token_hash(tok)        # last-used, by hash


@pytest.mark.parametrize("kw,code", [({"expires": 1.0}, 401), ({"closed": "2026-10-18"}, 403),
                                     ({"administrative": "abuse"}, 403), ({"eligibility": "gone"}, 403),
                                     ({"aup": "v2 not accepted"}, 403)])
def test_cache_refuses_expired_closed_suspended(clocked, kw, code):
    cache, r, _t = clocked
    tok = sch.new_token()
    r.rows = [_row(tok, **kw)]
    _run(cache.refresh(reader=r))
    with pytest.raises(HTTPException) as e:
        cache.verify(tok, _cfg())
    assert e.value.status_code == code


def test_cache_revocation_applies_at_next_refresh(clocked):
    cache, r, _t = clocked
    tok = sch.new_token()
    r.rows = [_row(tok)]
    _run(cache.refresh(reader=r))
    cache.verify(tok, _cfg())
    r.rows, r.rev = [], 2                                   # revoked in the store
    _run(cache.refresh(reader=r))
    with pytest.raises(HTTPException) as e:
        cache.verify(tok, _cfg())
    assert e.value.status_code == 401


def test_cache_reloads_only_on_revision_change_or_each_minute(clocked):
    cache, r, t = clocked
    _run(cache.refresh(reader=r))
    _run(cache.refresh(reader=r))
    assert r.loads == 1
    t["mono"] += 61
    _run(cache.refresh(reader=r))
    assert r.loads == 2
    r.rev = 7
    _run(cache.refresh(reader=r))
    assert r.loads == 3 and cache.revision == 7


def test_cache_stale_past_max_disconnected_fails_closed(clocked):
    cache, r, t = clocked
    tok = sch.new_token()
    r.rows = [_row(tok)]
    _run(cache.refresh(reader=r))
    r.fail = True
    t["mono"] += 899
    _run(cache.refresh(reader=r))                           # fails; last good view kept
    assert cache.last_error and cache.verify(tok, _cfg()).scheme
    t["mono"] += 2                                          # 901 s since the last good refresh
    with pytest.raises(HTTPException) as e:
        cache.verify(tok, _cfg())
    assert e.value.status_code == 503
    r.fail = False
    _run(cache.refresh(reader=r))
    assert cache.verify(tok, _cfg()).scheme and cache.last_error is None


class SlowReader(FakeReader):
    """A reader whose snapshot can be held back, to finish refreshes out of order."""

    def __init__(self):
        super().__init__()
        self.gate = None

    async def load_snapshot(self, dsn):
        rev, rows = self.rev, list(self.rows)        # the state when the read started
        if self.gate is not None:
            gate, self.gate = self.gate, None
            await gate.wait()
        self.loads += 1
        return rev, rows


def test_refreshes_are_serialised_and_never_go_back_in_time():
    """Review of 7f2d5a1, finding 1: refresh A reads revision 1 (token valid) and stalls;
    the token is revoked (revision 2) and refresh B starts. B waits for A, and the cache
    ends at revision 2 with the token refused."""
    async def go():
        cache = sch.SchemeCache(_settings(), "postgresql://unused")
        r = SlowReader()
        tok = sch.new_token()
        r.rows, r.rev = [_row(tok)], 1
        gate_a = asyncio.Event()
        r.gate = gate_a
        a = asyncio.create_task(cache.refresh(reader=r))
        await asyncio.sleep(0.01)
        r.rows, r.rev = [], 2
        b = asyncio.create_task(cache.refresh(reader=r))
        await asyncio.sleep(0.01)
        assert not a.done() and not b.done()          # B queued behind A
        gate_a.set()
        await asyncio.gather(a, b)
        return cache, tok
    cache, tok = _run(go())
    assert cache.revision == 2
    with pytest.raises(HTTPException) as e:
        cache.verify(tok, _cfg())
    assert e.value.status_code == 401


def test_an_older_snapshot_is_never_applied(clocked):
    cache, r, t = clocked
    tok = sch.new_token()
    r.rows, r.rev = [], 5
    _run(cache.refresh(reader=r))
    good_at = cache.last_ok
    r.rows, r.rev = [_row(tok)], 4                    # a restore, or a lagging replica
    t["mono"] += 61
    _run(cache.refresh(reader=r))
    assert cache.revision == 5 and "backwards" in cache.last_error and cache.last_ok == good_at
    with pytest.raises(HTTPException) as e:
        cache.verify(tok, _cfg())
    assert e.value.status_code == 401
    t["mono"] += 900                                  # never refreshed since: fails closed
    with pytest.raises(HTTPException) as e:
        cache.verify(tok, _cfg())
    assert e.value.status_code == 503


def test_cache_refuses_when_group_missing_or_bootable(clocked):
    cache, r, _t = clocked
    tok = sch.new_token()
    r.rows = [_row(tok)]
    _run(cache.refresh(reader=r))
    for cfg in (SimpleNamespace(groups={}, default_group="gateway-admin"), _cfg(models=("glm-5.3",))):
        with pytest.raises(HTTPException) as e:
            cache.verify(tok, cfg)
        assert e.value.status_code == 503


# ------------------------------------------------------------------ auth routing
def _req(token, app=None, header="authorization"):
    val = f"Bearer {token}" if header == "authorization" else token
    scope = {"type": "http", "headers": [(header.encode(), val.encode())], "method": "GET", "path": "/v1/models"}
    if app is not None:
        scope["app"] = app
    return Request(scope)


def test_auth_scheme_disabled_is_401_and_never_reaches_tokens_json(test_env, monkeypatch):
    from llm_gateway.auth import verify_request_ctx
    cfg = test_env["cfg"]
    calls = []
    monkeypatch.setattr(cfg.token_store, "verify", lambda t: calls.append(t))
    for header in ("authorization", "x-api-key"):
        with pytest.raises(HTTPException) as e:
            verify_request_ctx(_req(sch.new_token(), header=header), cfg)
        assert e.value.status_code == 401
    assert calls == []


def test_auth_scheme_enabled_without_cache_is_503(test_env):
    from llm_gateway.auth import verify_request_ctx
    cfg = test_env["cfg"]
    cfg.scheme = _settings()
    app = SimpleNamespace(state=SimpleNamespace(scheme_cache=None))
    with pytest.raises(HTTPException) as e:
        verify_request_ctx(_req(sch.new_token(), app), cfg)
    assert e.value.status_code == 503


def test_auth_lgu_token_never_falls_back_to_legacy_store(test_env, monkeypatch):
    """Even a legacy record whose plaintext happened to start with lgu_ is not consulted:
    the prefix routes, and a scheme refusal is final."""
    from llm_gateway.auth import verify_request_ctx
    cfg = test_env["cfg"]
    cfg.scheme = _settings()
    cache = sch.SchemeCache(cfg.scheme, "postgresql://unused")
    _run(cache.refresh(reader=FakeReader()))                # fresh, empty
    app = SimpleNamespace(state=SimpleNamespace(scheme_cache=cache))
    calls = []
    monkeypatch.setattr(cfg.token_store, "verify", lambda t: calls.append(t) or SimpleNamespace(
        user="x", group="gateway-admin", role="owner", prefix="lgu_", label="", allowed_models=[]))
    with pytest.raises(HTTPException) as e:
        verify_request_ctx(_req(sch.new_token(), app), cfg)
    assert e.value.status_code in (401, 503) and calls == []


def test_auth_legacy_token_never_reaches_scheme_cache(test_env):
    from llm_gateway.auth import verify_request_ctx
    cfg = test_env["cfg"]
    cfg.scheme = _settings()

    class Boom:
        def verify(self, *a):
            raise AssertionError("legacy token reached the scheme cache")
    app = SimpleNamespace(state=SimpleNamespace(scheme_cache=Boom()))
    ctx = verify_request_ctx(_req(test_env["tokens"]["member"], app), cfg)
    assert (ctx.user, ctx.group, ctx.role, ctx.scheme) == ("student1", "cs101", "member", False)
    with pytest.raises(HTTPException) as e:
        verify_request_ctx(_req("lgw_not_a_real_token", app), cfg)
    assert e.value.status_code == 401


# ------------------------------------------------------------------ cluster probe
@pytest.fixture
def probe():
    loader = importlib.machinery.SourceFileLoader("llmgw_scheme_probe", str(PROBE))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    m = importlib.util.module_from_spec(spec)
    loader.exec_module(m)
    return m


def _ad(disabled="false", locked="false", zone="true", guid=GUID):
    return (0, f"sid:S-1-5-21-1-2-3-100\nguid:{guid}\npasswordExpired:false\naccountLocked:{locked}\n"
               f"accountDisabled:{disabled}\nzoneEnabled:{zone}\n", "")


def _fake_run(probe, table):
    import pwd
    me = pwd.getpwuid(os.geteuid()).pw_name.lower()
    table.setdefault(("getent", me), (0, f"{me}:x:{os.geteuid()}:1::/h:/bin/bash\n", ""))
    table.setdefault(("adquery", me), _ad())

    def run(argv):
        tool = "getent" if argv[0].endswith("getent") else "adquery"
        return table[(tool, argv[-1])]
    probe._run = run


@pytest.mark.parametrize("getent,ad,outcome,detail", [
    ((0, "alice:x:5001:1::/h:/bin/bash\n", ""), _ad(), "eligible", ""),
    ((2, "", ""), (0, "Error: No such user alice\n", ""), "ineligible", "no such directory account"),
    ((2, "", ""), (35, "", "Error: No such user alice\n"), "ineligible", "no such directory account"),
    ((2, "", ""), _ad(), "ineligible", "not provisioned on this cluster"),
    ((0, "alice:x:5001:1::/h:/bin/bash\n", ""), _ad(disabled="true"), "ineligible", "account disabled"),
    ((0, "alice:x:5001:1::/h:/bin/bash\n", ""), _ad(locked="true"), "ineligible", "account locked"),
    ((0, "alice:x:5001:1::/h:/bin/bash\n", ""), _ad(zone="false"), "ineligible", "not enabled in this cluster's zone"),
    ((None, "", "timeout"), _ad(), "unknown", None),
    ((0, "alice:x:5001:1::/h:/bin/bash\n", ""), (None, "", "timeout"), "unknown", None),
    ((0, "alice:x:5001:1::/h:/bin/bash\n", ""), (0, "accountDisabled:false\n", ""), "unknown", None),
    ((0, "alice:x:5001:1::/h:/bin/bash\n", ""), _ad(zone="maybe"), "unknown", None),
    ((1, "", "nss down"), _ad(), "unknown", None),
])
def test_probe_eligibility_outcomes(probe, getent, ad, outcome, detail):
    _fake_run(probe, {("getent", "alice"): getent, ("adquery", "alice"): ad})
    out = probe.eligibility("Alice")
    assert out["outcome"] == outcome and out["name"] == "alice"
    if detail is not None:
        assert out["detail"] == detail
    if outcome == "eligible":
        assert out["guid"] == GUID and out["uid"] == 5001 and out["sid"].startswith("S-1-5-21-")


def test_probe_control_lookup_failure_is_unknown_never_ineligible(probe):
    import pwd
    me = pwd.getpwuid(os.geteuid()).pw_name.lower()
    _fake_run(probe, {("getent", me): (2, "", ""), ("getent", "alice"): (2, "", ""),
                      ("adquery", "alice"): (0, "Error: No such user alice\n", "")})
    assert probe.eligibility("alice")["outcome"] == "unknown"   # the directory may simply be down


def test_probe_refuses_bad_names(probe):
    for bad in ("a b", "-rf", "x;y", "", "../etc"):
        with pytest.raises(probe.Refused):
            probe.eligibility(bad)


@pytest.fixture
def drop(tmp_path):
    d = tmp_path / "llmgw-enrol"
    d.mkdir()
    os.chmod(d, 0o1733)
    return d


CODE = "abcdefghijklmnopqrst"


def test_probe_enrol_check_not_found_and_gateway_owned(probe, drop):
    assert probe.enrol_check(str(drop), CODE) == {"found": False}
    f = drop / CODE
    f.touch()
    os.chmod(f, 0o600)
    out = probe.enrol_check(str(drop), CODE)
    assert out == {"found": True, "ok": False, "problem": "created by the gateway account", "removed": True}
    assert not f.exists()                                            # consumed either way


@pytest.mark.parametrize("make,problem", [
    (lambda d, tmp: os.symlink(tmp / "target", d / CODE), "not a regular file"),
    (lambda d, tmp: (tmp.joinpath("orig").touch(), os.chmod(tmp / "orig", 0o600), os.link(tmp / "orig", d / CODE)),
     "more than one link"),
    (lambda d, tmp: (d.joinpath(CODE).touch(), os.chmod(d / CODE, 0o644)), "mode is not 0600"),
    (lambda d, tmp: os.mkdir(d / CODE), "not a regular file"),
])
def test_probe_enrol_check_spoofing(probe, drop, tmp_path, make, problem):
    (tmp_path / "target").write_text("x")
    make(drop, tmp_path)
    out = probe.enrol_check(str(drop), CODE)
    assert out["found"] and not out["ok"] and out["problem"] == problem


def test_probe_enrol_check_valid_file_reports_owner_and_eligibility(probe, drop, monkeypatch):
    f = drop / CODE
    f.touch()
    os.chmod(f, 0o600)
    real = probe._lstat_at

    def as_alice(dfd, name):
        st = real(dfd, name)
        t = list(st[:10])
        t[stat.ST_UID] = 5001
        return os.stat_result(t)
    monkeypatch.setattr(probe, "_lstat_at", as_alice)
    monkeypatch.setattr(probe, "pwd", SimpleNamespace(getpwuid=lambda uid: SimpleNamespace(pw_name="Alice")))
    monkeypatch.setattr(probe, "eligibility", lambda n: {"name": n, "outcome": "eligible", "uid": 5001, "guid": GUID})
    out = probe.enrol_check(str(drop), CODE)
    assert out["ok"] and out["owner"] == "alice" and out["uid"] == 5001
    assert out["eligibility"]["outcome"] == "eligible" and not f.exists()
    monkeypatch.setattr(probe, "eligibility", lambda n: {"name": n, "outcome": "eligible", "uid": 7777})
    f.touch()
    os.chmod(f, 0o600)
    assert probe.enrol_check(str(drop), CODE)["eligibility"]["outcome"] == "unknown"   # uid disagreement


def test_probe_refuses_foreign_or_linked_directory(probe, drop, tmp_path):
    os.chmod(drop, 0o755)
    with pytest.raises(probe.Refused):
        probe.enrol_check(str(drop), CODE)
    os.chmod(drop, 0o1733)
    link = tmp_path / "linked"
    os.symlink(drop, link)
    with pytest.raises(probe.Refused):
        probe.enrol_check(str(link), CODE)
    with pytest.raises(probe.Refused):
        probe.enrol_check(str(drop), "UPPER-and-bad")


def test_probe_enrol_dir_creates_1733_and_verifies(probe, tmp_path):
    d = tmp_path / "new-enrol"
    assert probe.enrol_dir(str(d)) == {"dir": str(d), "ok": True, "created": True}
    assert stat.S_IMODE(os.stat(d).st_mode) == 0o1733
    assert probe.enrol_dir(str(d))["created"] is False
    os.chmod(d, 0o777)
    with pytest.raises(probe.Refused):
        probe.enrol_dir(str(d))                                       # never repaired silently


def test_probe_forced_mode_pins_the_directory(probe, drop, monkeypatch, capsys):
    monkeypatch.setenv("SSH_ORIGINAL_COMMAND", f"llmgw-scheme-probe enrol-check /tmp/other {CODE}")
    assert probe.main(["--forced", "--drop-dir", str(drop)]) == 2
    assert "not allowed" in json.loads(capsys.readouterr().out)["error"]
    monkeypatch.setenv("SSH_ORIGINAL_COMMAND", f"llmgw-scheme-probe enrol-check {drop} {CODE}")
    assert probe.main(["--forced", "--drop-dir", str(drop)]) == 0
    assert json.loads(capsys.readouterr().out) == {"found": False}
    monkeypatch.setenv("SSH_ORIGINAL_COMMAND", "bash -c id")
    assert probe.main(["--forced", "--drop-dir", str(drop)]) == 2
    assert probe.main(["--forced"]) == 2                              # a malformed key line


def test_probe_is_python36_syntax():
    import ast
    ast.parse(PROBE.read_text(), feature_version=(3, 6))


# ------------------------------------------------------------------ enrolment (fake cluster, fake store)
class FakeProbe:
    def __init__(self, proof=None, elig=None, error=False):
        self.proof, self.elig, self.error = proof, elig, error
        self.asked = []

    async def check_proof(self, code):
        if self.error:
            raise enr.ProbeError("ssh down")
        return self.proof or {"found": False}

    async def eligibility(self, name):
        self.asked.append(name)
        return self.elig or {"name": name, "outcome": "unknown"}


def _proof(owner="alice", outcome="eligible", **kw):
    el = {"name": owner, "outcome": outcome, "guid": GUID.upper(), "sid": "S-1-5-21-1", "uid": 5001}
    el.update(kw)
    return {"found": True, "ok": True, "owner": owner, "uid": 5001, "eligibility": el}


@pytest.fixture
def fake_store(monkeypatch):
    calls = {"complete": []}

    async def pending(dsn, *, code_hash, session_hash):
        return {"username": "alice", "purpose": "register", "expires_at": time.time() + 600} \
            if session_hash == "s1" else None

    async def complete(dsn, **kw):
        calls["complete"].append(kw)
        return {"account_id": "acc-1", "created": True, "expires_at": time.time() + 180 * 86400, "replaced": [],
                "revision": 2, "username": kw["username"]}

    async def create(dsn, **kw):
        calls.setdefault("create", []).append(kw)
    monkeypatch.setattr(store, "pending_challenge", pending)
    monkeypatch.setattr(store, "complete_enrolment", complete)
    monkeypatch.setattr(store, "create_challenge", create)
    return calls


def _enrol(probes):
    cfg = SimpleNamespace(scheme=_settings())
    return enr.Enrolment(cfg, "postgresql://unused", probes)


def _verify(e, code=CODE, session="s1"):
    return _run(e.verify(session_hash=session, code=code, aup_version="v1", aup_sha256=AUP["sha256"]))


@pytest.mark.parametrize("probes,reason", [
    ({"cluster1": FakeProbe()}, "proof_not_found"),
    ({"cluster1": FakeProbe(error=True)}, "cluster_unavailable"),
    ({"cluster1": FakeProbe(proof={"found": True, "ok": False, "problem": "mode is not 0600"})}, "proof_invalid"),
    ({"cluster1": FakeProbe(proof=_proof(owner="mallory"))}, "proof_wrong_owner"),
    ({"cluster1": FakeProbe(proof=_proof(outcome="ineligible", detail="account disabled"))}, "not_eligible"),
    ({"cluster1": FakeProbe(proof=_proof(outcome="unknown"))}, "eligibility_unknown"),
])
def test_enrolment_refusals(fake_store, probes, reason):
    with pytest.raises(enr.EnrolmentRefused) as e:
        _verify(_enrol(probes))
    assert e.value.reason == reason and fake_store["complete"] == []


def test_enrolment_unknown_session_or_bad_code_is_challenge_invalid(fake_store):
    e = _enrol({"cluster1": FakeProbe(proof=_proof())})
    for code, session in ((CODE, "other-session"), ("short", "s1"), ("x" * 20 + ";", "s1")):
        with pytest.raises(enr.EnrolmentRefused) as ex:
            _verify(e, code=code, session=session)
        assert ex.value.reason == "challenge_invalid"


def test_enrolment_success_passes_identity_and_issues_lgu_token(fake_store):
    e = _enrol({"cluster1": FakeProbe(proof=_proof())})
    out = _verify(e)
    kw = fake_store["complete"][0]
    assert out["token"].startswith("lgu_") and out["token_prefix"] == out["token"][:12]
    assert kw["subject"] == GUID and kw["issuer"] == "staff.main.example.edu" and kw["cluster"] == "cluster1"
    assert kw["username"] == "alice" and kw["attested_uid"] == 5001 and kw["token_days"] == 180
    assert kw["new_token_hash"] == sch.token_hash(out["token"]) and kw["invitations_required"] is True
    assert out["token"] not in json.dumps({k: v for k, v in kw.items()})        # only the hash goes to the store


def test_enrolment_eligible_on_the_other_cluster_counts(fake_store):
    other = FakeProbe(elig={"name": "alice", "outcome": "eligible", "guid": GUID, "sid": "S-1-5-21-1"})
    e = _enrol({"cluster1": FakeProbe(proof=_proof(outcome="ineligible", detail="not provisioned")), "cluster2": other})
    assert _verify(e)["token"].startswith("lgu_") and other.asked == ["alice"]


def test_combine_rules():
    E = {"outcome": "eligible", "guid": GUID}
    I = {"outcome": "ineligible", "detail": "account disabled", "guid": GUID}
    U = {"outcome": "unknown", "detail": "ssh"}
    assert enr.combine([I, E])["outcome"] == "eligible"
    assert enr.combine([I, I])["outcome"] == "ineligible"
    assert enr.combine([I, U])["outcome"] == "unknown"                 # an outage never suspends
    assert enr.combine([E, {"outcome": "eligible", "guid": "other"}])["outcome"] == "unknown"


def test_start_answers_every_well_formed_name_alike(fake_store):
    e = _enrol({"cluster1": FakeProbe()})
    a = _run(e.start(session_hash="s1", username="alice", purpose="register"))
    b = _run(e.start(session_hash="s1", username="nobody.at.all", purpose="register"))
    assert set(a) == set(b) and a["code"] != b["code"] and len(a["code"]) == 24
    assert a["commands"]["cluster1"] == f"install -m 600 /dev/null /scratch/x/llmgw-enrol/{a['code']}"
    assert fake_store["create"][0]["code_hash"] == sch.token_hash(a["code"])   # the code itself is not stored


# ------------------------------------------------------------------ portal
def test_portal_scheme_routes_404_while_disabled(client):
    assert client.get("/portal/api/scheme").status_code == 404
    assert client.post("/portal/api/scheme/challenge", json={"username": "a"}, headers={"x-portal": "1"}).status_code == 404
    assert client.get("/v1/models", headers=hdr(sch.new_token())).status_code == 401
    assert client.get("/health").json()["scheme"] == {"enabled": False, "fresh": None}


@pytest.fixture
def scheme_client(test_env, monkeypatch):
    from fastapi.testclient import TestClient
    from llm_gateway.config import load as load_config
    from llm_gateway.main import build_app
    groups = Path(test_env["cfg"].groups_dir)
    (groups / "scheme-users.toml").write_text("""
[group]
name = "scheme-users"
pbs_project = "hpc_test"
queue = "SCHEDULER_QUEUE"
[serving]
models = []
routed_models = ["glm-5.2"]
shares_workers_with = ["gateway-admin"]
""")
    cfg = load_config(os.environ["LLM_GATEWAY_CONFIG"])
    cfg.scheme = _settings()
    cfg.ssh_master_path = str(test_env["tmpdir"] / "ssh-test.sock")
    cfg.portal_sessions_db = str(test_env["tmpdir"] / "portal-sessions.db")
    # a reloaded config has no usage path: without this the app wrote the REAL
    # ~/.config/llm-gateway/usage.db (the standby's ledger, 2026-11-03)
    cfg.usage_db_path = str(test_env["tmpdir"] / "usage.db")
    reader = FakeReader()
    for name in ("read_revision", "load_active_tokens", "load_snapshot", "touch_tokens"):
        monkeypatch.setattr(store, name, getattr(reader, name))

    async def active_aup(dsn):
        return dict(AUP)
    monkeypatch.setattr(store, "active_aup", active_aup)
    app = build_app(cfg)
    with TestClient(app) as c:
        cache = sch.SchemeCache(cfg.scheme, "postgresql://unused")
        _run(cache.refresh())
        app.state.scheme_cache = cache
        probe = FakeProbe(proof=_proof())
        app.state.scheme_enrolment = enr.Enrolment(cfg, "postgresql://unused", {"cluster1": probe}, cache)
        yield SimpleNamespace(c=c, app=app, cfg=cfg, reader=reader, cache=cache, probe=probe)


def _wire_store(monkeypatch, env):
    """Challenges and enrolment against an in-memory stand-in that feeds the cache."""
    challenges = {}

    async def create(dsn, *, code_hash, session_hash, username, purpose, ttl_seconds, per_session_hour):
        challenges[code_hash] = {"session": session_hash, "username": username, "purpose": purpose}

    async def pending(dsn, *, code_hash, session_hash):
        c = challenges.get(code_hash)
        return None if c is None or c["session"] != session_hash else \
            {"username": c["username"], "purpose": c["purpose"], "expires_at": time.time() + 600}

    async def complete(dsn, **kw):
        challenges.pop(kw["code_hash"], None)
        env.reader.rows = [{"hash": kw["new_token_hash"], "prefix": kw["new_token_prefix"], "account_id": "acc-1",
                            "username": kw["username"], "expires_at": time.time() + 86400, "susp_eligibility": None,
                            "susp_administrative": None, "susp_aup": None, "closed_at": None}]
        env.reader.rev += 1
        return {"account_id": "acc-1", "created": True, "expires_at": time.time() + 86400, "replaced": [],
                "revision": env.reader.rev, "username": kw["username"]}

    revoked = []

    async def revoke(dsn, **kw):
        revoked.append(kw)
        env.reader.rows, env.reader.rev = [], env.reader.rev + 1
        return kw.get("prefix")
    monkeypatch.setattr(store, "create_challenge", create)
    monkeypatch.setattr(store, "pending_challenge", pending)
    monkeypatch.setattr(store, "complete_enrolment", complete)
    monkeypatch.setattr(store, "revoke_token", revoke)
    return revoked


def test_portal_registration_flow_end_to_end(scheme_client, monkeypatch):
    env = scheme_client
    revoked = _wire_store(monkeypatch, env)
    c = env.c
    info = c.get("/portal/api/scheme").json()
    assert info["open"] and info["aup"]["version"] == "v1" and info["clusters"][0]["name"] == "cluster1"
    assert c.post("/portal/api/scheme/challenge", json={"username": "alice"}).status_code == 403   # no x-portal
    r = c.post("/portal/api/scheme/challenge", json={"username": "alice"}, headers={"x-portal": "1"})
    assert r.status_code == 200 and r.json()["purpose"] == "register"
    sc = r.headers["set-cookie"].lower()
    assert "llmgw_enrol=" in sc and "httponly" in sc and "samesite=strict" in sc and "path=/portal" in sc
    code = r.json()["code"]
    v = c.post("/portal/api/scheme/verify", json={"code": code, "aup_version": "v1", "aup_sha256": AUP["sha256"]},
               headers={"x-portal": "1"})
    assert v.status_code == 200, v.text
    body = v.json()
    tok = body["token"]
    assert tok.startswith("lgu_") and body["shown_once"] and v.headers["cache-control"] == "no-store"
    # the token works on the API at once (this gateway's cache was refreshed)
    assert c.get("/v1/models", headers=hdr(tok)).status_code == 200
    me = c.get("/portal/api/me").json()
    assert me["scheme"] and me["user"] == "alice" and me["level"] == "L2" and me["step_up_until"] > time.time()
    # replay of the same code: consumed
    again = c.post("/portal/api/scheme/verify", json={"code": code, "aup_version": "v1",
                                                      "aup_sha256": AUP["sha256"]}, headers={"x-portal": "1"})
    assert again.status_code == 400 and again.json()["error"] == "challenge_invalid"
    # revoke: CSRF required, then allowed within the step-up window
    assert c.post("/portal/api/scheme/revoke").status_code == 403
    rv = c.post("/portal/api/scheme/revoke", headers={"x-csrf": body["csrf"]})
    assert rv.status_code == 200 and revoked and revoked[0]["account_id"] == "acc-1"
    assert c.get("/v1/models", headers=hdr(tok)).status_code == 401
    assert c.get("/portal/api/me").status_code == 401


def test_portal_challenge_replies_identical_for_any_name(scheme_client, monkeypatch):
    _wire_store(monkeypatch, scheme_client)
    c = scheme_client.c
    a = c.post("/portal/api/scheme/challenge", json={"username": "alice"}, headers={"x-portal": "1"}).json()
    b = c.post("/portal/api/scheme/challenge", json={"username": "no.such.person"}, headers={"x-portal": "1"}).json()
    assert set(a) == set(b) and a["purpose"] == b["purpose"] == "register"
    bad = c.post("/portal/api/scheme/challenge", json={"username": "a b;c"}, headers={"x-portal": "1"})
    assert bad.status_code == 400 and bad.json()["error"] == "bad_name"


def test_portal_wrong_owner_issues_nothing(scheme_client, monkeypatch):
    _wire_store(monkeypatch, scheme_client)
    scheme_client.probe.proof = _proof(owner="mallory")
    c = scheme_client.c
    code = c.post("/portal/api/scheme/challenge", json={"username": "alice"}, headers={"x-portal": "1"}).json()["code"]
    v = c.post("/portal/api/scheme/verify", json={"code": code, "aup_version": "v1", "aup_sha256": AUP["sha256"]},
               headers={"x-portal": "1"})
    assert v.status_code == 403 and v.json()["error"] == "proof_wrong_owner" and "token" not in v.json()


def test_portal_login_with_scheme_token_is_l0_and_revoke_needs_step_up(scheme_client, monkeypatch):
    env = scheme_client
    _wire_store(monkeypatch, env)
    tok = sch.new_token()
    env.reader.rows = [_row(tok, account="acc-2", username="bob")]
    env.reader.rev += 1
    _run(env.cache.refresh())
    c = env.c
    r = c.post("/portal/api/login", json={"token": tok})
    assert r.status_code == 200 and r.json()["scheme"] and r.json()["level"] == "L0"
    me = c.get("/portal/api/me").json()
    assert me["user"] == "bob" and me["step_up_until"] is None
    rv = c.post("/portal/api/scheme/revoke", headers={"x-csrf": r.json()["csrf"]})
    assert rv.status_code == 403 and rv.json()["error"] == "step_up_required"
    assert c.post("/portal/api/login", json={"token": sch.new_token()}).status_code == 401


def test_portal_registration_closed_without_policy(scheme_client, monkeypatch):
    _wire_store(monkeypatch, scheme_client)

    async def none(dsn):
        return None
    monkeypatch.setattr(store, "active_aup", none)
    c = scheme_client.c
    assert c.get("/portal/api/scheme").json()["open"] is False
    r = c.post("/portal/api/scheme/challenge", json={"username": "alice"}, headers={"x-portal": "1"})
    assert r.status_code == 403 and r.json()["error"] == "registration_closed"


def test_portal_session_failure_still_delivers_the_committed_token(scheme_client, monkeypatch):
    """Review of 7f2d5a1, finding 5: the store has issued the token; a session-store error
    must not turn that into a 503 without the token."""
    import sqlite3
    env = scheme_client
    _wire_store(monkeypatch, env)
    c = env.c
    code = c.post("/portal/api/scheme/challenge", json={"username": "alice"}, headers={"x-portal": "1"}).json()["code"]
    sessions = env.app.state.portal_sessions

    def broken(*a, **k):
        raise sqlite3.OperationalError("database is locked")
    monkeypatch.setattr(sessions, "create", broken)
    v = c.post("/portal/api/scheme/verify", json={"code": code, "aup_version": "v1", "aup_sha256": AUP["sha256"]},
               headers={"x-portal": "1"})
    assert v.status_code == 200, v.text
    body = v.json()
    assert body["token"].startswith("lgu_") and body["session"]["ok"] is False and "issued" in body["session"]["warning"]
    assert "llmgw_portal=" not in v.headers.get("set-cookie", "")             # no session cookie
    assert c.get("/v1/models", headers=hdr(body["token"])).status_code == 200  # the token works


def test_policy_only_suspension_signs_in_to_accept_but_api_refuses(scheme_client, monkeypatch):
    env = scheme_client
    _wire_store(monkeypatch, env)
    accepted = []

    async def accept(dsn, account_id, version, sha256, *, actor):
        accepted.append((account_id, version, sha256, actor))
        env.reader.rows = [dict(r, susp_aup=None) for r in env.reader.rows]
        env.reader.rev += 1
    monkeypatch.setattr(store, "accept_aup", accept)
    tok = sch.new_token()
    env.reader.rows = [_row(tok, account="acc-3", username="carol", aup="policy v2 not yet accepted")]
    env.reader.rev += 1
    _run(env.cache.refresh())
    c = env.c
    assert c.get("/v1/models", headers=hdr(tok)).status_code == 403               # the API: not before accepting
    r = c.post("/portal/api/login", json={"token": tok})
    assert r.status_code == 200 and r.json()["policy_required"] is True
    assert c.get("/portal/api/me").json()["policy_required"] is True
    assert c.post("/portal/api/scheme/accept-policy", json={"aup_version": "v1", "aup_sha256": AUP["sha256"]}
                  ).status_code == 403                                             # CSRF
    ok = c.post("/portal/api/scheme/accept-policy", json={"aup_version": "v1", "aup_sha256": AUP["sha256"]},
                headers={"x-csrf": r.json()["csrf"]})
    assert ok.status_code == 200 and accepted == [("acc-3", "v1", AUP["sha256"], "self:acc-3")]
    assert c.get("/v1/models", headers=hdr(tok)).status_code == 200
    assert c.get("/portal/api/me").json()["policy_required"] is False
    # any other suspension still refuses the portal too
    tok2 = sch.new_token()
    env.reader.rows = [_row(tok2, account="acc-4", username="dave", aup="x", administrative="abuse")]
    env.reader.rev += 1
    _run(env.cache.refresh())
    assert c.post("/portal/api/login", json={"token": tok2}).status_code == 403


def test_portal_refuses_scheme_sessions_without_a_route_only_group(scheme_client, monkeypatch):
    """Review of 22cebfa, finding 2: with scheme-users missing the API answered 503 but the
    portal signed in and its status view treated the caller as ungated. Every scheme path
    now refuses: sign-in, existing sessions, registration."""
    env = scheme_client
    _wire_store(monkeypatch, env)
    tok = sch.new_token()
    env.reader.rows = [_row(tok, account="acc-5", username="erin")]
    env.reader.rev += 1
    _run(env.cache.refresh())
    c = env.c
    assert c.post("/portal/api/login", json={"token": tok}).status_code == 200
    assert c.get("/portal/api/status").status_code == 200
    spec = env.cfg.groups.pop("scheme-users")
    try:
        for path in ("/portal/api/me", "/portal/api/status", "/portal/api/usage", "/portal/api/scheme/account",
                     "/portal/api/scheme"):
            assert c.get(path).status_code == 503, path
        assert c.post("/portal/api/scheme/challenge", json={"username": "erin"},
                      headers={"x-portal": "1"}).status_code == 503
        assert c.get("/v1/models", headers=hdr(tok)).status_code == 503
        c.cookies.clear()
        assert c.post("/portal/api/login", json={"token": tok}).status_code == 503
        # a group that could boot models is refused the same way
        import dataclasses
        env.cfg.groups["scheme-users"] = dataclasses.replace(spec, models=("glm-5.2",))
        assert c.post("/portal/api/login", json={"token": tok}).status_code == 503
        assert c.get("/v1/models", headers=hdr(tok)).status_code == 503
    finally:
        env.cfg.groups["scheme-users"] = spec
    assert c.post("/portal/api/login", json={"token": tok}).status_code == 200
