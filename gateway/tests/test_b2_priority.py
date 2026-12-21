"""Phase B slice B2.2 (docs/B2_PRIORITY.md): the free scheme's route policy, its scoring, the
client control inputs the gateway owns, and the measured SGLang / vLLM priority carriers.

  ROUTES     a model opens routes to the scheme in its TOML; unlisted routes and models that
             list none are refused before any slot or dispatch; count_tokens follows messages;
             fan-out (n, best_of, beam search) is refused; a bad list makes the TOML invalid;
             legacy callers never meet the policy
  SCORING    scheme accounts score from scheme_base (10) by account, never permanent or admin
"""
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from llm_gateway import scheme_policy as SP
from llm_gateway.config import _parse_model_toml, _scheme_routes
from llm_gateway.priority import PriorityTracker, parse_settings as parse_priority

REPO = Path(__file__).resolve().parents[2]
SMALL = SimpleNamespace(served_name="qwen3.8-27b-fp8", scheme_routes=("v1/chat/completions", "v1/completions"))
LARGE = SimpleNamespace(served_name="glm-5.3",
                        scheme_routes=("v1/chat/completions", "v1/completions", "v1/messages"))
MEDIUM = SimpleNamespace(served_name="deepseek-v4.1-flash-1017-vllm", scheme_routes=())


# ------------------------------------------------------------------ route policy
@pytest.mark.parametrize("spec,path,code", [
    (SMALL, "v1/chat/completions", None),
    (SMALL, "v1/completions", None),
    (SMALL, "v1/messages", "scheme_route_closed"),
    (SMALL, "v1/responses", "scheme_route_closed"),
    (SMALL, "v1/messages/count_tokens", "scheme_route_closed"),
    (LARGE, "v1/messages", None),
    (LARGE, "v1/messages/count_tokens", None),
    (LARGE, "v1/responses", "scheme_route_closed"),
    (LARGE, "v1/embeddings", "scheme_route_closed"),
    (MEDIUM, "v1/chat/completions", "scheme_model_closed"),
    (MEDIUM, "v1/messages/count_tokens", "scheme_route_closed"),
])
def test_routes_follow_the_model_toml(spec, path, code):
    why = SP.refusal(spec, path, b"{}")
    assert (why is None) if code is None else why.startswith(code + ":")


@pytest.mark.parametrize("body,ok", [
    ({"n": 1}, True), ({"n": None}, True), ({}, True), ({"best_of": 1}, True),
    ({"use_beam_search": False}, True),
    ({"n": 2}, False), ({"n": "2"}, False), ({"n": True}, False), ({"best_of": 3}, False),
    ({"use_beam_search": True}, False), ({"n": 1.5}, False),
])
def test_fan_out_is_refused_on_open_routes(body, ok):
    why = SP.refusal(LARGE, "v1/chat/completions", json.dumps(body).encode())
    assert (why is None) is ok
    if not ok:
        assert why.startswith("scheme_fan_out:")


def _tier_toml(m: str) -> Path:
    # A tier model the repository has disabled (models/<m>.toml.disabled, as qwen3.8-27b-fp8
    # since e6e7fed) keeps its measured routes, so re-enabling it by a rename stays checked.
    p = REPO / "models" / f"{m}.toml"
    return p if p.exists() else p.with_name(p.name + ".disabled")


def test_the_repository_tier_models_open_exactly_the_measured_routes():
    got = {m: _parse_model_toml(_tier_toml(m)).scheme_routes
           for m in ("qwen3.8-27b-fp8", "glm-5.3", "deepseek-v4.1-flash-1017-vllm")}
    assert got == {"qwen3.8-27b-fp8": ("v1/chat/completions", "v1/completions"),
                   "glm-5.3": ("v1/chat/completions", "v1/completions", "v1/messages"),
                   "deepseek-v4.1-flash-1017-vllm": ()}


@pytest.mark.parametrize("bad", ["v1/chat/completions", ["v1/chat"], ["/v1/messages"], [1], {"a": 1}])
def test_a_bad_scheme_routes_list_makes_the_toml_invalid(bad):
    with pytest.raises(ValueError):
        _scheme_routes({"scheme_routes": bad})
    assert _scheme_routes({}) == ()
    assert _scheme_routes({"scheme_routes": ["v1/messages", "v1/messages"]}) == ("v1/messages",)


# ------------------------------------------------------------------ handler
from test_rbac import client, hdr, test_env  # noqa: E402,F401 (fixtures)
from test_scheme_b1 import scheme_client, _row  # noqa: E402,F401 (fixtures)


@pytest.fixture
def policy_app(scheme_client, monkeypatch):
    from llm_gateway import scheme as sch
    env = scheme_client
    tok = sch.new_token()
    env.reader.rows = [_row(tok, account="11111111-1111-1111-1111-111111111111")]
    env.reader.rev += 1
    import asyncio
    asyncio.new_event_loop().run_until_complete(env.cache.refresh())
    spec = env.cfg.models["glm-5.2"]
    reached = []

    async def find_ready(served, group, shared=None):
        reached.append(served)
        return None

    async def ensure_ready(spec_, group):
        raise TimeoutError("test: no worker")
    monkeypatch.setattr(env.app.state.registry, "find_ready", find_ready)
    monkeypatch.setattr(env.app.state.registry, "ensure_ready", ensure_ready)
    return SimpleNamespace(env=env, tok=tok, spec=spec, reached=reached)


def _post(app, tok, path, body):
    return app.env.c.post("/" + path, headers=hdr(tok), json=body)


def test_handler_refuses_closed_routes_before_any_worker_lookup(policy_app, monkeypatch):
    import dataclasses
    cfg = policy_app.env.cfg
    cfg.models["glm-5.2"] = dataclasses.replace(policy_app.spec, scheme_routes=("v1/chat/completions",))
    r = _post(policy_app, policy_app.tok, "v1/messages", {"model": "glm-5.2", "messages": [], "max_tokens": 4})
    assert r.status_code == 400 and r.json()["detail"].startswith("scheme_route_closed:")
    r = _post(policy_app, policy_app.tok, "v1/chat/completions", {"model": "glm-5.2", "messages": [], "n": 2})
    assert r.status_code == 400 and r.json()["detail"].startswith("scheme_fan_out:")
    assert policy_app.reached == []                               # refused before any worker lookup
    r = _post(policy_app, policy_app.tok, "v1/chat/completions", {"model": "glm-5.2", "messages": []})
    assert r.status_code != 400 and policy_app.reached == ["glm-5.2"]   # open: it went on to routing


def test_handler_closed_model_is_refused_and_legacy_callers_are_not(policy_app, test_env):
    r = _post(policy_app, policy_app.tok, "v1/chat/completions", {"model": "glm-5.2", "messages": []})
    assert r.status_code == 400 and r.json()["detail"].startswith("scheme_model_closed:")
    r = _post(policy_app, test_env["tokens"]["member"], "v1/chat/completions",
              {"model": "glm-5.2", "messages": [], "n": 2})
    assert r.status_code != 400                                   # legacy: no scheme policy


# ------------------------------------------------------------------ scoring
def _tracker(**raw):
    raw.setdefault("mode", "enforce")
    raw.setdefault("groups", ["scheme-users"])
    cfg = SimpleNamespace(priority=parse_priority(raw), admission_opt_out_groups=(),
                          groups={"scheme-users": None, "gateway-admin": None},
                          shared_worker_groups=lambda g: ())
    return PriorityTracker(cfg)


def test_scheme_accounts_score_from_the_scheme_base_by_account():
    t = _tracker(permanent_users=["acct-1"])
    now = time.time()
    d = t.decide(user="acct-1", role="owner", group="scheme-users", model="glm-5.3", scheme=True, now=now)
    assert d.basis == "scheme" and d.priority == 10              # never permanent or admin
    legacy = t.decide(user="alice", role="member", group="gateway-admin", model="glm-5.3", now=now)
    assert legacy.basis == "user" and legacy.priority == 20
    t._add(t._ledger, ("scheme-users", "acct-1", "glm-5.3"), 10_000_000, now)
    heavy = t.decide(user="acct-1", role="member", group="scheme-users", model="glm-5.3", scheme=True, now=now)
    assert heavy.priority == 0                                   # floor
    assert t.decide(user="acct-2", role="member", group="scheme-users", model="glm-5.3",
                    scheme=True, now=now).priority == 10         # another account is unaffected


def test_scheme_base_is_configurable_and_defaults_to_ten():
    assert parse_priority({}).scheme_base == 10
    assert parse_priority({"scheme_base": 12}).scheme_base == 12


# ------------------------------------------------------------------ control inputs and carriers
#   CONTROL    scheme callers lose x-vllm-* and x-request-id; in-scope legacy callers lose
#              x-vllm-* always and x-request-id on priority-scheduling workers; course-101 untouched
#   CARRIERS   SGLang messages -> x-override-priority (keyed worker); vLLM body priority
#              negated on chat/completions/responses, X-Vllm-Priority (negated) on messages;
#              unflagged workers get no header; the proxy keeps the gateway's header after
#              dropping every client x-override-*
#   LAUNCH     vllm.sh adds --scheduling-policy priority only when flagged
def _tr(**kw):
    import test_v0362_priority as T
    t = PriorityTracker(T._Cfg(**kw))
    t.local_read_ok()                                  # history readiness: no shared history here
    return t


def _w(flagged=True, keyed=True, group="gateway-admin"):
    return SimpleNamespace(priority_scheduling=flagged, worker_key=keyed, group=group, jobid="1.PBS_SERVER")


SG = SimpleNamespace(served_name="glm-5.2", backend_name="sglang")
VL = SimpleNamespace(served_name="glm-5.2", backend_name="vllm")
CLIENT = {"Authorization": "Bearer x", "X-Vllm-Priority": "-1000", "X-Request-Id": "mine",
          "x-vllm-anything": "1", "Content-Type": "application/json"}


@pytest.mark.parametrize("group,scheme,flagged,dropped", [
    ("scheme-users", True, False, {"x-vllm-priority", "x-vllm-anything", "x-request-id"}),   # scheme
    ("gateway-admin", False, True, {"x-vllm-priority", "x-vllm-anything", "x-request-id"}),   # in scope, flagged
    ("gateway-admin", False, False, {"x-vllm-priority", "x-vllm-anything"}),                  # in scope, ordinary
    ("course-101", False, True, set()),                                                         # out of scope
])
def test_control_headers_by_caller_class(group, scheme, flagged, dropped):
    tr = _tr(mode="enforce", models=("glm-5.2",))
    out, extra = tr.headers_for(CLIENT, spec=VL, path="v1/chat/completions", group=group, scheme=scheme,
                                decision=None, worker=_w(flagged=flagged, group=group))
    assert {k.lower() for k in CLIENT} - {k.lower() for k in out} == dropped
    assert extra == {}                                     # chat carries priority in the body


def test_messages_carriers_and_values():
    tr = _tr(mode="enforce", models=("glm-5.2",))
    d = tr.decide(user="alice", role="member", group="gateway-admin", model="glm-5.2")
    _, ex = tr.headers_for({}, spec=SG, path="v1/messages", group="gateway-admin", scheme=False, decision=d,
                           worker=_w())
    assert ex == {"x-override-priority": str(d.priority)}
    _, ex = tr.headers_for({}, spec=SG, path="v1/messages", group="gateway-admin", scheme=False, decision=d,
                           worker=_w(keyed=False))
    assert ex == {}                                        # unkeyed SGLang applies no overrides
    _, ex = tr.headers_for({}, spec=VL, path="v1/messages", group="gateway-admin", scheme=False, decision=d,
                           worker=_w())
    assert ex == {"X-Vllm-Priority": str(-d.priority)}
    _, ex = tr.headers_for({}, spec=VL, path="v1/messages", group="gateway-admin", scheme=False, decision=d,
                           worker=_w(flagged=False))
    assert ex == {}
    off = _tr(mode="observe", models=("glm-5.2",))         # not enforcing: the neutral base, still set
    _, ex = off.headers_for({}, spec=VL, path="v1/messages", group="gateway-admin", scheme=False, decision=d,
                            worker=_w())
    assert ex == {"X-Vllm-Priority": "-20"}


def test_vllm_body_priority_is_negated_and_client_values_never_pass():
    tr = _tr(mode="enforce", models=("glm-5.2",))
    d = tr.decide(user="alice", role="member", group="gateway-admin", model="glm-5.2")
    for path in ("v1/chat/completions", "v1/completions", "v1/responses"):
        got = json.loads(tr.body_for(json.dumps({"priority": 10 ** 12}).encode(), spec=VL, path=path,
                                     group="gateway-admin", decision=d, worker=_w()))
        assert got["priority"] == -d.priority
    got = json.loads(tr.body_for(b'{"priority": 99}', spec=VL, path="v1/chat/completions", group="gateway-admin",
                                 decision=d, worker=_w(flagged=False)))
    assert got["priority"] == -20                          # neutralised on an ordinary worker
    assert tr.body_for(b'{"priority": 99}', spec=VL, path="v1/messages", group="gateway-admin", decision=d,
                       worker=_w()) == b'{"priority": 99}'  # no body field there: the header carries it
    assert tr.body_for(b'{"priority": 99}', spec=VL, path="v1/chat/completions", group="course-101",
                       decision=None, worker=_w(flagged=False, group="course-101")) == b'{"priority": 99}'


def test_sglang_body_behaviour_is_unchanged():
    tr = _tr(mode="enforce", models=("glm-5.2",))
    d = tr.decide(user="alice", role="member", group="gateway-admin", model="glm-5.2")
    got = json.loads(tr.body_for(b'{"priority": 5}', spec=SG, path="v1/chat/completions", group="gateway-admin",
                                 decision=d, worker=_w()))
    assert got["priority"] == d.priority > 0


def test_the_proxy_keeps_the_gateway_header_and_drops_the_clients(monkeypatch):
    import asyncio
    import httpx
    from llm_gateway import proxy as proxy_mod
    from llm_gateway.workers import LocalForward
    from test_review_0344 import _Scanner, _Upstream, _proxy_reg, _wi
    sent = []

    async def send(self, req, stream=True):
        sent.append(dict(req.headers))
        return _Upstream([b"data: [DONE]\n\n"])
    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    w = _wi(9)
    fwd = LocalForward(local_port=40009, served_name="glm-5.3", worker=w)

    async def go():
        resp = await proxy_mod.proxy_passthrough(
            "POST", "/v1/messages", fwd, b"{}", {"x-override-priority": "100", "x-override-rid": "c"},
            SimpleNamespace(upstream_request_timeout=5), scanner=_Scanner(), registry=_proxy_reg(),
            extra_headers={"x-override-priority": "7"})
        return [c async for c in resp.body_iterator]
    asyncio.run(go())
    h = {k.lower(): v for k, v in sent[0].items()}
    assert h.get("x-override-priority") == "7" and "x-override-rid" not in h


def test_vllm_launch_adds_the_scheduling_flag_only_when_flagged(tmp_path):
    from test_vllm_worker_key import BACKENDS, _launch
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    r1, plain, _ = _launch(tmp_path / "a", BACKENDS / "vllm.sh", {"MAX_NUM_SEQS": "8"})
    r2, flagged, _ = _launch(tmp_path / "b", BACKENDS / "vllm.sh", {"MAX_NUM_SEQS": "8", "LLMGW_PRIORITY_SCHEDULING": "1"})
    assert r1.returncode == 0 and r2.returncode == 0, r1.stderr + r2.stderr
    argv = lambda log: json.loads(next(ln for ln in log.splitlines() if ln.startswith("ARGV="))[5:])
    a, b = argv(plain), argv(flagged)
    assert "--scheduling-policy" not in a
    i = b.index("--scheduling-policy")
    assert b[i + 1] == "priority" and b[:i] + b[i + 2:] == a


# ------------------------------------------------------------------ 4. scheme priority readiness
from test_b2_slots import slot_app, fake, _chat, _fwd, _send_returning  # noqa: E402,F401
from test_review_0344 import _Upstream  # noqa: E402


def test_scheme_refusal_unit_matrix():
    tr = _tr(mode="enforce", models=("glm-5.2",))
    d = tr.decide(user="acc-1", role="member", group="gateway-admin", model="glm-5.2", scheme=True)
    assert tr.scheme_refusal(spec=SG, path="v1/chat/completions", group="gateway-admin", decision=d, worker=_w()) is None
    assert tr.scheme_refusal(spec=SG, path="v1/messages", group="gateway-admin", decision=d, worker=_w(keyed=True)) is None
    assert tr.scheme_refusal(spec=SG, path="v1/messages", group="gateway-admin", decision=d, worker=_w(keyed=False)) is not None
    assert tr.scheme_refusal(spec=SG, path="v1/responses", group="gateway-admin", decision=d, worker=_w()) is not None
    assert tr.scheme_refusal(spec=VL, path="v1/responses", group="gateway-admin", decision=d, worker=_w()) is None
    assert tr.scheme_refusal(spec=VL, path="v1/messages", group="gateway-admin", decision=d, worker=_w(keyed=False)) is None
    assert tr.scheme_refusal(spec=SG, path="v1/chat/completions", group="gateway-admin", decision=d,
                             worker=_w(flagged=False)) is not None
    assert tr.scheme_refusal(spec=SG, path="v1/messages/count_tokens", group="gateway-admin",
                             decision=None, worker=_w(flagged=False)) is None
    obs = _tr(mode="observe", models=("glm-5.2",))
    d_obs = obs.decide(user="acc-1", role="member", group="gateway-admin", model="glm-5.2", scheme=True)
    assert obs.scheme_refusal(spec=SG, path="v1/chat/completions", group="gateway-admin",
                              decision=d_obs, worker=_w(flagged=True)) is not None
    unlisted = _tr(mode="enforce", models=("other-model",))
    assert unlisted.scheme_refusal(spec=SG, path="v1/chat/completions", group="gateway-admin",
                                   decision=d, worker=_w(flagged=True)) is not None


@pytest.mark.parametrize("mode,flagged,keyed,path,body", [
    ("enforce", False, True, "/v1/chat/completions", {"model": "glm-5.2", "messages": []}),
    ("observe", True, True, "/v1/chat/completions", {"model": "glm-5.2", "messages": []}),
    ("off", True, True, "/v1/chat/completions", {"model": "glm-5.2", "messages": []}),
    ("enforce", True, False, "/v1/messages",
     {"model": "glm-5.2", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]}),
])
def test_scheme_requires_effective_priority_before_warm_dispatch(
        slot_app, fake, test_env, monkeypatch, mode, flagged, keyed, path, body):
    env = slot_app.env
    env.cfg.priority = parse_priority({"mode": mode, "groups": ["gateway-admin", "scheme-users"], "models": ["glm-5.2"]})
    monkeypatch.setattr(env.cfg, "shared_worker_groups", lambda g: {"gateway-admin", "scheme-users"})
    slot_app.fwd.worker.priority_scheduling = flagged
    slot_app.fwd.worker.worker_key = keyed
    sent = []
    up = _Upstream([b'{"choices":[{"finish_reason":"stop","message":{"content":"done"}}]}'])
    up.headers = {"content-type": "application/json"}
    _send_returning(monkeypatch, up, sent)
    r = env.c.post(path, headers=hdr(slot_app.a), json=body)
    assert r.status_code == 503 and not sent
    assert fake.rows == {}                                 # reserved slot released on 503
    assert env.app.state.priority._inflight == {}          # priority in-flight handle released
    # Legacy callers remain unaffected by scheme readiness checks
    r_leg = env.c.post(path, headers=hdr(test_env["tokens"]["member"]), json=body)
    assert r_leg.status_code == 200 and len(sent) == 1


@pytest.mark.parametrize("start_mode,end_mode,flagged,boot_expected", [
    ("observe", "observe", True, False),   # refused before ensure_ready is even called
    ("enforce", "enforce", False, True),   # worker came up without priority_scheduling
    ("enforce", "observe", True, True),    # config rolled back to observe while waiting for boot
])
def test_scheme_requires_effective_priority_on_cold_non_streaming(
        slot_app, fake, monkeypatch, start_mode, end_mode, flagged, boot_expected):
    from llm_gateway import main as main_mod
    env = slot_app.env
    monkeypatch.setattr(main_mod, "_boot_group_for", lambda cfg, ctx, spec: None)
    env.cfg.priority = parse_priority(
        {"mode": start_mode, "groups": ["gateway-admin", "scheme-users"], "models": ["glm-5.2"]})
    monkeypatch.setattr(env.cfg, "shared_worker_groups", lambda g: {"gateway-admin", "scheme-users"})
    reg = env.app.state.registry
    fwd = _fwd()
    fwd.worker.priority_scheduling = flagged
    booted = []

    async def find_ready(served, group, shared=None):
        return None

    async def ensure_ready(spec, group):
        booted.append(spec.served_name)
        env.cfg.priority = parse_priority(
            {"mode": end_mode, "groups": ["gateway-admin", "scheme-users"], "models": ["glm-5.2"]})
        return fwd
    monkeypatch.setattr(reg, "find_ready", find_ready)
    monkeypatch.setattr(reg, "ensure_ready", ensure_ready)
    sent = []
    up = _Upstream([b'{"choices":[{"finish_reason":"stop","message":{"content":"done"}}]}'])
    up.headers = {"content-type": "application/json"}
    _send_returning(monkeypatch, up, sent)
    r = _chat(env.c, slot_app.a)
    assert r.status_code == 503 and not sent
    assert bool(booted) is boot_expected
    assert fake.rows == {}
    assert env.app.state.priority._inflight == {}


@pytest.mark.parametrize("start_mode,end_mode,flagged,boot_expected", [
    ("observe", "observe", True, False),   # refused with 503 before opening SSE coldstart stream
    ("enforce", "enforce", False, True),   # worker came up unflagged: SSE error frame, never sent
    ("enforce", "observe", True, True),    # rolled back to observe during boot: SSE error frame, never sent
])
def test_scheme_requires_effective_priority_on_cold_streaming_sse(
        slot_app, fake, monkeypatch, start_mode, end_mode, flagged, boot_expected):
    from llm_gateway import main as main_mod
    env = slot_app.env
    monkeypatch.setattr(main_mod, "_boot_group_for", lambda cfg, ctx, spec: None)
    env.cfg.priority = parse_priority(
        {"mode": start_mode, "groups": ["gateway-admin", "scheme-users"], "models": ["glm-5.2"]})
    monkeypatch.setattr(env.cfg, "shared_worker_groups", lambda g: {"gateway-admin", "scheme-users"})
    reg = env.app.state.registry
    fwd = _fwd()
    fwd.worker.priority_scheduling = flagged
    booted = []

    async def find_ready(served, group, shared=None):
        return None

    async def ensure_ready_iter(spec, group):
        booted.append(spec.served_name)
        yield "booting", None
        env.cfg.priority = parse_priority(
            {"mode": end_mode, "groups": ["gateway-admin", "scheme-users"], "models": ["glm-5.2"]})
        yield "ready", fwd
    monkeypatch.setattr(reg, "find_ready", find_ready)
    monkeypatch.setattr(reg, "ensure_ready_iter", ensure_ready_iter)
    sent = []
    up = _Upstream([b'data: {"choices":[{"finish_reason":"stop","delta":{}}]}\n\ndata: [DONE]\n\n'])
    _send_returning(monkeypatch, up, sent)
    r = env.c.post("/v1/chat/completions", headers=hdr(slot_app.a),
                   json={"model": "glm-5.2", "messages": [], "stream": True})
    if not boot_expected:
        assert r.status_code == 503
    else:
        assert r.status_code == 200 and "scheme_priority_unavailable" in r.text
    assert not sent and bool(booted) is boot_expected
    assert fake.rows == {}
    assert env.app.state.priority._inflight == {}



def test_the_view_shows_history_only_scheme_accounts_at_the_scheme_base():
    """B4 (isolated run): the standby's /v1/admin/priority showed a heavy scheme account known
    only from shared history at the user base (level 10) while its decisions used the scheme
    base (level 0)."""
    t = _tracker()
    t.cfg.scheme = SimpleNamespace(enabled=True, group="scheme-users")
    now = time.time()
    t._add(t._ledger, ("scheme-users", "acct-9", "glm-5.3"), 8_000_000, now)    # shared history only
    row = next(r for r in t.table(now=now) if r["user"] == "acct-9")
    d = t.decide(user="acct-9", role="member", group="scheme-users", model="glm-5.3", scheme=True, now=now)
    assert row["basis"] == "scheme" and row["priority"] == d.priority and row["role_seen"] is False
