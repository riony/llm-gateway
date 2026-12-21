"""Phase B slice B2.1: account-wide concurrency slots (docs/B2_SLOTS.md). No Postgres: an
in-memory store with the db.slots contract (every write a compare-and-set on generation and
holder); the SQL itself runs in test_b2_slots_pg.py against a disposable Postgres.

  SETTINGS   off by default; anything invalid is off; holder-dead at least 3x renew
  SERVICE    429 when held (also uncertain), 503 when the store cannot answer or is slow;
             write-ahead dispatch (a failed mark sends nothing, the slot is released);
             fenced after an operator release; queued writes retried; shutdown; dead
             holders; evidence releases only on a PBS True
  CARRIER    SGLang body rid on chat/completions, header on keyed messages, none for vLLM;
             the client's own rid is overwritten
  PROXY      released at the upstream's end; a client that leaves: abort sent, drained to the
             end, then released; read failure -> uncertain; never delivered -> released;
             failure before the answer -> uncertain; cancelled during the send -> settled from
             the answer in the background; legacy requests never touch the store
  COLDSTART  a failed boot releases; a dispatched stream releases at its end
  HANDLER    429 for another token of the same account; other accounts are free; 503 when
             enforce has no service; off and legacy callers never touch the store;
             /v1/me/slots shows only the caller's own slots
"""
import asyncio
import json
import time
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException

from async_test_wait import bounded

from llm_gateway import proxy as proxy_mod
from llm_gateway import slots as slots_mod
from llm_gateway.db import slots as S
from llm_gateway.workers import LocalForward
from test_review_0344 import _Scanner, _Upstream, _proxy_reg, _wi

A = "11111111-1111-1111-1111-111111111111"
B = "22222222-2222-2222-2222-222222222222"
CHAT = "v1/chat/completions"


def _run(c):
    return asyncio.run(c)


class FakeStore:
    """db.slots in memory. `fail` names the calls that raise SlotStoreError."""

    def __init__(self):
        self.rows, self.gen, self.fail, self.calls, self.events = {}, 0, set(), [], []
        self.delay = 0.0

    async def _chk(self, name):
        self.calls.append(name)
        if self.delay:
            await asyncio.sleep(self.delay)
        if name in self.fail or "*" in self.fail:
            raise S.SlotStoreError("connection refused")

    async def acquire(self, dsn, account_id, model, *, request_id, holder, route, charge=None):
        await self._chk("acquire")
        k = (account_id, model)
        if k in self.rows:
            return S.Held(self.rows[k]["state"], 1.0)
        self.gen += 1
        self.rows[k] = dict(request_id=request_id, generation=self.gen, holder=holder, state="reserved",
                            route=route, worker=None, renewed=time.monotonic(), uncertain_reason=None,
                            charge=charge)
        self.last_charge = charge
        return self.gen

    def _own(self, a, m, g, holder):
        r = self.rows.get((a, m))
        return r if r is not None and r["generation"] == g and r["holder"] == holder else None

    async def mark_dispatched(self, dsn, a, m, g, holder, worker):
        await self._chk("mark_dispatched")
        r = self._own(a, m, g, holder)
        if r is None or r["state"] != "reserved":
            return False
        r.update(state="dispatched", worker=worker, renewed=time.monotonic())
        return True

    async def release(self, dsn, a, m, g, holder):
        await self._chk("release")
        if self._own(a, m, g, holder) is None:
            return False
        del self.rows[(a, m)]
        return True

    async def mark_uncertain(self, dsn, a, m, g, holder, reason):
        await self._chk("mark_uncertain")
        r = self._own(a, m, g, holder)
        if r is None or r["state"] not in ("reserved", "dispatched"):
            return False
        r.update(state="uncertain", uncertain_reason=reason)
        self.events.append(("uncertain", a, m, reason))
        return True

    async def renew(self, dsn, holder, request_ids):
        if not request_ids:
            return 0
        await self._chk("renew")
        n = 0
        for r in self.rows.values():
            if r["holder"] == holder and r["request_id"] in request_ids:
                r["renewed"], n = time.monotonic(), n + 1
        return n

    async def release_attempt(self, dsn, a, m, request_id, holder):
        await self._chk("release_attempt")
        r = self.rows.get((a, m))
        if r is not None and r["request_id"] == request_id and r["holder"] == holder and r["state"] == "reserved":
            del self.rows[(a, m)]
        return True

    async def reconcile_dead_holders(self, dsn, dead_seconds, actor):
        await self._chk("reconcile")
        cut, freed, lost = time.monotonic() - dead_seconds, 0, 0
        for k, r in list(self.rows.items()):
            if r["renewed"] < cut and r["state"] == "reserved":
                del self.rows[k]
                freed += 1
            elif r["renewed"] < cut and r["state"] == "dispatched":
                r.update(state="uncertain", uncertain_reason="holder_lost")
                lost += 1
        return {"auto_released": freed, "uncertain": lost}

    async def uncertain_slots(self, dsn):
        await self._chk("uncertain_slots")
        return [{"account_id": a, "model": m, "generation": r["generation"], "worker": r["worker"]}
                for (a, m), r in self.rows.items() if r["state"] == "uncertain"]

    async def release_with_evidence(self, dsn, a, m, g, evidence, actor):
        await self._chk("release_with_evidence")
        r = self.rows.get((a, m))
        if r is None or r["generation"] != g or r["state"] != "uncertain":
            return False
        del self.rows[(a, m)]
        self.events.append(("evidence", a, m, evidence))
        return True

    async def counts(self, dsn):
        await self._chk("counts")
        out = {"reserved": 0, "dispatched": 0, "uncertain": 0, "oldest_uncertain_seconds": None}
        for r in self.rows.values():
            out[r["state"]] += 1
        return out

    async def list_slots(self, dsn, account_id=None):
        await self._chk("list_slots")
        return [{"account_id": a, "model": m, "state": r["state"], "route": r["route"], "request_id": r["request_id"],
                 "age_seconds": 1.0, "uncertain_reason": r["uncertain_reason"], "generation": r["generation"],
                 "holder": r["holder"], "worker": r["worker"], "renewed_ago_seconds": 0.0}
                for (a, m), r in self.rows.items() if account_id is None or a == account_id]


@pytest.fixture
def fake(monkeypatch):
    f = FakeStore()
    for name in ("acquire", "mark_dispatched", "release", "mark_uncertain", "renew", "release_attempt",
                 "reconcile_dead_holders", "uncertain_slots", "release_with_evidence", "counts", "list_slots"):
        monkeypatch.setattr(S, name, getattr(f, name))
    return f


@pytest.fixture
def aborts(monkeypatch):
    sent = []

    async def abort(self, fwd, registry):
        if slots_mod.carrier(self.backend, self.route, self.keyed) is not None:
            sent.append(self.request_id)
    monkeypatch.setattr(slots_mod.Slot, "abort_upstream", abort)
    return sent


def _svc(**kw):
    return slots_mod.SlotService(slots_mod.SlotSettings(mode="enforce", **kw), "postgresql://unused", holder="gw-a")


async def _settle(svc, timeout=5.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        pending = [t for t in svc._tasks if not t.done()]
        if not pending:
            return
        await bounded(asyncio.gather(*pending, return_exceptions=True),
                      "slot background settlement",
                      timeout=max(0.0, deadline - asyncio.get_running_loop().time()))


# ------------------------------------------------------------------ settings
def test_only_absent_or_explicit_off_opts_out_and_a_typo_never_removes_the_limit():
    """Review of ef032d4, finding 2."""
    assert slots_mod.parse_settings(None).mode == "off"
    assert slots_mod.parse_settings({"enabled": True}).mode == "off"            # absent
    assert slots_mod.parse_settings({"concurrency": "OFF"}).mode == "off"
    # enforce with a malformed tunable: still enforced, on the default, and reported
    s = slots_mod.parse_settings({"concurrency": "enforce", "concurrency_renew_seconds": "typo",
                                  "concurrency_store_seconds": None})
    assert s.enforced and s.renew_seconds == 30.0 and s.store_seconds == 3.0
    assert s.problems == ("concurrency_renew_seconds='typo'", "concurrency_store_seconds=None")
    # an unknown mode: intent unknown, so scheme requests fail closed
    for bad in ("maybe", "enforced", "on"):
        s = slots_mod.parse_settings({"concurrency": bad})
        assert s.mode == "invalid" and s.applies and not s.enforced, bad
    s = slots_mod.parse_settings({"concurrency": "enforce", "concurrency_renew_seconds": 30,
                                  "concurrency_holder_dead_seconds": 40})
    assert s.enforced and s.holder_dead_seconds == 90 and s.problems == ()


def test_config_loader_reads_the_scheme_section(tmp_path):
    from llm_gateway.config import GatewayConfig
    assert GatewayConfig.__dataclass_fields__["slots"].default_factory().mode == "off"


# ------------------------------------------------------------------ service
def test_second_request_on_the_same_account_and_model_is_429(fake):
    async def go():
        svc = _svc()
        s1 = await svc.acquire(A, "glm-5.3", CHAT, "sglang")
        with pytest.raises(slots_mod.SlotRefused) as e:
            await svc.acquire(A, "glm-5.3", "v1/messages", "sglang")
        assert e.value.status == 429 and e.value.headers() == {"Retry-After": "5"}
        assert "already have a request running" in e.value.detail
        await svc.acquire(A, "qwen3.8-27b-fp8", CHAT, "sglang")      # another model: free
        await svc.acquire(B, "glm-5.3", CHAT, "sglang")              # another account: free
        assert len(s1.request_id) == slots_mod.REQUEST_ID_HEX
        return svc
    svc = _run(go())
    assert svc.counters["acquired"] == 3 and svc.counters["refused"] == 1


def test_an_uncertain_slot_is_still_held_and_says_why(fake):
    async def go():
        svc = _svc()
        s = await svc.acquire(A, "glm-5.3", CHAT, "sglang")
        await s.dispatch("91000.PBS_SERVER", True)
        await s.lost("upstream read failed")
        with pytest.raises(slots_mod.SlotRefused) as e:
            await svc.acquire(A, "glm-5.3", CHAT, "sglang")
        assert e.value.status == 429 and "not been confirmed finished" in e.value.detail
    _run(go())
    assert fake.rows[(A, "glm-5.3")]["state"] == "uncertain"


def test_store_down_or_slow_is_503_never_a_grant(fake):
    async def go(delay, fail):
        fake.delay, fake.fail = delay, fail
        with pytest.raises(slots_mod.SlotRefused) as e:
            await _svc(store_seconds=0.5).acquire(A, "glm-5.3", CHAT, "sglang")
        return e.value.status
    assert _run(go(0.0, {"acquire"})) == 503
    assert _run(go(1.0, set())) == 503


def test_dispatch_is_write_ahead_and_a_failed_mark_sends_nothing(fake):
    async def go():
        svc = _svc()
        s = await svc.acquire(A, "glm-5.3", CHAT, "sglang")
        fake.fail = {"mark_dispatched"}
        with pytest.raises(slots_mod.SlotRefused) as e:
            await s.dispatch("91000.PBS_SERVER", True)
        return svc, s, e.value.status
    svc, s, status = _run(go())
    assert status == 503 and s.state == "released" and fake.rows == {}


def test_a_release_the_store_missed_is_retried_until_it_lands(fake):
    async def go():
        svc = _svc()
        s = await svc.acquire(A, "glm-5.3", CHAT, "sglang")
        await s.dispatch("91000.PBS_SERVER", True)
        fake.fail = {"release"}
        await s.done()
        assert svc._pending and (A, "glm-5.3") in fake.rows      # still held: the conservative side
        await svc.tick()
        assert svc._pending                                       # still failing
        fake.fail = set()
        await svc.tick()
        return svc
    svc = _run(go())
    assert not svc._pending and fake.rows == {}


def test_an_operator_release_fences_the_old_holder(fake):
    async def go():
        svc = _svc()
        s = await svc.acquire(A, "glm-5.3", CHAT, "sglang")
        del fake.rows[(A, "glm-5.3")]                             # operator released it
        s2 = await svc.acquire(A, "glm-5.3", CHAT, "sglang")      # a new request holds it now
        with pytest.raises(slots_mod.SlotRefused) as e:
            await s.dispatch("91000.PBS_SERVER", True)                  # the old one must not be sent
        assert e.value.status == 503
        await s.done()                                            # and cannot free the new one
        return s2
    s2 = _run(go())
    assert fake.rows[(A, "glm-5.3")]["generation"] == s2.generation


def test_shutdown_marks_running_requests_uncertain_and_frees_unsent_ones(fake):
    async def go():
        svc = _svc()
        s1 = await svc.acquire(A, "glm-5.3", CHAT, "sglang")
        await s1.dispatch("91000.PBS_SERVER", True)
        await svc.acquire(B, "glm-5.3", CHAT, "sglang")           # reserved, never sent
        await svc.shutdown()
    _run(go())
    assert fake.rows[(A, "glm-5.3")]["state"] == "uncertain"
    assert fake.rows[(A, "glm-5.3")]["uncertain_reason"] == "gateway_shutdown"
    assert (B, "glm-5.3") not in fake.rows


def test_an_acquire_whose_reply_was_lost_is_removed_not_renewed(fake, monkeypatch):
    """Review of ef032d4, finding 5: the insert committed, its reply never arrived."""
    original = fake.acquire

    async def lost_reply(*a, **kw):
        await original(*a, **kw)
        await asyncio.sleep(10)
    monkeypatch.setattr(S, "acquire", lost_reply)

    async def go():
        svc = _svc(store_seconds=0.5)
        with pytest.raises(slots_mod.SlotRefused) as e:
            await svc.acquire(A, "glm-5.3", CHAT, "sglang")
        assert e.value.status == 503 and not svc._active and len(svc._attempts) == 1
        assert (A, "glm-5.3") in fake.rows                       # the orphan exists
        await svc.tick()
        return svc
    svc = _run(go())
    assert (A, "glm-5.3") not in fake.rows and svc._attempts == []


def test_an_orphan_the_cleanup_cannot_reach_still_ages_out(fake, monkeypatch):
    """Even if the attempt cleanup keeps failing, renewals cover only live requests, so the
    orphan is never refreshed and any gateway's reconcile frees it (it was never sent)."""
    async def go():
        svc = _svc()
        live = await svc.acquire(A, "qwen3.8-27b-fp8", CHAT, "sglang")
        fake.rows[(A, "glm-5.3")] = dict(request_id="o" * 32, generation=99, holder=svc.holder, state="reserved",
                                         route=CHAT, worker=None, renewed=time.monotonic() - 1000,
                                         uncertain_reason=None)
        svc._attempts.append((A, "glm-5.3", "o" * 32))
        fake.fail = {"release_attempt"}
        fake.rows[(A, "qwen3.8-27b-fp8")]["renewed"] -= 1000
        await svc.tick()
        return live
    _run(go())
    assert (A, "glm-5.3") not in fake.rows                        # aged out
    assert (A, "qwen3.8-27b-fp8") in fake.rows                    # the live one was renewed


def test_shutdown_lets_a_running_drain_finish_first(fake):
    async def go():
        svc = _svc()
        s = await svc.acquire(A, "glm-5.3", CHAT, "sglang")
        await s.dispatch("91000.PBS_SERVER", True)

        async def drain():                                        # the engine ends 0.2 s later
            await asyncio.sleep(0.2)
            await s.done("drained")
        svc.spawn(drain())
        await svc.shutdown(wait_seconds=5)
    _run(go())
    assert fake.rows == {}                                        # released, not uncertain


def test_dead_holders_free_unsent_rows_and_make_sent_ones_uncertain(fake):
    async def go():
        other = _svc()
        other.holder = "gw-b"
        s1 = await other.acquire(A, "glm-5.3", CHAT, "sglang")
        await s1.dispatch("91000.PBS_SERVER", True)
        await other.acquire(B, "glm-5.3", CHAT, "sglang")
        for r in fake.rows.values():
            r["renewed"] -= 1000                                  # gw-b stopped renewing
        await _svc().tick()
    _run(go())
    assert fake.rows[(A, "glm-5.3")]["state"] == "uncertain" and (B, "glm-5.3") not in fake.rows


@pytest.mark.parametrize("gone,released", [(True, True), (False, False), (None, False)])
def test_only_a_confirmed_finished_job_releases_an_uncertain_slot(fake, gone, released):
    seen = []

    async def job_gone(jid):
        seen.append(jid)
        return gone

    async def go():
        svc = _svc()
        svc.job_gone = job_gone
        s = await svc.acquire(A, "glm-5.3", CHAT, "sglang")
        await s.dispatch("91000.PBS_SERVER", True)
        await s.lost("upstream read failed")
        await svc.tick()
        return svc
    svc = _run(go())
    assert seen == ["91000"]
    assert ((A, "glm-5.3") not in fake.rows) is released
    assert svc.counters["evidence_released"] == (1 if released else 0)


def test_a_slot_without_job_evidence_does_not_stop_the_others(fake):
    """Integration of v0.6.7 and B2.1 (B4 rerun, 2026-10-27): the PBS reader refuses a
    non-numeric job id with ValueError. That slot stays uncertain; the service pass still
    releases the next slot on evidence and refreshes the counts."""
    async def job_gone(jid):
        if not jid.isdigit():
            raise ValueError("jobid must be numeric")
        return True

    async def go():
        svc = _svc()
        svc.job_gone = job_gone
        bad = await svc.acquire(A, "glm-5.3", CHAT, "sglang")
        await bad.dispatch("not-a-pbs-id", True)
        await bad.lost("upstream read failed")
        ok = await svc.acquire(B, "glm-5.3", CHAT, "sglang")
        await ok.dispatch("91001.PBS_SERVER", True)
        await ok.lost("upstream read failed")
        await svc.tick()
        return svc
    svc = _run(go())
    assert fake.rows[(A, "glm-5.3")]["state"] == "uncertain"
    assert (B, "glm-5.3") not in fake.rows
    assert svc.counters["evidence_released"] == 1 and svc.last_counts is not None


# ------------------------------------------------------------------ carrier
def test_carrier_follows_the_measured_contract():
    assert slots_mod.carrier("sglang", CHAT, False) == ("body", "rid")
    assert slots_mod.carrier("sglang", "v1/completions", True) == ("body", "rid")
    assert slots_mod.carrier("sglang", "v1/messages", True) == ("header", "x-override-rid")
    assert slots_mod.carrier("sglang", "v1/messages", False) is None      # unkeyed: no overrides
    assert slots_mod.carrier("sglang", "v1/responses", True) is None
    assert slots_mod.carrier("vllm", CHAT, True) is None


def test_the_clients_own_rid_is_overwritten(fake):
    s = _run(_svc().acquire(A, "glm-5.3", CHAT, "sglang"))
    body, extra = s.apply_carrier(json.dumps({"rid": "client-chosen", "messages": []}).encode(), CHAT, True)
    assert json.loads(body)["rid"] == s.request_id and extra == {}
    s2 = _run(_svc().acquire(B, "glm-5.3", "v1/messages", "sglang"))
    body, extra = s2.apply_carrier(b'{"messages": []}', "v1/messages", True)
    assert body == b'{"messages": []}' and extra == {"x-override-rid": s2.request_id}


# ------------------------------------------------------------------ proxy
def _json_up(body=b'{"choices": []}', status=200):
    up = _Upstream([body], status=status)
    up.headers = {"content-type": "application/json"}
    return up


def _send_returning(monkeypatch, upstream, sent):
    async def send(self, req, stream=True):
        sent.append({"body": req.content, "headers": dict(req.headers)})
        return upstream
    monkeypatch.setattr(httpx.AsyncClient, "send", send)


def _fwd(keyed=True):
    w = _wi(9)
    w.worker_key = keyed
    return LocalForward(local_port=40009, served_name="glm-5.3", worker=w)


CFG = SimpleNamespace(upstream_request_timeout=5)


def test_proxy_releases_at_the_upstreams_end_and_carries_the_id(fake, monkeypatch, aborts):
    sent = []
    _send_returning(monkeypatch, _Upstream([b"data: {}\n\n", b"data: [DONE]\n\n"]), sent)
    reg, scanner = _proxy_reg(), _Scanner()

    async def go():
        svc = _svc()
        slot = await svc.acquire(A, "glm-5.3", CHAT, "sglang")
        resp = await proxy_mod.proxy_passthrough("POST", "/v1/chat/completions", _fwd(), b'{"rid":"mine"}', {},
                                                 CFG, scanner=scanner, registry=reg, slot=slot)
        chunks = [c async for c in resp.body_iterator]
        await _settle(svc)
        return slot, chunks
    slot, chunks = _run(go())
    assert len(chunks) == 2 and scanner.finished == [200]
    assert fake.rows == {} and slot.state == "released" and reg._inflight == {}
    assert json.loads(sent[0]["body"])["rid"] == slot.request_id and aborts == []
    assert fake.calls[:2] == ["acquire", "mark_dispatched"]       # marked before the send


def test_a_client_that_leaves_gets_its_request_drained_then_released(fake, monkeypatch, aborts):
    class Slow(_Upstream):
        yielded = 0

        async def aiter_raw(self):
            for c in self.chunks:
                await asyncio.sleep(0.01)
                Slow.yielded += 1
                yield c
    up = Slow([b"data: {}\n\n"] * 20 + [b"data: [DONE]\n\n"])
    _send_returning(monkeypatch, up, [])
    reg, scanner = _proxy_reg(), _Scanner()
    released_after = []
    real_release = fake.release

    async def release(*a):                                        # how far the engine had got
        released_after.append(Slow.yielded)
        return await real_release(*a)
    monkeypatch.setattr(S, "release", release)

    async def go():
        svc = _svc()
        slot = await svc.acquire(A, "glm-5.3", CHAT, "sglang")
        resp = await proxy_mod.proxy_passthrough("POST", "/v1/chat/completions", _fwd(), b"{}", {}, CFG,
                                                 scanner=scanner, registry=reg, slot=slot)
        it = resp.body_iterator
        await it.__anext__()
        await it.aclose()                                         # the client is gone
        assert (A, "glm-5.3") in fake.rows                        # still held while the engine works
        await _settle(svc)
        return svc, slot
    svc, slot = _run(go())
    assert scanner.finished == [499] and aborts == [slot.request_id]
    assert fake.rows == {} and svc.counters["drains"] == 1 and reg._inflight == {}
    assert released_after == [len(up.chunks)]                     # only after the engine's last chunk


@pytest.mark.parametrize("ctype,chunks,complete", [
    ("text/event-stream", [b'data: {"choices":[{"delta":{"content":"partial"},"finish_reason":null}]}\n\n'], False),
    ("text/event-stream", [b'data: {"choices":[]}\n\n', b"data: [DONE]\n\n"], True),
    ("text/event-stream; charset=utf-8", [b"data: [DO", b"NE]\r\n\r\n"], True),           # split, CRLF
    ("text/event-stream", [b'event: message_stop\ndata: {"type":"message_stop"}'], True),   # no final newline
    ("text/event-stream", [b'event: response.completed\ndata: {"type":"response.completed"}\n\n'], True),
    ("text/event-stream", [b'event: error\ndata: {"type":"error"}\n\n'], False),          # not evidence
    ("text/event-stream", [b'data: {"type":"content_block_delta"}\n\n'], False),
    ("application/json", [b'{"choices": [', b'{"finish_reason": "stop"}]}'], True),
    ("application/json", [b'{"choices": [{"finish_reason"'], False),                         # truncated
    ("application/json", [b'{"object":"error","code":400}'], True),                           # an answer
    (None, [b""], False),
])
def test_engine_end_needs_the_protocols_terminal_evidence(ctype, chunks, complete):
    end = proxy_mod._EngineEnd(ctype)
    for c in chunks:
        end.feed(c)
    assert end.complete() is complete


def test_http_eof_without_a_terminal_event_keeps_the_slot(fake, monkeypatch, aborts):
    """Review of ef032d4, finding 1: a partial stream that ends cleanly is not completion."""
    _send_returning(monkeypatch, _Upstream(
        [b'data: {"choices":[{"delta":{"content":"partial"},"finish_reason":null}]}\n\n']), [])

    async def go():
        svc = _svc()
        slot = await svc.acquire(A, "glm-5.3", CHAT, "sglang")
        resp = await proxy_mod.proxy_passthrough("POST", "/v1/chat/completions", _fwd(), b'{"stream":true}', {},
                                                 CFG, scanner=_Scanner(), registry=_proxy_reg(), slot=slot)
        _ = [c async for c in resp.body_iterator]
        await _settle(svc)
        return slot
    slot = _run(go())
    assert slot.state == "uncertain" and fake.rows[(A, "glm-5.3")]["state"] == "uncertain"


def test_an_engine_error_answer_is_a_completion(fake, monkeypatch):
    _send_returning(monkeypatch, _json_up(b'{"object":"error","message":"bad request","code":400}', 400), [])

    async def go():
        svc = _svc()
        slot = await svc.acquire(A, "glm-5.3", CHAT, "sglang")
        resp = await proxy_mod.proxy_passthrough("POST", "/v1/chat/completions", _fwd(), b"{}", {}, CFG,
                                                 scanner=_Scanner(), registry=_proxy_reg(), slot=slot)
        _ = [c async for c in resp.body_iterator]
        await _settle(svc)
    _run(go())
    assert fake.rows == {}


@pytest.mark.parametrize("ctype,wire", [
    ("text/event-stream", b'data: {"choices":[{"finish_reason":"stop","delta":{}}]}\n\ndata: [DONE]\n\n'),
    ("text/event-stream", b'event: message_stop\ndata: {"type":"message_stop"}\n\n'),
    ("application/json", b'{"choices":[{"finish_reason":"stop","message":{"content":"done"}}]}'),
])
def test_a_read_failure_after_the_engines_terminal_evidence_releases(fake, monkeypatch, ctype, wire):
    """Review of 9e1f47d: confirmed completion survives a later transport failure; the
    failure still reaches the client and the accounting."""
    up = _Upstream([wire, b"unread"], fail_after=1)
    up.headers = {"content-type": ctype}
    _send_returning(monkeypatch, up, [])
    scanner = _Scanner()

    async def go():
        svc = _svc()
        slot = await svc.acquire(A, "glm-5.3", CHAT, "sglang")
        resp = await proxy_mod.proxy_passthrough("POST", "/v1/chat/completions", _fwd(), b'{"stream":true}', {},
                                                 CFG, scanner=scanner, registry=_proxy_reg(), slot=slot)
        with pytest.raises(httpx.ReadError):
            _ = [c async for c in resp.body_iterator]
        await _settle(svc)
        return slot
    slot = _run(go())
    assert slot.state == "released" and fake.rows == {} and scanner.finished == [502]


def test_a_read_failure_leaves_the_slot_uncertain(fake, monkeypatch, aborts):
    _send_returning(monkeypatch, _Upstream([b"data: {}\n\n", b"data: {}\n\n"], fail_after=1), [])
    reg, scanner = _proxy_reg(), _Scanner()

    async def go():
        svc = _svc()
        slot = await svc.acquire(A, "glm-5.3", CHAT, "sglang")
        resp = await proxy_mod.proxy_passthrough("POST", "/v1/chat/completions", _fwd(), b"{}", {}, CFG,
                                                 scanner=scanner, registry=reg, slot=slot)
        with pytest.raises(httpx.ReadError):
            async for _ in resp.body_iterator:
                pass
        await _settle(svc)
    _run(go())
    assert scanner.finished == [502] and fake.rows[(A, "glm-5.3")]["state"] == "uncertain"


@pytest.mark.parametrize("exc,status,state", [
    (httpx.ConnectError("refused"), 502, None),                   # never reached the worker: released
    (httpx.ConnectTimeout("slow"), 504, None),
    (httpx.ReadTimeout("no answer"), 502, "uncertain"),           # may be running: held
])
def test_failures_before_the_answer(fake, monkeypatch, exc, status, state):
    async def send(self, req, stream=True):
        raise exc
    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    reg = _proxy_reg()

    async def go():
        svc = _svc()
        slot = await svc.acquire(A, "glm-5.3", CHAT, "sglang")
        with pytest.raises(HTTPException) as e:
            await proxy_mod.proxy_passthrough("POST", "/v1/chat/completions", _fwd(), b"{}", {}, CFG,
                                              scanner=_Scanner(), registry=reg, slot=slot)
        await _settle(svc)
        return e.value.status_code
    assert _run(go()) == status
    assert (fake.rows.get((A, "glm-5.3")) or {}).get("state") == state
    assert reg._inflight == {}


def test_a_failed_dispatch_mark_never_sends(fake, monkeypatch):
    sent = []
    _send_returning(monkeypatch, _Upstream([b"data: [DONE]\n\n"]), sent)

    async def go():
        svc = _svc()
        slot = await svc.acquire(A, "glm-5.3", CHAT, "sglang")
        fake.fail = {"mark_dispatched"}
        with pytest.raises(HTTPException) as e:
            await proxy_mod.proxy_passthrough("POST", "/v1/chat/completions", _fwd(), b"{}", {}, CFG,
                                              scanner=_Scanner(), registry=_proxy_reg(), slot=slot)
        return e.value
    e = _run(go())
    assert e.status_code == 503 and e.headers == {"Retry-After": "5"}
    assert sent == [] and fake.rows == {}


@pytest.mark.parametrize("dispatch_delay", [0, 0.15])
def test_cancelled_during_the_send_is_settled_from_the_answer(fake, monkeypatch, aborts, dispatch_delay):
    gate = {}

    async def send(self, req, stream=True):
        gate["entered"].set()
        await gate["ev"].wait()                                   # the engine is still generating
        return _json_up()
    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    original_dispatch = S.mark_dispatched
    async def delayed_dispatch(*args, **kwargs):
        await asyncio.sleep(dispatch_delay)
        return await original_dispatch(*args, **kwargs)
    monkeypatch.setattr(S, "mark_dispatched", delayed_dispatch)
    reg = _proxy_reg()

    async def go():
        gate["ev"], gate["entered"] = asyncio.Event(), asyncio.Event()
        svc = _svc()
        slot = await svc.acquire(A, "glm-5.3", CHAT, "sglang")
        t = asyncio.ensure_future(proxy_mod.proxy_passthrough(
            "POST", "/v1/chat/completions", _fwd(), b"{}", {}, CFG, scanner=_Scanner(), registry=reg, slot=slot))
        try:
            await bounded(gate["entered"].wait(), "upstream send entered")
            t.cancel()                                                # the client gave up waiting
            with pytest.raises(asyncio.CancelledError):
                await bounded(t, "client cancellation returned")
            assert fake.rows[(A, "glm-5.3")]["state"] == "dispatched"
            gate["ev"].set()                                          # the answer arrives later
            await _settle(svc)
        finally:
            gate["ev"].set()
            if not t.done():
                t.cancel()
            await bounded(asyncio.gather(t, return_exceptions=True), "request cleanup")
            await _settle(svc)
        return slot
    slot = _run(go())
    assert fake.rows == {} and slot.state == "released" and aborts == [slot.request_id]
    assert reg._inflight == {}


@pytest.mark.parametrize("exc,state", [(httpx.ConnectError("refused"), None),
                                       (httpx.ReadTimeout("no answer"), "uncertain")])
def test_cancelled_during_a_send_that_then_fails(fake, monkeypatch, exc, state):
    gate = {}

    async def send(self, req, stream=True):
        gate["entered"].set()
        await gate["ev"].wait()
        raise exc
    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    reg = _proxy_reg()

    async def go():
        gate["ev"], gate["entered"] = asyncio.Event(), asyncio.Event()
        svc = _svc()
        slot = await svc.acquire(A, "glm-5.3", CHAT, "sglang")
        t = asyncio.ensure_future(proxy_mod.proxy_passthrough(
            "POST", "/v1/chat/completions", _fwd(), b"{}", {}, CFG, scanner=_Scanner(), registry=reg, slot=slot))
        try:
            await bounded(gate["entered"].wait(), "upstream send entered")
            t.cancel()
            with pytest.raises(asyncio.CancelledError):
                await bounded(t, "client cancellation returned")
            gate["ev"].set()
            await _settle(svc)
        finally:
            gate["ev"].set()
            if not t.done():
                t.cancel()
            await bounded(asyncio.gather(t, return_exceptions=True), "request cleanup")
            await _settle(svc)
    _run(go())
    assert (fake.rows.get((A, "glm-5.3")) or {}).get("state") == state
    assert reg._inflight == {}


def test_legacy_requests_never_touch_the_store(fake, monkeypatch):
    _send_returning(monkeypatch, _Upstream([b"data: [DONE]\n\n"]), [])

    async def go():
        resp = await proxy_mod.proxy_passthrough("POST", "/v1/chat/completions", _fwd(), b"{}", {}, CFG,
                                                 scanner=_Scanner(), registry=_proxy_reg())
        return [c async for c in resp.body_iterator]
    assert _run(go()) == [b"data: [DONE]\n\n"] and fake.calls == []


# ------------------------------------------------------------------ cold start
def _coldstart(monkeypatch, phases, upstream=None):
    reg = _proxy_reg()

    async def ensure_ready_iter(spec, group):
        for p in phases:
            yield p
    monkeypatch.setattr(reg, "ensure_ready_iter", ensure_ready_iter)
    monkeypatch.setattr(reg, "cold_start_seconds", lambda *a: 60)
    if upstream is not None:
        _send_returning(monkeypatch, upstream, [])
    return reg


def test_a_failed_boot_releases_the_reserved_slot(fake, monkeypatch):
    reg = _coldstart(monkeypatch, [("booting", None), ("failed", None)])
    spec = SimpleNamespace(served_name="glm-5.3")

    async def go():
        svc = _svc()
        slot = await svc.acquire(A, "glm-5.3", CHAT, "sglang")
        resp = await proxy_mod.proxy_with_coldstart_sse("POST", "/v1/chat/completions", spec, reg, b"{}", {}, CFG,
                                                        scanner=_Scanner(), slot=slot)
        out = b"".join([c async for c in resp.body_iterator])
        await _settle(svc)
        return out
    assert b"boot_failed" in _run(go()) and fake.rows == {}


def test_a_coldstart_stream_releases_at_its_end(fake, monkeypatch, aborts):
    fwd = _fwd()
    reg = _coldstart(monkeypatch, [("booting", None), ("ready", fwd)],
                     _Upstream([b"data: {}\n\n", b"data: [DONE]\n\n"]))
    spec, scanner = SimpleNamespace(served_name="glm-5.3"), _Scanner()

    async def go():
        svc = _svc()
        slot = await svc.acquire(A, "glm-5.3", CHAT, "sglang")
        resp = await proxy_mod.proxy_with_coldstart_sse("POST", "/v1/chat/completions", spec, reg, b"{}", {}, CFG,
                                                        scanner=scanner, slot=slot)
        out = b"".join([c async for c in resp.body_iterator])
        await _settle(svc)
        return out
    assert b"data: [DONE]" in _run(go())
    assert fake.rows == {} and scanner.finished == [200] and reg._inflight == {}


# ------------------------------------------------------------------ handler
from test_rbac import client, hdr, test_env  # noqa: E402,F401 (fixtures)
from test_scheme_b1 import scheme_client, _row  # noqa: E402,F401 (fixtures)


@pytest.fixture
def slot_app(scheme_client, fake, monkeypatch):
    from llm_gateway import scheme as sch
    env = scheme_client
    tok_a, tok_a2, tok_b = sch.new_token(), sch.new_token(), sch.new_token()
    env.reader.rows = [_row(tok_a, account=A), _row(tok_a2, account=A, username="alice"),
                       _row(tok_b, account=B, username="bob")]
    env.reader.rev += 1
    _run(env.cache.refresh())
    env.cfg.slots = slots_mod.SlotSettings(mode="enforce")
    env.app.state.slots = _svc()
    import dataclasses                                            # B2.2: open the routes these tests use
    from llm_gateway.priority import parse_settings as parse_priority
    env.cfg.models["glm-5.2"] = dataclasses.replace(
        env.cfg.models["glm-5.2"], scheme_routes=("v1/chat/completions", "v1/messages"))
    env.cfg.priority = parse_priority({"mode": "enforce", "groups": ["gateway-admin", "scheme-users"], "models": ["glm-5.2"]})
    env.app.state.priority.local_read_ok()                       # history readiness (no shared history here)
    reg = env.app.state.registry
    fwd = _fwd()
    fwd.worker.priority_scheduling = True

    async def find_ready(served, group, shared=None):
        return fwd.worker

    async def open_forward(served, worker):
        return fwd
    monkeypatch.setattr(reg, "find_ready", find_ready)
    monkeypatch.setattr(reg, "_open_forward", open_forward)
    _send_returning(monkeypatch, _json_up(), [])
    return SimpleNamespace(env=env, a=tok_a, a2=tok_a2, b=tok_b, fwd=fwd)


def _chat(c, tok):
    return c.post("/v1/chat/completions", headers=hdr(tok), json={"model": "glm-5.2", "messages": []})


def test_handler_one_request_per_account_and_model(slot_app, fake):
    c = slot_app.env.c
    fake.rows[(A, "glm-5.2")] = dict(request_id="x" * 32, generation=99, holder="gw-b", state="dispatched",
                                     route=CHAT, worker="91000.PBS_SERVER", renewed=time.monotonic(), uncertain_reason=None)
    r = _chat(c, slot_app.a2)                                     # another token of the same account
    assert r.status_code == 429 and r.headers["retry-after"] == "5"
    assert _chat(c, slot_app.b).status_code == 200                # another account
    del fake.rows[(A, "glm-5.2")]
    assert _chat(c, slot_app.a).status_code == 200
    _run(_settle(slot_app.env.app.state.slots))
    assert fake.rows == {}


def test_handler_invalid_config_refuses_scheme_requests_only(slot_app, fake, test_env):
    slot_app.env.cfg.slots = slots_mod.parse_settings({"concurrency": "enforced"})   # a typo of the mode
    r = _chat(slot_app.env.c, slot_app.a)
    assert r.status_code == 503 and "configuration is invalid" in r.json()["detail"]
    legacy = slot_app.env.c.post("/v1/chat/completions", headers=hdr(test_env["tokens"]["member"]),
                                 json={"model": "glm-5.2", "messages": []})
    assert legacy.status_code == 200 and fake.calls == []


def test_handler_cancel_before_the_answer_hands_settlement_to_the_background(slot_app, fake, monkeypatch, aborts):
    """Review of ef032d4, finding 4: the handler must not mark the slot uncertain after the
    proxy moved the exchange to a background task; the confirmed answer releases it."""
    from starlette.requests import Request
    env = slot_app.env
    endpoint = next(r.endpoint for r in env.app.routes if getattr(r, "path", "") == "/v1/chat/completions")

    async def go():
        sent, answer = asyncio.Event(), asyncio.Event()

        async def send(self, req, stream=True):
            sent.set()
            await answer.wait()
            return _json_up(b'{"choices":[{"finish_reason":"stop","message":{"content":"done"}}]}')
        monkeypatch.setattr(httpx.AsyncClient, "send", send)

        async def receive():
            return {"type": "http.request", "more_body": False,
                    "body": json.dumps({"model": "glm-5.2", "messages": []}).encode()}
        req = Request({"type": "http", "method": "POST", "path": "/v1/chat/completions", "app": env.app,
                       "headers": [(b"authorization", ("Bearer " + slot_app.a).encode()),
                                   (b"content-type", b"application/json")], "state": {}}, receive)
        task = asyncio.create_task(endpoint(req))
        await asyncio.wait_for(sent.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0)
        assert fake.rows[(A, "glm-5.2")]["state"] == "dispatched"   # held, not uncertain
        answer.set()
        await _settle(env.app.state.slots)
    _run(go())
    assert fake.rows == {}


def test_handler_enforce_without_a_service_is_503(slot_app):
    slot_app.env.app.state.slots = None
    r = _chat(slot_app.env.c, slot_app.a)
    assert r.status_code == 503 and r.headers["retry-after"] == "5"


def test_handler_off_and_legacy_never_touch_the_store(slot_app, fake, test_env):
    slot_app.env.cfg.slots = slots_mod.SlotSettings(mode="off")
    assert _chat(slot_app.env.c, slot_app.a).status_code == 200
    slot_app.env.cfg.slots = slots_mod.SlotSettings(mode="enforce")
    r = slot_app.env.c.post("/v1/chat/completions", headers=hdr(test_env["tokens"]["member"]),
                            json={"model": "glm-5.2", "messages": []})
    assert r.status_code == 200 and fake.calls == []


def test_count_tokens_takes_no_slot(slot_app, fake):
    slot_app.env.c.post("/v1/messages/count_tokens", headers=hdr(slot_app.a),
                        json={"model": "glm-5.2", "messages": []})
    assert "acquire" not in fake.calls


def test_me_slots_shows_only_the_callers_own(slot_app, fake):
    c = slot_app.env.c
    for acct in (A, B):
        fake.rows[(acct, "glm-5.2")] = dict(request_id="y" * 32, generation=7, holder="gw-b", state="uncertain",
                                            route=CHAT, worker="91000.PBS_SERVER", renewed=time.monotonic(),
                                            uncertain_reason="holder_lost")
    got = c.get("/v1/me/slots", headers=hdr(slot_app.a)).json()
    assert got["mode"] == "enforce" and len(got["slots"]) == 1
    assert set(got["slots"][0]) == {"model", "state", "route", "request_id", "age_seconds", "uncertain_reason"}
    assert c.get("/health").json()["scheme_slots"]["mode"] == "enforce"
