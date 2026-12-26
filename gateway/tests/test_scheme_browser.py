"""Phase B (B1): the registration flow in a real browser (headless Chrome over CDP, the real
page and app on a loopback port; cluster and store replaced as in test_scheme_b1).

  register   the policy must be accepted; the code and the per-cluster commands appear;
             "check" issues the token, shown ONCE, with the account tab and an L2 session
  once       after a reload the token is nowhere on the page; nothing is kept in
             localStorage / sessionStorage; the session cookie is HttpOnly
  refusal    a proof from a different account shows the message and no token
"""
import json
import threading
import time
import urllib.request

import pytest

from test_rbac import client, hdr, test_env  # noqa: F401 (fixtures)
from test_scheme_b1 import _proof, _wire_store, scheme_client  # noqa: F401 (fixtures)
from test_v042_browser import CHROME, VISIBLE, Browser, _free_port, browser, ws_connect  # noqa: F401

pytestmark = pytest.mark.skipif(not CHROME or ws_connect is None, reason="needs Chrome and websockets")


@pytest.fixture
def served_scheme(scheme_client, monkeypatch):
    import uvicorn
    _wire_store(monkeypatch, scheme_client)
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(scheme_client.app, host="127.0.0.1", port=port, lifespan="off",
                                           log_level="warning"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    for _ in range(100):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/portal", timeout=1)
            break
        except Exception:
            time.sleep(0.05)
    yield f"http://127.0.0.1:{port}", scheme_client
    server.should_exit = True
    t.join(5)


def test_registration_in_a_real_browser(served_scheme, browser):
    url, env = served_scheme
    browser.goto(url + "/portal")
    browser.wait(VISIBLE % "reg")
    assert "v1" in browser.js("document.getElementById('aup-ver').textContent")
    # the policy must be accepted first
    browser.js("document.getElementById('reg-user').value = 'alice'; regStart(new Event('submit', {cancelable: true}))")
    browser.wait("document.getElementById('reg-err').textContent.includes('accept the policy')")
    browser.js("document.getElementById('aup-ok').checked = true; regStart(new Event('submit', {cancelable: true}))")
    browser.wait(VISIBLE % "reg-step2")
    cmds = browser.js("document.getElementById('reg-cmds').textContent")
    assert "install -m 600 /dev/null /scratch/x/llmgw-enrol/" in cmds and "# cluster1" in cmds
    browser.js("regVerify()")
    browser.wait(VISIBLE % "newtok")
    tok = browser.js("document.getElementById('newtok-v').textContent")
    assert tok.startswith("lgu_") and len(tok) == 36
    assert browser.js(VISIBLE % "app") and browser.js(VISIBLE % "tab-account")
    assert browser.js("document.getElementById('mode-pill').textContent") == "scheme account"
    assert not browser.js(VISIBLE % "reg-step2")
    assert browser.js("document.cookie") == ""                                  # HttpOnly
    assert browser.js("Object.keys(localStorage).length + Object.keys(sessionStorage).length") == 0
    # the token works on the API
    import httpx
    assert httpx.get(url + "/v1/models", headers=hdr(tok)).status_code == 200
    # shown once: a reload never shows it again, the session survives
    browser.goto(url + "/portal")
    browser.wait(VISIBLE % "app")
    assert not browser.js(VISIBLE % "newtok")
    assert tok not in browser.js("document.documentElement.outerHTML")
    browser.js("showTab('account')")
    browser.wait("document.getElementById('acct').textContent.length > 0 || "
                 "document.getElementById('banner').textContent.length > 0")


def test_wrong_owner_proof_shows_the_reason_and_no_token(served_scheme, browser):
    url, env = served_scheme
    env.probe.proof = _proof(owner="mallory")
    browser.goto(url + "/portal")
    browser.wait(VISIBLE % "reg")
    browser.js("document.getElementById('aup-ok').checked = true; document.getElementById('reg-user').value = 'alice';"
               "regStart(new Event('submit', {cancelable: true}))")
    browser.wait(VISIBLE % "reg-step2")
    browser.js("regVerify()")
    browser.wait("document.getElementById('reg-msg').textContent.includes('different account')")
    assert not browser.js(VISIBLE % "newtok") and not browser.js(VISIBLE % "app")


def test_token_stays_on_screen_when_the_session_cannot_be_created(served_scheme, browser, monkeypatch):
    """Review of 7f2d5a1, finding 5: the token is committed; the page shows it first and
    keeps it even though no portal session could be opened."""
    import sqlite3
    url, env = served_scheme

    def broken(*a, **k):
        raise sqlite3.OperationalError("database is locked")
    monkeypatch.setattr(env.app.state.portal_sessions, "create", broken)
    browser.goto(url + "/portal")
    browser.wait(VISIBLE % "reg")
    browser.js("document.getElementById('aup-ok').checked = true; document.getElementById('reg-user').value = 'alice';"
               "regStart(new Event('submit', {cancelable: true}))")
    browser.wait(VISIBLE % "reg-step2")
    browser.js("regVerify()")
    browser.wait(VISIBLE % "newtok")
    assert browser.js("document.getElementById('newtok-v').textContent").startswith("lgu_")
    assert "could not sign you in" in browser.js("document.getElementById('newtok-warn').textContent")
    assert not browser.js(VISIBLE % "app")


def _policy(version, body):
    import hashlib
    return {"version": version, "sha256": hashlib.sha256(body.encode()).hexdigest(), "body": body}


def _register(browser, url):
    browser.goto(url + "/portal")
    browser.wait(VISIBLE % "reg")
    browser.js("document.getElementById('aup-ok').checked = true; document.getElementById('reg-user').value = 'alice';"
               "regStart(new Event('submit', {cancelable: true}))")
    browser.wait(VISIBLE % "reg-step2")
    # not awaited (Runtime.evaluate awaits a returned promise): the test acts meanwhile
    browser.js("window.__reg = regVerify(); 0")


def test_sign_out_during_the_first_refresh_erases_the_new_token(served_scheme, browser):
    """Review of 22cebfa, finding 1: the person signs out while registration still waits
    for the first dashboard refresh. The token must be gone, and stay gone after that
    refresh finishes."""
    import asyncio as aio
    url, env = served_scheme
    good = env.app.state.portal_status

    async def slow(ctx):
        await aio.sleep(2.0)
        return good(ctx)
    env.app.state.portal_status = slow
    _register(browser, url)
    browser.wait(VISIBLE % "newtok")
    browser.wait(VISIBLE % "app")                            # signed in; status still loading
    assert browser.js("document.getElementById('models').textContent") == ""     # the refresh is pending
    browser.js("logout(false)")
    browser.wait(VISIBLE % "login")
    assert not browser.js(VISIBLE % "newtok")
    browser.js("window.__reg")                               # let the registration finish
    time.sleep(2.5)                                          # the slow refresh has answered by now
    assert not browser.js(VISIBLE % "newtok") and browser.js("document.getElementById('newtok-v').textContent") == ""
    assert not browser.js(VISIBLE % "app")


def test_failed_automatic_sign_in_keeps_the_token(served_scheme, browser, monkeypatch):
    """The other side of finding 1: the SAME registration's automatic sign-in fails (the
    session cannot be read back) and the person did nothing else: the token is shown."""
    url, env = served_scheme
    monkeypatch.setattr(env.app.state.portal_sessions, "get", lambda *a, **k: None)
    _register(browser, url)
    browser.wait(VISIBLE % "login")
    browser.wait("document.getElementById('newtok-warn').textContent.includes('Signing in to the portal failed')")
    assert browser.js(VISIBLE % "newtok")
    assert browser.js("document.getElementById('newtok-v').textContent").startswith("lgu_")
    # a later explicit sign-in attempt erases it
    browser.js("document.getElementById('tok').value = 'lgu_wrong'; login(new Event('submit', {cancelable: true}))")
    browser.wait("!" + (VISIBLE % "newtok"))


def test_policy_acceptance_always_uses_the_current_version(served_scheme, browser, monkeypatch):
    """Review of 22cebfa, finding 3: the page cached v1; v2 came in force; then v3 while
    the prompt was open. The prompt shows the version in force when shown, and a version
    conflict re-reads it instead of resubmitting a retired one."""
    from llm_gateway import scheme as sch
    from llm_gateway.db import scheme as store
    from test_scheme_b1 import _row, _run
    url, env = served_scheme
    current = _policy("v1", "policy one")

    async def active(dsn):
        return dict(current)
    submitted = []

    async def accept(dsn, account_id, version, sha256, *, actor):
        submitted.append(version)
        if (version, sha256) != (current["version"], current["sha256"]):
            raise store.SchemeRefused("aup_not_in_force")
        env.reader.rows = [dict(r, susp_aup=None) for r in env.reader.rows]
        env.reader.rev += 1
    monkeypatch.setattr(store, "active_aup", active)
    monkeypatch.setattr(store, "accept_aup", accept)
    tok = sch.new_token()
    env.reader.rows = [_row(tok, account="acc-6", username="fay", aup="policy v2 not yet accepted")]
    env.reader.rev += 1
    _run(env.cache.refresh())
    browser.goto(url + "/portal")
    browser.wait(VISIBLE % "reg")
    assert browser.js("document.getElementById('aup-ver').textContent") == "v1"      # cached v1
    current.update(_policy("v2", "policy two"))
    browser.js(f"document.getElementById('tok').value = {json.dumps(tok)}; login(new Event('submit', {{cancelable: true}}))")
    browser.wait(VISIBLE % "policy")
    assert browser.js("document.getElementById('policy-ver').textContent") == "v2"   # fetched, not cached
    current.update(_policy("v3", "policy three"))
    browser.js("acceptPolicy()")
    browser.wait("document.getElementById('policy-msg').textContent.includes('updated again')")
    assert browser.js("document.getElementById('policy-ver').textContent") == "v3"
    browser.js("acceptPolicy()")
    browser.wait("!" + (VISIBLE % "policy"))
    assert submitted == ["v2", "v3"]                                                # v2 never resubmitted


def test_replacement_shows_the_new_policy_text_and_binds_acceptance_to_it(served_scheme, browser, monkeypatch):
    """Review of 6b3704d: v2 comes in force after the person signed in. "Replace my token"
    must render v2's TEXT, require ticking acceptance, and submit v2's version and hash."""
    from llm_gateway.db import scheme as store
    url, env = served_scheme
    _register(browser, url)                                  # signed in under v1
    browser.js("window.__reg")
    browser.wait(VISIBLE % "app")
    v2 = _policy("v2", "policy two: the updated text")

    async def active(dsn):
        return dict(v2)
    monkeypatch.setattr(store, "active_aup", active)
    seen = []
    real = store.complete_enrolment

    async def spy(dsn, **kw):
        seen.append(kw)
        return await real(dsn, **kw)
    monkeypatch.setattr(store, "complete_enrolment", spy)
    browser.js("showTab('account')")
    browser.js("regReplace()")
    browser.wait(VISIBLE % "replace-pane")
    assert browser.js("document.getElementById('rep-ver').textContent") == "v2"
    assert "the updated text" in browser.js("document.getElementById('rep-body').textContent")
    assert not browser.js("document.getElementById('rep-ok').checked")
    browser.js("regReplaceGo()")                              # not accepted yet: nothing starts
    browser.wait("document.getElementById('rep-msg').textContent.includes('accept the policy first')")
    assert not browser.js(VISIBLE % "reg-step2")
    browser.js("document.getElementById('rep-ok').checked = true; regReplaceGo()")
    browser.wait(VISIBLE % "reg-step2")
    assert "Prove your cluster login to replace" in browser.js("document.getElementById('reg-step2-title').textContent")
    browser.js("regVerify()")
    browser.wait(VISIBLE % "newtok")
    assert len(seen) == 1 and (seen[0]["aup_version"], seen[0]["aup_sha256_"]) == ("v2", v2["sha256"])
    assert seen[0]["expected_account_id"] == "acc-1"


def test_a_policy_whose_text_does_not_match_its_hash_is_never_offered(served_scheme, browser, monkeypatch):
    from llm_gateway.db import scheme as store
    url, env = served_scheme
    _register(browser, url)
    browser.js("window.__reg")
    browser.wait(VISIBLE % "app")
    bad = dict(_policy("v2", "policy two"), body="a different text")

    async def active(dsn):
        return dict(bad)
    monkeypatch.setattr(store, "active_aup", active)
    browser.js("showTab('account'); regReplace()")
    browser.wait("document.getElementById('acct-msg').textContent.includes('not open')")
    assert not browser.js(VISIBLE % "replace-pane")


def test_no_policy_is_offered_where_the_browser_cannot_check_its_hash(served_scheme, browser):
    """Review of 88f9aee (non-blocking, taken): without SubtleCrypto (plain HTTP from
    another host) the page cannot verify the text against its hash, so it offers no
    policy to accept: registration stays hidden."""
    url, _env = served_scheme
    browser.cmd("Page.addScriptToEvaluateOnNewDocument",
                source="Object.defineProperty(Crypto.prototype, 'subtle', {get: () => undefined});")
    browser.goto(url + "/portal")
    browser.wait("typeof SCHEME !== 'undefined' && SCHEME !== null")
    time.sleep(0.3)
    assert browser.js("window.crypto.subtle === undefined")
    assert not browser.js(VISIBLE % "reg")
    assert browser.js("boundPolicy(SCHEME.aup)") is None
