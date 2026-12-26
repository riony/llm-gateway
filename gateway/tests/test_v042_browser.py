"""v0.4.2 portal: the browser gate (review of a5881e8). Headless Chrome drives the REAL
page served by the REAL app (uvicorn on a loopback port, the test fixture's tokens and
mocked cluster) over the DevTools protocol. Skipped where Chrome or websockets is absent;
CI runs it on the test jobs (Chrome is on the ubuntu runners).

  login       the token is posted once, the page shows the models and the usage
  failure     when the APIs fail the last data stays on screen, visibly disconnected,
              and the displayed snapshot age keeps advancing on the browser clock
  recovery    a working refresh clears the warning
  revocation  a revoked token ends the session: the page returns to sign-in
  logout      a failed sign-out is reported, not shown as success; a good one signs out
"""
import json
import os
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import urllib.request

import pytest

from test_rbac import client, hdr, test_env  # noqa: F401 (fixtures)

CHROME = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
try:
    from websockets.sync.client import connect as ws_connect
except Exception:                                   # pragma: no cover
    ws_connect = None
pytestmark = pytest.mark.skipif(not CHROME or ws_connect is None, reason="needs Chrome and websockets")


def _free_port() -> int:
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


@pytest.fixture
def served(client, test_env):
    """The fixture app on a real loopback port (lifespan already ran under TestClient)."""
    import uvicorn
    test_env["cfg"].portal_sessions_db = str(test_env["tmpdir"] / "portal-sessions.db")
    port = _free_port()
    cfg = uvicorn.Config(client.app, host="127.0.0.1", port=port, lifespan="off", log_level="warning")
    server = uvicorn.Server(cfg)
    t = threading.Thread(target=server.run, daemon=True); t.start()
    for _ in range(100):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/portal", timeout=1); break
        except Exception:
            time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    t.join(5)


class Browser:
    # CI runners sometimes need well over 10 s to bring a cold Chrome's DevTools endpoint up
    # ("chrome did not start" three times on 2026-10-19/20, a different test each time):
    # wait up to START_SECONDS, and relaunch once (fresh port and profile) if it exits or
    # never answers.
    START_SECONDS = 30.0
    ATTEMPTS = 2

    def __init__(self):
        page = None
        for attempt in range(1, self.ATTEMPTS + 1):
            self.port = _free_port()
            self.profile = tempfile.mkdtemp(prefix="llmgw-chrome-")
            # Inside scripts/dev/pytest-isolated Chrome's own sandbox cannot nest in bubblewrap's
            # user namespace (Ubuntu's AppArmor userns restriction), so it runs without it there;
            # it only loads about:blank and the tests' local server.
            nosandbox = ["--no-sandbox"] if os.environ.get("LLMGW_TEST_ISOLATED") == "1" else []
            self.proc = subprocess.Popen([CHROME, "--headless=new", f"--remote-debugging-port={self.port}",
                                          f"--user-data-dir={self.profile}", "--no-first-run",
                                          "--no-default-browser-check", "--disable-gpu", "--window-size=1200,900",
                                          *nosandbox, "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            deadline = time.monotonic() + self.START_SECONDS
            while time.monotonic() < deadline and self.proc.poll() is None:
                try:
                    tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{self.port}/json", timeout=1))
                    page = next(x for x in tabs if x.get("type") == "page")
                    break
                except Exception:
                    time.sleep(0.1)
            if page is not None:
                break
            self.proc.kill()
            self.proc.wait()
            shutil.rmtree(self.profile, ignore_errors=True)
        if page is None:
            raise RuntimeError(f"chrome did not start ({self.ATTEMPTS} attempts, {self.START_SECONDS:.0f} s each)")
        self.ws = ws_connect(page["webSocketDebuggerUrl"], max_size=2 ** 24)
        self.n = 0
        self.cmd("Page.enable"); self.cmd("Runtime.enable")

    def cmd(self, method, **params):
        self.n += 1
        self.ws.send(json.dumps({"id": self.n, "method": method, "params": params}))
        while True:
            msg = json.loads(self.ws.recv(timeout=20))
            if msg.get("id") == self.n:
                if "error" in msg:
                    raise RuntimeError(msg["error"])
                return msg.get("result", {})

    def goto(self, url):
        self.cmd("Page.navigate", url=url)
        self.wait("document.readyState === 'complete'")

    def js(self, expr):
        r = self.cmd("Runtime.evaluate", expression=expr, awaitPromise=True, returnByValue=True)
        if "exceptionDetails" in r:
            raise RuntimeError(r["exceptionDetails"].get("text"))
        return r.get("result", {}).get("value")

    def wait(self, expr, timeout=10.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.js(expr):
                return True
            time.sleep(0.1)
        raise AssertionError(f"timed out waiting for {expr}")

    def close(self):
        try:
            self.ws.close()
        finally:
            self.proc.kill(); self.proc.wait()
            shutil.rmtree(self.profile, ignore_errors=True)


@pytest.fixture
def browser():
    b = Browser()
    yield b
    b.close()


VISIBLE = "getComputedStyle(document.getElementById('%s')).display !== 'none'"


def test_portal_in_a_real_browser(served, browser, client, test_env):
    from llm_gateway.workers import WorkerInfo
    from fastapi import HTTPException
    reg = client.app.state.registry
    reg._cache = {"1__glm-5.2": WorkerInfo(jobid="1.PBS_SERVER", model="glm-5.2", served_model_name="glm-5.2", host="10.0.0.1",
                                           port=30000, state="ready", started_at="2026-10-16T10:00:00+08:00",
                                           last_activity=None, idle_timeout_minutes=30, group="cs101")}
    reg._cache_at = time.monotonic()
    db = client.app.state.usage_db
    db.record(user="student1", group="cs101", token_prefix="lgw_x", model="glm-5.2", prompt_tokens=10, completion_tokens=5,
              cached_tokens=2, latency_ms=100, status=200, usage_quality="reported")
    token = test_env["tokens"]["member"]

    # ---- login: the token goes in the form, once; the page shows the data
    browser.goto(served + "/portal")
    browser.wait(VISIBLE % "login")
    browser.js(f"document.getElementById('tok').value = {json.dumps(token)}; "
               "login(new Event('submit', {cancelable: true}))")
    browser.wait(VISIBLE % "app")
    browser.wait("document.querySelector('#models td') !== null")
    assert "glm-5.2" in browser.js("document.getElementById('models').textContent")
    assert "ready" in browser.js("document.getElementById('models').textContent")
    assert browser.js("document.getElementById('tok').value") == ""                    # not kept in the form
    assert browser.js("Object.keys(localStorage).length + Object.keys(sessionStorage).length") == 0
    assert "Disconnected" not in browser.js("document.getElementById('app').innerText")
    assert "1 requests" not in browser.js("document.getElementById('cards').textContent")  # cards render numbers
    assert browser.js("document.getElementById('cards').textContent").count("10") >= 1
    age1 = browser.js("document.getElementById('age').textContent")
    assert age1.startswith("snapshot ")

    # ---- failure: both APIs fail; the last data stays, visibly disconnected, age advances
    good_status, good_usage = client.app.state.portal_status, client.app.state.portal_usage_window

    def boom(*a, **k):
        raise HTTPException(503, "synthetic outage")

    async def aboom(*a, **k):
        raise HTTPException(503, "synthetic outage")
    client.app.state.portal_status, client.app.state.portal_usage_window = boom, aboom
    browser.js("refresh()")
    browser.wait(VISIBLE % "banner")
    body = browser.js("document.getElementById('app').innerText")
    assert "Disconnected" in body and "synthetic outage" in body and "glm-5.2" in body
    assert "(disconnected)" in browser.js("document.getElementById('age').textContent")
    secs0 = int(browser.js("document.getElementById('age').textContent").split()[1])
    time.sleep(2.2)
    secs1 = int(browser.js("document.getElementById('age').textContent").split()[1])
    assert secs1 >= secs0 + 2                                                          # browser clock

    # ---- recovery
    client.app.state.portal_status, client.app.state.portal_usage_window = good_status, good_usage
    browser.js("refresh()")
    browser.wait("getComputedStyle(document.getElementById('banner')).display === 'none'")

    # ---- a failed sign-out is reported, not shown as success
    client.app.state.portal_status = boom                       # unrelated panel failing must not matter
    client.app.state.portal_status = good_status
    secret = browser.js("document.cookie")                      # HttpOnly: the page cannot read it
    assert secret == ""
    store = client.app.state.portal_sessions
    real_end = store.end
    store.end = lambda *a, **k: (_ for _ in ()).throw(__import__("sqlite3").OperationalError("locked"))
    browser.js("logout(false)")
    browser.wait(VISIBLE % "banner")
    assert "sign-out" in browser.js("document.getElementById('banner').textContent")
    assert browser.js(VISIBLE % "app")                                                 # still signed in
    store.end = real_end

    # ---- revocation ends the session at the next refresh
    r = client.post("/v1/admin/tokens/revoke", headers=hdr(test_env["tokens"]["project_owner"]),
                    json={"prefix": token[:12]})
    assert r.status_code == 200, r.text
    browser.js("refresh().catch(() => {})")
    browser.wait(VISIBLE % "login")
    assert not browser.js(VISIBLE % "app")

    # ---- a good sign-out from a fresh session
    token2, _ = test_env["cfg"].token_store.issue("student1", group="cs101", role="member")
    browser.js(f"document.getElementById('tok').value = {json.dumps(token2)}; "
               "login(new Event('submit', {cancelable: true}))")
    browser.wait(VISIBLE % "app")
    browser.wait("document.querySelector('#models td') !== null")
    browser.js("logout(false)")
    browser.wait(VISIBLE % "login")
    assert "Sign out on this gateway" in browser.js("document.body.innerHTML")
    assert "everywhere" not in browser.js("document.body.innerHTML")

    # ---- two users (review of 63161ba, finding 1): nothing of A survives for B, even when
    # B's panels fail right after signing in
    assert browser.js("document.getElementById('models').textContent") == ""              # cleared at sign-out
    assert browser.js("document.getElementById('cards').textContent") == ""
    token_b = test_env["tokens"]["member_other"]                                           # student2 / gateway-admin
    client.app.state.portal_status, client.app.state.portal_usage_window = boom, aboom
    browser.js(f"document.getElementById('tok').value = {json.dumps(token_b)}; "
               "login(new Event('submit', {cancelable: true}))")
    browser.wait(VISIBLE % "app")
    browser.wait(VISIBLE % "banner")
    app_text = browser.js("document.getElementById('app').innerText")
    assert "student2" in app_text and "student1" not in app_text and "cs101" not in app_text
    assert "glm-5.2" not in browser.js("document.getElementById('models').textContent")
    assert "lgw_x" not in app_text and browser.js("document.getElementById('cards').textContent") == ""
    assert "no snapshot yet" in browser.js("document.getElementById('age').textContent")
    client.app.state.portal_status, client.app.state.portal_usage_window = good_status, good_usage
    # a response that arrives after a sign-out never repopulates the page
    import asyncio as _aio
    async def slow_status(ctx):
        await _aio.sleep(1.0)
        return good_status(ctx)
    client.app.state.portal_status = slow_status
    browser.js("refresh().catch(() => {}); 'started'")
    browser.js("logout(false)")
    browser.wait(VISIBLE % "login")
    time.sleep(1.5)
    assert browser.js("document.getElementById('models').textContent") == ""
    assert not browser.js(VISIBLE % "app")
    client.app.state.portal_status = good_status
