"""v0.3.57 (review 2026-09-25): video task access, one source of defaults, and
fingerprint measurement failures.

  * polling and content fetch authenticate, resolve aliases under the token's
    exact-name ACL, require a video model and use the caller's group scope --
    BEFORE either backend is chosen (native polling used to return finished
    videos to anonymous callers, from any group's worker);
  * an advertised alias polls like it submitted; the canonical name stays
    refused for an alias-only token;
  * the native content endpoint works for an authorised caller (it used to
    400 on every authenticated GET);
  * every advertised default equals what an omitted parameter submits (Wan
    advertised 121 frames and submitted 97);
  * /health names a failed fingerprint measurement, and the nightly checker
    reports it UNKNOWN (exit 3), never OK; older gateways keep the SHA fallback.
No cluster: registry and backends are mocked; conftest neutralises SSH.
"""
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from urllib.parse import parse_qs

import httpx
import pytest
from fastapi.testclient import TestClient

from llm_gateway import comfyui_bridge as cb
from llm_gateway import fingerprint as fpm

REPO = Path(__file__).resolve().parents[2]
MP4 = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2mp41" + b"\x00" * 64
WEBP = b"RIFF\x30\x00\x00\x00WEBPVP8X" + b"\x00" * 40

MODELS = {  # name: (model_type, backend)
    "ltx-2.3": ("video_gen", "comfyui"),
    "ltx-video": ("video_gen", "comfyui"),
    "wan2.2": ("video_gen", "comfyui"),
    "hunyuan-video-1.5": ("video_gen_native", "vllm_omni"),
    "glm-5.3": ("text", "sglang"),
}


def _group(name, models, aliases=""):
    names = ", ".join(f'"{n}"' for n in models)
    return f"""
[group]
name = "{name}"
pbs_project = "PBS_PROJECT"
queue = "SCHEDULER_QUEUE"
[cluster]
ssh_user = ""
ssh_key = ""
[serving]
models = [{names}]
{aliases}
idle_timeout_minutes = 60
"""


@pytest.fixture
def env():
    tmp = Path(tempfile.mkdtemp())
    (tmp / "models").mkdir(); (tmp / "groups").mkdir()
    for name, (mtype, backend) in MODELS.items():
        (tmp / "models" / f"{name}.toml").write_text(f"""
[model]
name = "{name}"
model_type = "{mtype}"
[backend]
name = "{backend}"
[pbs]
project = "PBS_PROJECT"
queue = "SCHEDULER_QUEUE"
nodes = 1
gpus_per_node = 1
ncpus = 8
mem = "60gb"
walltime = "12:00:00"
[gateway]
served_model_name = "{name}"
idle_timeout_minutes = 30
""")
    (tmp / "groups" / "owner.toml").write_text(
        _group("owner", MODELS, 'aliases = { studio-video = "ltx-2.3", studio-native = "hunyuan-video-1.5" }'))
    (tmp / "groups" / "outsider.toml").write_text(_group("outsider", ["glm-5.3"]))
    cfgf = tmp / "config.toml"
    cfgf.write_text(f"""
[gateway]
bind_host = "127.0.0.1"
bind_port = 8080
[cluster]
user = "test"
host = "localhost"
[models]
dir = "{tmp / 'models'}"
[groups]
dir = "{tmp / 'groups'}"
[auth]
tokens_file = "{tmp / 'tokens.json'}"
""")
    old = os.environ.get("LLM_GATEWAY_CONFIG"); os.environ["LLM_GATEWAY_CONFIG"] = str(cfgf)
    from llm_gateway.config import load as load_config
    cfg = load_config(str(cfgf))
    st = cfg.token_store
    toks = {
        "owner": st.issue("op", group="owner", role="member")[0],
        "outsider": st.issue("out", group="outsider", role="member")[0],
        "acl_other": st.issue("r", group="owner", role="member", allowed_models=["glm-5.3"])[0],
        "alias_only": st.issue("a", group="owner", role="member", allowed_models=["studio-video"])[0],
        "native_alias": st.issue("n", group="owner", role="member", allowed_models=["studio-native"])[0],
    }
    yield {"cfg": cfg, "tok": toks}
    if old: os.environ["LLM_GATEWAY_CONFIG"] = old
    else: os.environ.pop("LLM_GATEWAY_CONFIG", None)
    shutil.rmtree(tmp, ignore_errors=True)


@pytest.fixture
def client(env):
    import llm_gateway.usage as usage_mod
    from llm_gateway.main import build_app
    orig = usage_mod.UsageDB.__init__
    usage_mod.UsageDB.__init__ = lambda self, path: orig(self, Path(tempfile.mktemp(suffix=".db")))
    app = build_app(env["cfg"])
    with TestClient(app) as c:
        c.app = app
        yield c
    usage_mod.UsageDB.__init__ = orig


def _hdr(tok):
    return {"Authorization": f"Bearer {tok}"}


def _ready(app):
    reg = app.state.registry
    reg.find_ready = AsyncMock(return_value=SimpleNamespace(jobid="70001.srv", group="owner", state="ready"))
    reg.ensure_ready = AsyncMock()
    reg._open_forward = AsyncMock(return_value=SimpleNamespace(local_port=45678))
    return reg


class _Backend:
    """Fake ComfyUI + vLLM-Omni behind the forward: records every request."""
    def __init__(self, comfy_output=MP4):
        self.calls, self.comfy_output = [], comfy_output

    def transport(self):
        def handler(req: httpx.Request):
            self.calls.append(req)
            p = req.url.path
            if p == "/prompt":
                return httpx.Response(200, json={"prompt_id": "p1"})
            if p.startswith("/history/"):
                return httpx.Response(200, json={"p1": {"status": {"status_str": "success"}, "outputs": {
                    "20": {"images": [{"filename": "out.mp4", "subfolder": "video", "type": "output"}]}}}})
            if p == "/view":
                return httpx.Response(200, content=self.comfy_output)
            if p == "/v1/videos" and req.method == "POST":
                return httpx.Response(200, json={"id": "vid1"})
            if p == "/v1/videos/known-task":
                return httpx.Response(200, json={"status": "completed"})
            if p == "/v1/videos/known-task/content":
                return httpx.Response(200, content=MP4)
            return httpx.Response(404)
        return httpx.MockTransport(handler)

    def workflow(self):
        return next(json.loads(c.content)["prompt"] for c in self.calls if c.url.path == "/prompt")

    def native_form(self):
        c = next(c for c in self.calls if c.url.path == "/v1/videos" and c.method == "POST")
        return {k: v[0] for k, v in parse_qs(c.content.decode()).items()}


def _patch(fake):
    real = httpx.AsyncClient

    def mk(*a, **kw):
        kw["transport"] = fake.transport()
        return real(*a, **kw)
    return patch("llm_gateway.main.httpx.AsyncClient", mk)


# ------------------------------------------------------------------ [P1] access
DENIED = [("anonymous", None, 401), ("invalid bearer", "definitely-not-a-token", 401),
          ("disallowed group", "outsider", 404), ("model not in token ACL", "acl_other", 403)]


@pytest.mark.parametrize("label,who,want", DENIED)
@pytest.mark.parametrize("path", ["/v1/video/tasks/known-task", "/v1/video/tasks/known-task/content"])
def test_native_video_access_is_authorised_before_any_backend(client, env, label, who, want, path):
    reg = _ready(client.app); fake = _Backend()
    tok = env["tok"].get(who, who)
    with _patch(fake):
        r = client.get(f"{path}?model=hunyuan-video-1.5", headers=_hdr(tok) if tok else {})
    assert r.status_code == want, (label, r.status_code, r.text)
    assert "b64_json" not in r.text and MP4 not in r.content, f"{label}: video content leaked"
    reg.find_ready.assert_not_awaited(); reg._open_forward.assert_not_awaited()
    assert fake.calls == [], f"{label}: a backend was contacted"


def test_native_poll_uses_the_callers_group_scope(client, env):
    reg = _ready(client.app); fake = _Backend()
    with _patch(fake):
        r = client.get("/v1/video/tasks/known-task?model=hunyuan-video-1.5", headers=_hdr(env["tok"]["owner"]))
    assert r.status_code == 200, r.text
    assert r.json()["media_type"] == "video/mp4"
    args, kw = reg.find_ready.await_args
    assert args == ("hunyuan-video-1.5", "owner") and kw["shared"] == env["cfg"].shared_worker_groups("owner")


def test_native_content_endpoint_serves_an_authorised_caller(client, env):
    _ready(client.app); fake = _Backend()
    with _patch(fake):
        r = client.get("/v1/video/tasks/known-task/content?model=hunyuan-video-1.5",
                       headers=_hdr(env["tok"]["owner"]))
    assert r.status_code == 200 and r.content == MP4 and r.headers["content-type"] == "video/mp4", r.text
    with _patch(_Backend()):
        r = client.get("/v1/video/tasks/known-task/content?model=ltx-2.3", headers=_hdr(env["tok"]["owner"]))
    assert r.status_code == 400
    with _patch(_Backend()):
        r = client.get("/v1/video/tasks/known-task/content", headers=_hdr(env["tok"]["owner"]))
    assert r.status_code == 400 and "model" in r.json()["detail"]


def test_poll_refuses_a_non_video_model(client, env):
    reg = _ready(client.app)
    r = client.get("/v1/video/tasks/p1?model=glm-5.3", headers=_hdr(env["tok"]["owner"]))
    assert r.status_code == 400 and "not a video" in r.json()["detail"]
    reg.find_ready.assert_not_awaited()


# ------------------------------------------------------------------ [P2] aliases
def test_advertised_alias_submits_and_polls_but_its_target_stays_refused(client, env):
    _ready(client.app); tok = env["tok"]["alias_only"]
    listed = client.get("/v1/models", headers=_hdr(tok)).json()["data"]
    assert [m["id"] for m in listed] == ["studio-video"]
    fake = _Backend()
    with _patch(fake):
        sub = client.post("/v1/video/generations", headers=_hdr(tok), json={"model": "studio-video", "prompt": "p"})
        poll = client.get("/v1/video/tasks/p1?model=studio-video", headers=_hdr(tok))
        target = client.get("/v1/video/tasks/p1?model=ltx-2.3", headers=_hdr(tok))
    assert sub.status_code == 200, sub.text
    assert poll.status_code == 200 and poll.json()["media_type"] == "video/mp4", poll.text
    assert target.status_code == 403, "the exact-name ACL must not widen"


def test_native_alias_polls_and_fetches(client, env):
    _ready(client.app); tok = env["tok"]["native_alias"]
    with _patch(_Backend()):
        poll = client.get("/v1/video/tasks/known-task?model=studio-native", headers=_hdr(tok))
        content = client.get("/v1/video/tasks/known-task/content?model=studio-native", headers=_hdr(tok))
        target = client.get("/v1/video/tasks/known-task?model=hunyuan-video-1.5", headers=_hdr(tok))
    assert poll.status_code == 200 and content.status_code == 200 and content.content == MP4
    assert target.status_code == 403


# ------------------------------------------------------------------ defaults
def _latent(wf):
    """(width, height, length) from the workflow's latent-video node."""
    for n in wf.values():
        i = n.get("inputs", {})
        if {"width", "height", "length"} <= set(i):
            return i["width"], i["height"], i["length"]
    raise AssertionError("no latent video node")


@pytest.mark.parametrize("model", ["ltx-2.3", "ltx-video", "wan2.2"])
def test_advertised_defaults_are_what_an_omitted_request_submits(client, env, model):
    _ready(client.app)
    caps = {m["id"]: m for m in client.get("/v1/models", headers=_hdr(env["tok"]["owner"])).json()["data"]}
    p = caps[model]["capabilities"]["parameters"]
    want = (p["width"]["default"], p["height"]["default"], p["num_frames"]["default"])
    fake = _Backend()
    with _patch(fake):
        r = client.post("/v1/video/generations", headers=_hdr(env["tok"]["owner"]), json={"model": model, "prompt": "p"})
    assert r.status_code == 200, r.text
    eff = r.json()["effective_parameters"]
    assert (eff["width"], eff["height"], eff["num_frames"]) == want, (model, eff, want)
    assert _latent(fake.workflow()) == want, (model, "the submitted workflow differs from the advertised default")
    assert r.json()["notes"] == [], "an omitted parameter is not a remap"


def test_wan_keeps_its_historical_97_frames_and_explicit_768x512_remap():
    assert cb.plan_video("wan2.2")["num_frames"] == 97
    plan = cb.plan_video("wan2.2", 768, 512)
    assert (plan["width"], plan["height"]) == (1280, 704) and "remapped" in plan["notes"][0]


def test_native_defaults_advertised_equal_submitted(client, env):
    _ready(client.app)
    caps = {m["id"]: m for m in client.get("/v1/models", headers=_hdr(env["tok"]["owner"])).json()["data"]}
    p = caps["hunyuan-video-1.5"]["capabilities"]["parameters"]
    fake = _Backend()
    with _patch(fake):
        r = client.post("/v1/video/generations", headers=_hdr(env["tok"]["owner"]),
                        json={"model": "hunyuan-video-1.5", "prompt": "p"})
    assert r.status_code == 200, r.text
    form, eff = fake.native_form(), r.json()["effective_parameters"]
    for k in ("width", "height", "num_frames"):
        assert int(form[k]) == eff[k] == p[k]["default"], (k, form, eff, p)


# ------------------------------------------------------------------ fingerprint
def _git(repo, *a):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t", *a],
                          check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo():
    with tempfile.TemporaryDirectory() as d:
        R = Path(d)
        (R / "gateway/llm_gateway").mkdir(parents=True)
        shutil.copyfile(REPO / "gateway/llm_gateway/fingerprint.py", R / "gateway/llm_gateway/fingerprint.py")
        (R / "gateway/llm_gateway/__init__.py").write_text('__version__ = "0.3.57"\n')
        (R / "gateway/runtime-fingerprint.paths").write_text("gateway/llm_gateway\nmodels\n")
        (R / "models").mkdir(); (R / "models/m.toml").write_text("a = 1\n")
        _git(R, "init", "-q"); _git(R, "add", "-A"); _git(R, "commit", "-qm", "c1"); _git(R, "tag", "v0.3.57")
        yield R


def test_health_names_a_failed_measurement(repo):
    f = fpm.Fingerprinter(repo)
    ok = f.health()
    assert ok["runtime_fingerprint"] and ok["restart_pending"] is False and "fingerprint_error" not in ok
    assert ok["checkout_sha"] == _git(repo, "rev-parse", "HEAD")
    f._head_checked = 0
    with patch.object(f, "_git", side_effect=OSError("injected git failure")):
        bad = f.health()
    assert bad["runtime_fingerprint"] is None and "injected git failure" in bad["fingerprint_error"]
    assert bad["restart_pending"] is None
    with patch.object(fpm.Fingerprinter, "_git", side_effect=OSError("git missing at startup")):
        g = fpm.Fingerprinter(repo)                                        # startup capture fails
    h = g.health()                                                         # git works again afterwards
    assert h["runtime_fingerprint"] and h["restart_pending"] is None
    assert "startup code fingerprint not captured" in h["fingerprint_error"]


def _cli(repo, health, tmp):
    fb = Path(tmp) / "bin"; fb.mkdir(exist_ok=True)
    (fb / "curl").write_text('#!/bin/sh\nprintf "%s\\n" "$FAKE_HEALTH"\n'); (fb / "curl").chmod(0o700)
    env = dict(os.environ, LLMGW_REPO=str(repo), FAKE_HEALTH=json.dumps(health),
               LLMGW_PRIMARY_HEALTH="https://offline.invalid/health", LLMGW_STANDBY_HEALTH="https://offline.invalid/health",
               PATH=f"{fb}{os.pathsep}{os.environ['PATH']}", PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run(["bash", str(REPO / "scripts/ops/llmgw-version-skew")], env=env,
                          capture_output=True, text=True, timeout=30)


def test_version_skew_cli_reports_a_failed_measurement_as_unknown(repo, tmp_path):
    sha = _git(repo, "rev-parse", "--short", "HEAD")
    base = {"version": "0.3.57", "role": "active", "git_sha": sha}
    good = {**base, **fpm.Fingerprinter(repo).health()}
    r = _cli(repo, good, tmp_path)
    assert r.returncode == 0 and "VERSION SKEW OK" in r.stdout, r.stdout + r.stderr
    (repo / "gateway/llm_gateway/__init__.py").write_text('__version__ = "0.3.57"\nCHANGED = 1\n')   # dirty runtime
    failed = {**base, "runtime_fingerprint": None, "fingerprint_error": "OSError: injected",
              "code_fingerprint_started": good["code_fingerprint_started"], "restart_pending": None}
    r = _cli(repo, failed, tmp_path)
    assert r.returncode == 3 and "UNKNOWN   primary runtime fingerprint not measured: OSError: injected" in r.stdout, r.stdout
    assert "OK " not in r.stdout
    pending_unknown = {**good, "restart_pending": None, "fingerprint_error": "startup code fingerprint not captured"}
    r = _cli(repo, pending_unknown, tmp_path)
    assert r.returncode == 3 and "restart state not measured" in r.stdout, r.stdout
    older = dict(base)                                                   # < v0.3.56: no fingerprint keys at all
    r = _cli(repo, older, tmp_path)
    assert r.returncode == 0 and "commit compared" in r.stdout, r.stdout
    r = _cli(repo, {**older, "git_sha": "0000000"}, tmp_path)
    assert r.returncode == 1 and "gateway < v0.3.56" in r.stdout, r.stdout
