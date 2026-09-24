"""v0.3.39: POST /v1/audio/transcriptions. No cluster: the registry and the upstream
sidecar are mocked; the SSH master is neutralised by conftest."""
import json, os, shutil, tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
import httpx
import pytest
from fastapi.testclient import TestClient

B = "xxBOUNDARYxx"
CT = f"multipart/form-data; boundary={B}"


def _mp(fields: dict, file_bytes=b"RIFF0000WAVEfake", filename="a.wav"):
    out = b""
    for k, v in fields.items():
        out += f'--{B}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
    if file_bytes is not None:
        out += f'--{B}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\nContent-Type: audio/wav\r\n\r\n'.encode() + file_bytes + b"\r\n"
    return out + f"--{B}--\r\n".encode()


@pytest.fixture
def env():
    tmp = Path(tempfile.mkdtemp())
    (tmp / "models").mkdir(); (tmp / "groups").mkdir()
    def model(name, mtype):
        (tmp / "models" / f"{name}.toml").write_text(f"""
[model]
name = "{name}"
model_type = "{mtype}"
[backend]
name = "sglang"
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
    model("meralion-3-3b-asr", "audio_asr")
    model("glm-5.3", "text")
    (tmp / "groups" / "gateway-admin.toml").write_text("""
[group]
name = "gateway-admin"
pbs_project = "PBS_PROJECT"
queue = "SCHEDULER_QUEUE"
[cluster]
ssh_user = ""
ssh_key = ""
[serving]
models = ["meralion-3-3b-asr", "glm-5.3"]
aliases = { gateway-asr = "meralion-3-3b-asr" }
shared_with = ["lab-a"]
idle_timeout_minutes = 60
""")
    (tmp / "groups" / "lab-a.toml").write_text("""
[group]
name = "lab-a"
pbs_project = "PBS_PROJECT_COURSE_B"
queue = "SCHEDULER_QUEUE"
[cluster]
ssh_user = ""
ssh_key = ""
[serving]
models = []
routed_models = ["meralion-3-3b-asr"]
shares_workers_with = ["gateway-admin"]
idle_timeout_minutes = 120
""")
    cfgf = tmp / "config.toml"
    cfgf.write_text(f"""
[gateway]
bind_host = "127.0.0.1"
bind_port = 8080
audio_max_upload_mb = 1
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
    admin, _ = cfg.token_store.issue("operator", group="gateway-admin", role="owner")
    sl, _ = cfg.token_store.issue("ly", group="lab-a", role="owner")
    yield {"cfg": cfg, "admin": admin, "lab-a": sl}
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


def _worker(jid="65500"):
    return SimpleNamespace(jobid=f"{jid}.PBS_SERVER", served_model_name="meralion-3-3b-asr", group="gateway-admin", state="ready")


def _ready(app, jid="65500"):
    reg = app.state.registry
    reg.find_ready = AsyncMock(return_value=_worker(jid))
    reg._open_forward = AsyncMock(return_value=SimpleNamespace(local_port=45678))
    return reg


class _Upstream:
    """Captures what the gateway sends upstream and answers like the sidecar."""
    def __init__(self, status=200, body=None):
        self.status, self.body, self.calls = status, body or {"text": "hello world"}, []

    def transport(self):
        def handler(request: httpx.Request):
            self.calls.append(request)
            return httpx.Response(self.status, json=self.body)
        return httpx.MockTransport(handler)


def _patch_httpx(up):
    real = httpx.AsyncClient
    def client(*a, **kw):
        kw["transport"] = up.transport()
        return real(*a, **kw)
    return patch("llm_gateway.main.httpx.AsyncClient", client)


def _post(client, token, body, ctype=CT, path="/v1/audio/transcriptions"):
    return client.post(path, content=body, headers={"Authorization": f"Bearer {token}", "Content-Type": ctype})


def test_json_response_forwards_body_verbatim(client, env):
    _ready(client.app); up = _Upstream()
    body = _mp({"model": "meralion-3-3b-asr"})
    with _patch_httpx(up):
        r = _post(client, env["admin"], body)
    assert r.status_code == 200 and r.json() == {"text": "hello world"}
    assert len(up.calls) == 1
    assert up.calls[0].url.path == "/v1/audio/transcriptions" and up.calls[0].url.port == 45678
    assert up.calls[0].content == body and up.calls[0].headers["content-type"] == CT


def test_text_response_and_alias(client, env):
    _ready(client.app); up = _Upstream()
    with _patch_httpx(up):
        r = _post(client, env["admin"], _mp({"model": "gateway-asr", "response_format": "text"}))
    assert r.status_code == 200 and r.text == "hello world"
    assert r.headers["content-type"].startswith("text/plain")


def test_unsupported_response_format(client, env):
    _ready(client.app)
    r = _post(client, env["admin"], _mp({"model": "meralion-3-3b-asr", "response_format": "srt"}))
    assert r.status_code == 400 and "json or text" in r.json()["detail"]


def test_model_required_and_not_audio(client, env):
    _ready(client.app)
    assert _post(client, env["admin"], _mp({})).status_code == 400
    r = _post(client, env["admin"], _mp({"model": "glm-5.3"}))
    assert r.status_code == 400 and "not an audio transcription model" in r.json()["detail"]
    assert _post(client, env["admin"], b"{}", ctype="application/json").status_code == 400


def test_413_by_content_length_and_by_stream(client, env):
    _ready(client.app)
    r = client.post("/v1/audio/transcriptions", content=_mp({"model": "meralion-3-3b-asr"}),
                    headers={"Authorization": f"Bearer {env['admin']}", "Content-Type": CT, "Content-Length": str(3 * 1024 * 1024)})
    assert r.status_code == 413
    big = _mp({"model": "meralion-3-3b-asr"}, file_bytes=b"\0" * (1024 * 1024 + 10))
    assert _post(client, env["admin"], big).status_code == 413


def test_chat_route_refuses_audio_model(client, env):
    _ready(client.app)
    r = client.post("/v1/chat/completions", json={"model": "meralion-3-3b-asr", "messages": [{"role": "user", "content": "hi"}]},
                    headers={"Authorization": f"Bearer {env['admin']}"})
    assert r.status_code == 400 and "/v1/audio/transcriptions" in r.json()["detail"]


def test_route_only_group_gets_503_without_a_ready_worker(client, env):
    reg = client.app.state.registry
    reg.find_ready = AsyncMock(return_value=None)
    reg.ensure_ready = AsyncMock()
    r = _post(client, env["lab-a"], _mp({"model": "meralion-3-3b-asr"}))
    assert r.status_code == 503
    reg.ensure_ready.assert_not_called()


def test_route_only_group_rides_a_ready_provider_worker(client, env):
    _ready(client.app); up = _Upstream()
    with _patch_httpx(up):
        r = _post(client, env["lab-a"], _mp({"model": "meralion-3-3b-asr"}))
    assert r.status_code == 200


def test_upstream_error_maps_to_502(client, env):
    _ready(client.app); up = _Upstream(status=500, body={"detail": "boom"})
    with _patch_httpx(up):
        r = _post(client, env["admin"], _mp({"model": "meralion-3-3b-asr"}))
    assert r.status_code == 502 and "500" in r.json()["detail"]


def test_usage_row_recorded(client, env):
    _ready(client.app, jid="65501"); up = _Upstream()
    with _patch_httpx(up):
        _post(client, env["admin"], _mp({"model": "gateway-asr"}))
    import sqlite3
    con = sqlite3.connect(client.app.state.usage_db.path)
    row = con.execute("SELECT model, jobid, status, requested_model, prompt_tokens FROM usage ORDER BY ts DESC LIMIT 1").fetchone()
    con.close()
    assert row == ("meralion-3-3b-asr", "65501", 200, "gateway-asr", 0)
