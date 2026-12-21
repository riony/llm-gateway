"""v0.3.56 generation stabilization (review 2026-09-24).

  * capability metadata on /v1/models, derived from the dispatch code;
  * LTX-2.3 image-to-video (and native-video I2V) refused with 400 BEFORE any
    worker boot, upload or job submission;
  * LTX-2.3's fixed 8-step schedule is explicit; requests report the effective
    parameters, existing models keep their behaviour;
  * poll responses carry the output media type, sniffed from the bytes;
  * the runtime fingerprint on /health (code at startup + runtime files on disk);
  * the bundled client discovers models from metadata, never invents a model,
    keeps MP4 as MP4 and refuses unsupported I2V before submitting.
No cluster: the registry and ComfyUI are mocked; the SSH master is neutralised by
conftest.
"""
import base64
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

from llm_gateway import comfyui_bridge as cb
from llm_gateway import fingerprint as fpm

REPO = Path(__file__).resolve().parents[2]
MP4 = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2mp41" + b"\x00" * 64
WEBP = b"RIFF\x30\x00\x00\x00WEBPVP8X" + b"\x00" * 40
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32

MODELS = {  # name: (model_type, backend)
    "ltx-2.3": ("video_gen", "comfyui"),
    "ltx-video": ("video_gen", "comfyui"),
    "wan2.2": ("video_gen", "comfyui"),
    "hunyuan-video-1.5": ("video_gen_native", "vllm_omni"),
    "qwen-image-2.1": ("image_gen", "comfyui"),
    "z-image-turbo": ("image_gen", "comfyui"),
    "hidream-o1": ("image_gen", "comfyui"),
    "glm-5.3": ("text", "sglang"),
}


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
    names = ", ".join(f'"{n}"' for n in MODELS)
    (tmp / "groups" / "gateway-admin.toml").write_text(f"""
[group]
name = "gateway-admin"
pbs_project = "PBS_PROJECT"
queue = "SCHEDULER_QUEUE"
[cluster]
ssh_user = ""
ssh_key = ""
[serving]
models = [{names}]
aliases = {{ studio-video = "ltx-2.3" }}
idle_timeout_minutes = 60
""")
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
    admin, _ = cfg.token_store.issue("op", group="gateway-admin", role="owner")
    scoped, _ = cfg.token_store.issue("u", group="gateway-admin", role="member", allowed_models=["ltx-2.3"])
    yield {"cfg": cfg, "admin": admin, "scoped": scoped}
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


def _ready(app, served):
    reg = app.state.registry
    reg.find_ready = AsyncMock(return_value=SimpleNamespace(jobid="70001.srv", served_model_name=served,
                                                            group="gateway-admin", state="ready"))
    reg.ensure_ready = AsyncMock()
    reg._open_forward = AsyncMock(return_value=SimpleNamespace(local_port=45678))
    return reg


class _Comfy:
    """A fake ComfyUI: records every request, answers /upload, /prompt, /history, /view."""
    def __init__(self, output=None, key="images", filename="ltx23_gateway_00001.mp4"):
        self.calls, self.output, self.key, self.filename = [], output, key, filename

    def transport(self):
        def handler(req: httpx.Request):
            self.calls.append(req)
            p = req.url.path
            if p == "/upload/image":
                return httpx.Response(200, json={"name": "start.png"})
            if p == "/prompt":
                return httpx.Response(200, json={"prompt_id": "p1"})
            if p.startswith("/history/"):
                return httpx.Response(200, json={"p1": {"status": {"status_str": "success"}, "outputs": {
                    "20": {self.key: [{"filename": self.filename, "subfolder": "video", "type": "output"}]}}}})
            if p == "/view":
                return httpx.Response(200, content=self.output)
            return httpx.Response(404)
        return httpx.MockTransport(handler)

    def posted_workflow(self):
        return next(json.loads(c.content)["prompt"] for c in self.calls if c.url.path == "/prompt")


def _patch(fake):
    real = httpx.AsyncClient

    def mk(*a, **kw):
        kw["transport"] = fake.transport()
        return real(*a, **kw)
    return patch("llm_gateway.main.httpx.AsyncClient", mk)


# ------------------------------------------------------------------ /v1/models
def test_models_carry_type_and_capabilities(client, env):
    r = client.get("/v1/models", headers=_hdr(env["admin"]))
    d = {m["id"]: m for m in r.json()["data"]}
    l23 = d["ltx-2.3"]["capabilities"]
    assert d["ltx-2.3"]["type"] == "video_gen"
    assert l23["operations"] == ["text-to-video"]
    assert l23["parameters"]["steps"]["fixed"] == 8 and l23["parameters"]["image_b64"]["accepted"] is False
    assert l23["output"]["media_type"] == "video/mp4" and l23["output"]["audio"] is True
    assert d["ltx-video"]["capabilities"]["operations"] == ["text-to-video", "image-to-video"]
    assert d["ltx-video"]["capabilities"]["output"]["media_type"] == "image/webp"
    assert d["ltx-video"]["capabilities"]["parameters"]["steps"] == {"default": 30, "adjustable": True}
    for img, steps in (("qwen-image-2.1", 25), ("z-image-turbo", 8), ("hidream-o1", 40)):
        c = d[img]["capabilities"]
        assert c["operations"] == ["text-to-image"] and c["output"]["media_type"] == "image/png"
        assert c["parameters"]["steps"] == {"fixed": steps, "accepted": False}, (img, c)
    assert d["hunyuan-video-1.5"]["capabilities"]["operations"] == ["text-to-video"]
    assert d["glm-5.3"]["type"] == "text" and "capabilities" not in d["glm-5.3"]
    assert d["studio-video"]["root"] == "ltx-2.3" and d["studio-video"]["capabilities"] == l23


def test_per_token_model_filtering_is_exact(client, env):
    r = client.get("/v1/models", headers=_hdr(env["scoped"]))
    assert [m["id"] for m in r.json()["data"]] == ["ltx-2.3"]


def test_capabilities_follow_the_dispatch_code():
    from llm_gateway.capabilities import model_capabilities
    for served in ("qwen-image-2.1", "z-image-turbo", "hidream-o1", "sdxl-base", "flux2-dev"):
        spec = SimpleNamespace(model_type="image_gen", served_name=served, backend_name="comfyui")
        fn = cb._image_builder_for(served)
        assert model_capabilities(spec)["workflow"] in fn.__name__, (served, fn.__name__)


# ------------------------------------------------------------------ video submit
def test_ltx23_image_to_video_refused_before_boot_or_upload(client, env):
    reg = _ready(client.app, "ltx-2.3"); fake = _Comfy()
    with _patch(fake):
        r = client.post("/v1/video/generations", headers=_hdr(env["admin"]),
                        json={"model": "ltx-2.3", "prompt": "p", "image_b64": base64.b64encode(PNG).decode()})
    assert r.status_code == 400 and "image-to-video" in r.json()["detail"], r.text
    reg.find_ready.assert_not_awaited(); reg.ensure_ready.assert_not_awaited()
    assert fake.calls == [], "nothing may be uploaded or submitted"


def test_native_video_image_to_video_refused_before_boot(client, env):
    reg = _ready(client.app, "hunyuan-video-1.5")
    r = client.post("/v1/video/generations", headers=_hdr(env["admin"]),
                    json={"model": "hunyuan-video-1.5", "prompt": "p", "image_b64": "AAAA"})
    assert r.status_code == 400 and "image-to-video" in r.json()["detail"]
    reg.find_ready.assert_not_awaited(); reg.ensure_ready.assert_not_awaited()


def test_ltx23_fixed_schedule_is_explicit(client, env):
    _ready(client.app, "ltx-2.3"); fake = _Comfy()
    with _patch(fake):
        r = client.post("/v1/video/generations", headers=_hdr(env["admin"]),
                        json={"model": "ltx-2.3", "prompt": "p", "steps": 30})
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["effective_parameters"] == {"operation": "text-to-video", "width": 768, "height": 512,
                                         "num_frames": 97, "steps": 8}
    assert b["output"]["media_type"] == "video/mp4"
    assert len(b["notes"]) == 1 and "fixed at 8" in b["notes"][0] and "30" in b["notes"][0]
    wf = fake.posted_workflow()
    assert wf["13"]["inputs"]["sigmas"] == cb.LTX23_SIGMAS and wf["20"]["class_type"] == "SaveVideo"
    with _patch(_Comfy()):
        r = client.post("/v1/video/generations", headers=_hdr(env["admin"]), json={"model": "ltx-2.3", "prompt": "p"})
    assert r.json()["notes"] == [] and r.json()["effective_parameters"]["steps"] == 8


def test_existing_ltx_video_behaviour_preserved(client, env):
    _ready(client.app, "ltx-video"); fake = _Comfy()
    with _patch(fake):
        r = client.post("/v1/video/generations", headers=_hdr(env["admin"]),
                        json={"model": "ltx-video", "prompt": "p", "image_b64": base64.b64encode(PNG).decode()})
    assert r.status_code == 200, r.text
    assert [c.url.path for c in fake.calls] == ["/upload/image", "/prompt"]
    wf = fake.posted_workflow()
    types = {n["class_type"] for n in wf.values()}
    assert "LTXVAddNoiseToFirstFrame" in types and "SaveAnimatedWEBP" in types
    assert wf["6"]["inputs"]["steps"] == 30, "the route's historical default of 30 steps is kept"
    assert r.json()["effective_parameters"]["operation"] == "image-to-video"
    assert r.json()["output"]["media_type"] == "image/webp"


def test_wan_default_remap_preserved_and_reported():
    plan = cb.plan_video("wan2.2", 768, 512, 97, None)
    assert (plan["width"], plan["height"], plan["steps"]) == (1280, 704, 30) and "remapped" in plan["notes"][0]


# ------------------------------------------------------------------ poll media type
@pytest.mark.parametrize("data,key,fname,want", [
    (MP4, "images", "ltx23_gateway_00001.mp4", "video/mp4"),        # SaveVideo reports under "images"
    (WEBP, "images", "ltx_gateway_00001.webp", "image/webp"),
    (MP4, "videos", "misnamed.webp", "video/mp4"),                  # the bytes decide, not the name
])
def test_poll_reports_media_type(client, env, data, key, fname, want):
    _ready(client.app, "ltx-2.3"); fake = _Comfy(output=data, key=key, filename=fname)
    with _patch(fake):
        r = client.get("/v1/video/tasks/p1?model=ltx-2.3", headers=_hdr(env["admin"]))
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["media_type"] == want and b["data"][0]["media_type"] == want
    assert base64.b64decode(b["data"][0]["b64_json"]) == data


def test_sniff_media_type():
    assert cb.sniff_media_type(MP4) == "video/mp4" and cb.sniff_media_type(WEBP) == "image/webp"
    assert cb.sniff_media_type(b"GIF89a....") == "image/gif" and cb.sniff_media_type(PNG) == "image/png"
    assert cb.sniff_media_type(b"????", "x.webm") == "video/webm"


# ------------------------------------------------------------------ fingerprint
def test_health_reports_runtime_fingerprint(client, env):
    h = client.get("/health").json()
    assert h["runtime_fingerprint"] and h["runtime_files"] > 50
    assert h["code_fingerprint_started"] == h["code_fingerprint_disk"] and h["restart_pending"] is False


def test_fingerprint_worktree_equals_commit_and_detects_changes():
    with tempfile.TemporaryDirectory() as repo:
        R = Path(repo)
        def git(*a):
            return subprocess.run(["git", "-C", repo, *a], check=True, capture_output=True, text=True).stdout
        git("init", "-q"); git("config", "user.email", "t@t"); git("config", "user.name", "t")
        (R / "gateway/llm_gateway").mkdir(parents=True)
        (R / "gateway/runtime-fingerprint.paths").write_text("gateway/llm_gateway\nmodels\n")
        (R / "gateway/llm_gateway/a.py").write_text("x = 1\n")
        (R / "models").mkdir(); (R / "models/m.toml").write_text("a = 1\n")
        (R / "docs").mkdir(); (R / "docs/d.md").write_text("d\n")
        git("add", "-A"); git("commit", "-qm", "c1")
        f = fpm.Fingerprinter(R)
        h = f.health()
        assert h["runtime_fingerprint"] == fpm.from_git(R, "HEAD")[0] and h["runtime_files"] == 2
        (R / "docs/d.md").write_text("changed\n")                         # not a runtime path
        assert f.health()["runtime_fingerprint"] == h["runtime_fingerprint"]
        (R / "models/m.toml").write_text("a = 2\n")                       # hot-reloadable model change
        h2 = f.health()
        assert h2["runtime_fingerprint"] != h["runtime_fingerprint"] and h2["restart_pending"] is False
        (R / "gateway/llm_gateway/a.py").write_text("x = 2\n")            # code on disk changed, no restart
        assert f.health()["restart_pending"] is True
