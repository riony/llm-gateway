"""Phase B slice B3 (docs/B3_CONTENT_GUARDS.md): scheme-open models may not be launched with
options that persist content.

  RULES      every measured SGLang / vLLM option, in custom_args (`--a b`, `--a=b`), as a
             named backend arg, or as an environment pair; explicit off values and safe values
             (log level info, native offload, CPU KV connectors) pass; unparseable args fail
  EFFECTIVE  the providers the scheme group reaches (consented sharing) are checked with
             their launch TOML (toml_overrides) and model_overrides; a non-provider group
             (course-101) never counts; an unreadable launch TOML is unsafe; models closed to the
             scheme are not checked
  RELOAD     startup and hot reload recompute the map, both ways
  HANDLER    a scheme request to an unsafe model gets 503; legacy callers are untouched
  REPO       the repository's tier models are safe as committed
"""
import dataclasses
import os
from pathlib import Path

import pytest

from llm_gateway import content_guard as G
from llm_gateway.config import GatewayConfig
from llm_gateway.scheme import SchemeSettings

REPO = Path(__file__).resolve().parents[2]


# ------------------------------------------------------------------ rules
@pytest.mark.parametrize("args,unsafe", [
    ({"custom_args": "--log-requests"}, True),
    ({"custom_args": "--log-requests --log-requests-level 0"}, True),
    ({"custom_args": "--log-requests-target /tmp/x"}, True),
    ({"custom_args": "--crash-dump-folder /scratch/d"}, True),
    ({"custom_args": "--crash-dump-folder=/scratch/d"}, True),
    ({"custom_args": "--debug-tensor-dump-output-folder /x"}, True),
    ({"custom_args": "--hicache-storage-backend file"}, True),
    ({"custom_args": "--enable-lmcache"}, True),
    ({"custom_args": "--enable-flexkv"}, True),
    ({"custom_args": "--enable-trace --otlp-traces-endpoint h:4317"}, True),
    ({"custom_args": "--enable-log-requests"}, True),
    ({"custom_args": "--enable-log-outputs"}, True),
    ({"custom_args": "--collect-detailed-traces all"}, True),
    ({"custom_args": "--log-level debug"}, True),
    ({"custom_args": "--log-level info"}, False),
    ({"custom_args": "--kv-offloading-backend lmcache"}, True),
    ({"custom_args": "--kv-offloading-backend native --kv-offloading-size 64"}, False),
    ({"custom_args": "--kv-transfer-config '{\"kv_connector\":\"LMCacheConnectorV1\"}'"}, True),
    ({"custom_args": "--kv-transfer-config {\"kv_connector\":\"OffloadingConnector\"}"}, False),
    ({"custom_args": "--kv-transfer-config '{\"kv_connector\":\"OffloadingConnector\"}'"}, True),  # quotes reach the engine
    ({"custom_args": "--kv-transfer-config '{\"kv_connector\":\"NixlConnector\"}'"}, True),
    ({"custom_args": "--chunked-prefill-size 8192 --speculative-algorithm EAGLE --hicache-write-policy write_back"}, False),
    ({"custom_args": "--tokenizer-mode 'unterminated"}, False),   # bash does not parse quotes in ${CUSTOM_ARGS}
    ({"_custom_args": "--log-requests"}, True),                  # a group override's free text
    ({"log_requests": True}, True),
    ({"log_requests": False}, False),
    ({"crash_dump_folder": "/x"}, True),
    ({"log_level": "debug"}, True),
    ({"enable_hicache": True, "hicache_ratio": 2}, False),      # host memory only
    ({"enable_kv_offload": True, "kv_offload_size_gb": 100}, False),   # the launcher's LMCache CPU pool
    ({"sglang_env": ["SGLANG_CUDA_COREDUMP=1"]}, True),
    ({"sglang_env": ["SGLANG_CUDA_COREDUMP=0"]}, True),        # only reviewed names (allowlist)
    ({"sglang_env": ["LMCACHE_LOCAL_DISK=file:///scratch/kv"]}, True),
    ({"sglang_env": ["VLLM_DEBUG_DUMP_PATH=/x"]}, True),
    ({"sglang_env": ["READY_TIMEOUT_S=10800"]}, False),
    ({"sglang_env": ["ENFORCE_EAGER=0"]}, True),
    ({}, False),
])
def test_rules(args, unsafe):
    assert bool(G.check_launch(args)) is unsafe, G.check_launch(args)


# ------------------------------------------------------------------ effective launch
MODEL = """
[model]
name = "m1"
[backend]
name = "sglang"
[pbs]
walltime = "12:00:00"
[backend_args]
tensor_parallel_size = 1
custom_args = "{custom}"
[gateway]
served_model_name = "m1"
{routes}
"""


def _env(tmp_path, *, custom="", routes='scheme_routes = ["v1/chat/completions"]', provider_extra="",
         consent=True, sc_extra=""):
    models, groups = tmp_path / "models", tmp_path / "groups"
    models.mkdir(exist_ok=True)
    groups.mkdir(exist_ok=True)
    (models / "m1.toml").write_text(MODEL.format(custom=custom, routes=routes))
    (groups / "gateway-admin.toml").write_text(f"""
[group]
name = "gateway-admin"
pbs_project = "p"
queue = "SCHEDULER_QUEUE"
[serving]
models = ["m1"]
shared_with = {'["scheme-users"]' if consent else '[]'}
{provider_extra}
""")
    (groups / "scheme-users.toml").write_text("""
[group]
name = "scheme-users"
pbs_project = "p"
queue = "SCHEDULER_QUEUE"
[serving]
models = []
routed_models = ["m1"]
shares_workers_with = ["gateway-admin"]
""")
    (groups / "course-101.toml").write_text(f"""
[group]
name = "course-101"
pbs_project = "p2"
queue = "SCHEDULER_QUEUE"
[serving]
models = ["m1"]
{sc_extra}
""")
    cfg = GatewayConfig()
    cfg.models_dir, cfg.groups_dir = models, groups
    cfg.scheme = SchemeSettings(group="scheme-users")
    cfg.load_models()
    cfg.load_groups()
    return cfg


def test_a_clean_launch_is_safe(tmp_path):
    assert _env(tmp_path).scheme_content_violations == {}


def test_the_model_toml_is_checked(tmp_path):
    cfg = _env(tmp_path, custom="--log-requests")
    assert list(cfg.scheme_content_violations) == ["m1"]
    assert cfg.scheme_content_violations["m1"][0].startswith("gateway-admin: --log-requests")


def test_a_providers_launch_toml_override_is_what_counts(tmp_path):
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "pinned").mkdir()
    (tmp_path / "models" / "pinned" / "m1.toml").write_text(
        MODEL.format(custom="--crash-dump-folder /scratch/x", routes=""))
    cfg = _env(tmp_path, provider_extra='[serving.toml_overrides]\nm1 = "models/pinned/m1.toml"')
    assert "--crash-dump-folder" in cfg.scheme_content_violations["m1"][0]


def test_a_providers_model_overrides_are_checked(tmp_path):
    cfg = _env(tmp_path, provider_extra='[serving.model_overrides.m1]\ncustom_args = "--enable-log-requests"')
    assert "--enable-log-requests" in cfg.scheme_content_violations["m1"][0]


def test_a_group_the_scheme_does_not_reach_never_counts(tmp_path):
    cfg = _env(tmp_path, sc_extra='[serving.model_overrides.m1]\ncustom_args = "--log-requests"')
    assert cfg.scheme_content_violations == {}                 # course-101's own settings: not the scheme's


def test_without_consent_the_model_toml_alone_is_checked(tmp_path):
    cfg = _env(tmp_path, consent=False, custom="--enable-trace")
    assert cfg.scheme_content_violations["m1"][0].startswith("model TOML: --enable-trace")


def test_models_closed_to_the_scheme_are_not_checked(tmp_path):
    assert _env(tmp_path, custom="--log-requests", routes="").scheme_content_violations == {}


def test_an_unreadable_launch_toml_is_unsafe(tmp_path):
    cfg = _env(tmp_path)
    spec = cfg.models["m1"]
    cfg.models["m1"] = dataclasses.replace(spec, toml_path=tmp_path / "missing.toml")
    cfg.recompute_content_guard()
    assert "unreadable" in cfg.scheme_content_violations["m1"][0]


def test_a_guard_failure_refuses_every_scheme_open_model(tmp_path, monkeypatch):
    cfg = _env(tmp_path)

    def boom(_cfg):
        raise RuntimeError("x")
    monkeypatch.setattr(G, "violations", boom)
    cfg.recompute_content_guard()
    assert cfg.scheme_content_violations == {"m1": ["content guard failed: RuntimeError"]}


# ------------------------------------------------------------------ hot reload
def test_hot_reload_recomputes_both_ways(tmp_path):
    cfg = _env(tmp_path)
    toml = tmp_path / "models" / "m1.toml"
    toml.write_text(MODEL.format(custom="--hicache-storage-backend file",
                                 routes='scheme_routes = ["v1/chat/completions"]'))
    os.utime(toml, (1, 1))                                     # a fingerprint change the loader sees
    assert cfg.reload_if_changed()
    assert "--hicache-storage-backend" in cfg.scheme_content_violations["m1"][0]
    toml.write_text(MODEL.format(custom="", routes='scheme_routes = ["v1/chat/completions"]'))
    os.utime(toml, (2, 2))
    assert cfg.reload_if_changed()
    assert cfg.scheme_content_violations == {}


def test_a_group_edit_that_adds_an_unsafe_provider_override_is_seen(tmp_path):
    cfg = _env(tmp_path)
    g = tmp_path / "groups" / "gateway-admin.toml"
    g.write_text(g.read_text() + '\n[serving.model_overrides.m1]\ncustom_args = "--log-requests"\n')
    os.utime(g, (3, 3))
    assert cfg.reload_if_changed()
    assert "m1" in cfg.scheme_content_violations


# ------------------------------------------------------------------ handler
from test_rbac import client, hdr, test_env  # noqa: E402,F401 (fixtures)
from test_scheme_b1 import scheme_client, _row  # noqa: E402,F401 (fixtures)


def test_handler_refuses_scheme_requests_to_an_unsafe_model_only(scheme_client, test_env):
    import asyncio
    from llm_gateway import scheme as sch
    env = scheme_client
    tok = sch.new_token()
    env.reader.rows = [_row(tok, account="11111111-1111-1111-1111-111111111111")]
    env.reader.rev += 1
    asyncio.new_event_loop().run_until_complete(env.cache.refresh())
    env.cfg.models["glm-5.2"] = dataclasses.replace(env.cfg.models["glm-5.2"],
                                                    scheme_routes=("v1/chat/completions",))
    env.cfg.scheme_content_violations = {"glm-5.2": ["gateway-admin: --log-requests: request logging"]}
    r = env.c.post("/v1/chat/completions", headers=hdr(tok), json={"model": "glm-5.2", "messages": []})
    assert r.status_code == 503 and r.json()["detail"].startswith("scheme_content_unsafe:")
    assert "--log-requests" not in r.json()["detail"]           # the reason stays with the operator
    legacy = env.c.post("/v1/chat/completions", headers=hdr(test_env["tokens"]["member"]),
                        json={"model": "glm-5.2", "messages": []})
    assert legacy.status_code != 503 or "scheme_content_unsafe" not in legacy.text
    assert env.c.get("/health").json()["scheme_content_guard"]["unsafe"] == env.cfg.scheme_content_violations


# ------------------------------------------------------------------ repository
def test_the_repository_tier_models_are_safe():
    cfg = GatewayConfig()
    cfg.models_dir = REPO / "models"
    cfg.load_models()
    open_models = {m for m, s in cfg.models.items() if s.scheme_routes}
    # qwen3.8-27b-fp8 is disabled in the repository since e6e7fed (models/*.toml.disabled is not
    # loaded); it counts again once its TOML is renamed back.
    enabled = {m for m in ("qwen3.8-27b-fp8",) if (REPO / "models" / f"{m}.toml").exists()}
    assert open_models == {"glm-5.3"} | enabled
    assert G.violations(cfg) == {}


# ------------------------------------------------------------------ review of bcc59db
# The guard judges what pbs/worker.pbs hands the engine. These run worker.pbs's OWN reader and
# sglang_env parsing (extracted from the file, not copied) against the Python reproduction.
import re as _re
import subprocess as _sp

WORKER_PBS = (REPO / "pbs" / "worker.pbs").read_text()


def _pbs_reader() -> str:
    return _re.search(r"^toml_section_get\(\) \{\n.*?^\}\n", WORKER_PBS, _re.S | _re.M).group(0)


def _pbs_env_block() -> str:
    return _re.search(r'^if \[ -n "\$\{SGLANG_ENV_RAW\}" \]; then\n.*?^fi\n', WORKER_PBS, _re.S | _re.M).group(0)


READER_CASES = [
    '[backend_args]\ncustom_args = "--a b"\n',
    '[backend_args]\ncustom_args = "--a \\"q\\" --b"\n',
    '[backend_args]\ncustom_args="--nospace"\n',
    '[backend_args]\n  custom_args   =   "--x"   # note\n',
    '[backend_args]\ncustom_args = 42 # n\n',
    '[backend_args]\ntp = 1\n[ notes ]\ncustom_args = "--log-requests"\n',
    '[backend_args]\ntp = 1\n[[notes]]\ncustom_args = "--log-requests"\n',
    '[backend_args]\ntp = 1\n["notes"]\ncustom_args = "--log-requests"\n',
    '[backend_args]\ntp = 1\n[gateway]\ncustom_args = "--log-requests"\n',
    '[model]\ncustom_args = "--no"\n[backend_args]\ncustom_args = "--yes"\ncustom_args = "--second"\n',
    '[backend_args]\nsglang_env = ["A=1", "B=2,C=3"]  # x\n',
    '[backend_args]\nsglang_env = [\n  "A=1",\n]\n',
    '[backend_args]\ncustom_args = "--chat-template x\\\\ --log-requests"\n',
]


@pytest.mark.parametrize("text", READER_CASES)
@pytest.mark.parametrize("key", ["custom_args", "sglang_env"])
def test_launcher_get_is_worker_pbs_reader(tmp_path, text, key):
    p = tmp_path / "m.toml"
    p.write_text(text)
    script = f'{_pbs_reader()}\nMODEL_TOML="$1"\nprintf "%s" "$(toml_section_get backend_args {key})"\n'
    got = _sp.run(["bash", "-c", script, "x", str(p)], capture_output=True, text=True, check=True).stdout
    assert (G.launcher_get(text, "backend_args", key) or "") == got.rstrip("\n")


@pytest.mark.parametrize("raw", ['["A=1", "B=2"]', '["X=a,SGLANG_CUDA_COREDUMP=1"]', '[ "A=1" ,"B= 2 " ]',
                                 '["CUSTOM_ARGS=--log-requests"]', '[', '["A"]'])
def test_launcher_env_pairs_is_worker_pbs_parsing(raw):
    script = (f'SGLANG_ENV_RAW="$1"\nbefore="$(env | sort)"\n{_pbs_env_block()}\n'
              'comm -13 <(echo "$before") <(env | sort) | grep -v "^SGLANG_ENV_RAW=" || true\n')
    got = _sp.run(["bash", "-c", script, "x", raw], capture_output=True, text=True, check=True).stdout.split("\n")
    exported = sorted(x for x in got if x)
    expected = sorted(p for p in G.launcher_env_pairs(raw) if "=" in p)
    assert exported == expected


def _file_reasons(tmp_path, body):
    from llm_gateway.config import merge_backend_args
    p = tmp_path / "m.toml"
    p.write_text('[model]\nname = "m1"\n[backend]\nname = "sglang"\n[gateway]\nserved_model_name = "m1"\n'
                 'scheme_routes = ["v1/chat/completions"]\n' + body)
    return G.check_launch_file(p.read_text(), merge_backend_args(None, p, None, "m1"))


@pytest.mark.parametrize("body", [
    # sglang_env sets launcher variables and container env, not only engine env (finding H1)
    '[backend_args]\nsglang_env = ["CUSTOM_ARGS=--log-requests"]\n',
    '[backend_args]\nsglang_env = ["MOE_BACKEND=triton --enable-log-requests"]\n',
    '[backend_args]\nsglang_env = ["VLLM_SERVED_ALIASES=m1b:--enable-log-requests"]\n',
    '[backend_args]\nsglang_env = ["APPTAINERENV_SGLANG_CUDA_COREDUMP=1"]\n',
    '[backend_args]\nsglang_env = ["X=a,SGLANG_CUDA_COREDUMP=1"]\n',
    '[backend_args]\nsglang_env = ["READY_TIMEOUT_S=60 --log-requests"]\n',
    '[backend_args]\nsglang_env = ["HOME"]\n',
    # bash word splitting, not shlex (H3)
    "[backend_args]\ncustom_args = \"--file-storage-path 'x --log-requests --file-storage-path y'\"\n",
    '[backend_args]\ncustom_args = "--chat-template x\\\\ --log-requests"\n',
    '[backend_args]\ncustom_args = "--chat-template /x/*.jinja"\n',
    # headers the launcher's reader does not end the section at (M1)
    '[backend_args]\ntensor_parallel_size = 1\n[ notes ]\ncustom_args = "--log-requests"\n',
    '[backend_args]\ntensor_parallel_size = 1\n[[notes]]\ncustom_args = "--log-requests"\n',
    '[backend_args]\ntensor_parallel_size = 1\n["notes"]\ncustom_args = "--log-requests"\n',
])
def test_what_the_launcher_reads_is_judged(tmp_path, body):
    assert _file_reasons(tmp_path, body), body


@pytest.mark.parametrize("body", [
    '[backend_args]\ncustom_args = "--chunked-prefill-size 8192 --hicache-write-policy write_back"\n',
    '[backend_args]\nsglang_env = ["READY_TIMEOUT_S=3600"]\n',
    '[backend_args]\ntensor_parallel_size = 1\n',
])
def test_a_clean_launch_file_passes(tmp_path, body):
    assert _file_reasons(tmp_path, body) == []


@pytest.mark.parametrize("custom", [
    "--enable-log-req", "--enable-log-out", "--crash-dump-fold /scratch/d", "--otlp-traces-end http://h:4317",
    "--enable_log_requests", "--log_requests", "--kv-transfer-config.kv_connector LMCacheConnectorV1",
    "--config /scratch/serve.yaml", "--log-lev debug", "--log_level=DEBUG", "--hicache-storage-backend=file",
    # any appearance is on: vLLM stores the flag and swallows the word (H5)
    "--enable-log-requests false", "--enable-log-outputs 0", "--log-requests false",
    # unlisted content exporters (M2)
    "--kv-events-config {\"publisher\":\"zmq\"}", "--middleware a.b.log_response",
    "--disaggregation-mode prefill", "--disaggregation-transfer-backend mooncake",
    "--kv-transfer-config {\"kv_connector\":\"OffloadingConnector\",\"kv_connector_extra_config\":{\"spec_name\":\"X\"}}",
])
def test_parser_spellings_and_exporters(custom):
    assert G.check_launch({"custom_args": custom}), custom


@pytest.mark.parametrize("env", ["VLLM_DEBUG_LOG_API_SERVER_RESPONSE=true", "VLLM_LOGGING_LEVEL=DEBUG",
                                 "VLLM_LOGGING_CONFIG_PATH=/x", "LMCACHE_WEKA_PATH=/w", "LMCACHE_GDS_PATH=/w",
                                 "LMCACHE_CONFIG_FILE=/x.yaml", "SOMETHING_NEW=1", "READY_TIMEOUT_S=soon"])
def test_unreviewed_env_refuses(env):
    assert G.check_launch({"sglang_env": [env]}), env


def test_safe_spellings_pass():
    assert G.check_launch({"custom_args": "--log-level info --disaggregation-mode null "
                                          "--kv-transfer-config {\"kv_connector\":\"OffloadingConnector\"}"}) == []


def test_an_edited_toml_override_file_is_seen_on_hot_reload(tmp_path):
    (tmp_path / "models" / "pinned").mkdir(parents=True)
    pinned = tmp_path / "models" / "pinned" / "m1.toml"
    pinned.write_text(MODEL.format(custom="", routes=""))
    cfg = _env(tmp_path, provider_extra='[serving.toml_overrides]\nm1 = "models/pinned/m1.toml"')
    assert cfg.scheme_content_violations == {}
    pinned.write_text(MODEL.format(custom="--log-requests", routes=""))
    os.utime(pinned, (5, 5))
    summary = cfg.reload_if_changed()
    assert summary["content_guard"]["unsafe"] == ["m1"]
    assert "--log-requests" in " ".join(cfg.scheme_content_violations["m1"])
    pinned.write_text(MODEL.format(custom="", routes=""))
    os.utime(pinned, (6, 6))
    cfg.reload_if_changed()
    assert cfg.scheme_content_violations == {}
    assert cfg.reload_if_changed() == {}                       # unchanged files: no recompute


@pytest.mark.parametrize("hdr", ["[ notes ]", "[[notes]]", '["notes"]'])
def test_a_header_the_launcher_reads_through_is_seen_end_to_end(tmp_path, hdr):
    cfg = _env(tmp_path)
    toml = tmp_path / "models" / "m1.toml"
    toml.write_text('[model]\nname = "m1"\n[backend]\nname = "sglang"\n[pbs]\nwalltime = "12:00:00"\n'
                    '[gateway]\nserved_model_name = "m1"\nscheme_routes = ["v1/chat/completions"]\n'
                    f'[backend_args]\ntensor_parallel_size = 1\n{hdr}\ncustom_args = "--log-requests"\n')
    os.utime(toml, (7, 7))
    cfg.reload_if_changed()
    assert any("--log-requests" in r for r in cfg.scheme_content_violations["m1"])
