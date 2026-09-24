"""Contract tests through the real gateway proxy path against a fake worker
(no GPU, no cluster). Patches only the three cluster touch-points:
find_ready (registry says a worker is ready), ssh.open_forward (no tunnel),
_pick_local_port (point the forward at the fake worker's port)."""
import json, sqlite3, time
from unittest.mock import AsyncMock, patch
import pytest

from test_rbac import test_env, client, hdr  # noqa: F401 (fixtures)
from fake_worker import FakeWorker
from llm_gateway.workers import WorkerInfo


@pytest.fixture
def fake_worker(client):
    fw = FakeWorker().start()
    reg = client.app.state.registry
    ready = WorkerInfo(jobid="99999.PBS_SERVER", model="glm-5.2", served_model_name="glm-5.2",
                       host="127.0.0.1", port=fw.port, state="ready",
                       started_at="2026-09-06T00:00:00+08:00", last_activity=int(time.time()),
                       idle_timeout_minutes=60, walltime_seconds=3600, group="cs101")
    with patch.object(reg, "find_ready", AsyncMock(return_value=ready)), \
         patch.object(reg.ssh, "open_forward", AsyncMock(return_value=None)), \
         patch.object(reg, "_pick_local_port", lambda: fw.port):
        yield fw
    fw.stop()


def _usage_rows(app):
    db = app.state.usage_db.path
    for _ in range(40):                      # executor write lands asynchronously
        rows = sqlite3.connect(db).execute(
            "select model, prompt_tokens, completion_tokens, status from usage").fetchall()
        if rows:
            return rows
        time.sleep(0.05)
    return []


def test_non_stream_chat_passes_through_and_is_metered(client, test_env, fake_worker):
    r = client.post("/v1/chat/completions", headers=hdr(test_env["tokens"]["member"]),
                    json={"model": "glm-5.2", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["choices"][0]["message"]["content"] == "tok0 tok1 tok2"
    assert fake_worker.requests and fake_worker.requests[0]["path"] == "/v1/chat/completions"
    rows = _usage_rows(client.app)
    assert rows and rows[0][:3] == ("glm-5.2", 7, 5), rows      # metered off the event loop


def test_stream_chat_passes_every_chunk_and_done(client, test_env, fake_worker):
    with client.stream("POST", "/v1/chat/completions", headers=hdr(test_env["tokens"]["member"]),
                       json={"model": "glm-5.2", "stream": True,
                             "messages": [{"role": "user", "content": "hi"}]}) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        text = b"".join(r.iter_bytes()).decode()
    datas = [l[6:] for l in text.splitlines() if l.startswith("data: ")]
    assert datas[-1] == "[DONE]"
    content = "".join(json.loads(d)["choices"][0]["delta"].get("content", "")
                      for d in datas[:-1])
    assert content.strip() == "tok0 tok1 tok2"
    assert _usage_rows(client.app)[0][1:3] == (7, 5)


def test_acl_blocks_before_the_worker_is_ever_contacted(client, test_env, fake_worker):
    r = client.post("/v1/chat/completions", headers=hdr(test_env["tokens"]["member_locked"]),
                    json={"model": "glm-5.2-mini", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 403
    assert fake_worker.requests == []            # never forwarded


def test_worker_error_surfaces_as_upstream_failure_not_crash(client, test_env, fake_worker):
    fake_worker.status = 500
    r = client.post("/v1/chat/completions", headers=hdr(test_env["tokens"]["member"]),
                    json={"model": "glm-5.2", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code in (500, 502, 503), r.status_code
    assert fake_worker.requests                  # it was forwarded, the worker failed


def test_metrics_endpoint_counts_real_requests(client, test_env, fake_worker):
    assert client.get("/metrics").status_code == 401                    # bearer required
    client.post("/v1/chat/completions", headers=hdr(test_env["tokens"]["member"]),
                json={"model": "glm-5.2", "messages": [{"role": "user", "content": "hi"}]})
    text = client.get("/metrics", headers=hdr(test_env["tokens"]["member"])).text
    assert 'llm_gateway_requests_total{route="chat",status="200"} 1' in text
    assert 'llm_gateway_request_duration_seconds_count{route="chat"} 1' in text
    assert 'llm_gateway_requests_in_flight{route="chat"} 0' in text        # stream finished
    assert 'llm_gateway_loop_alive{loop="replacement"}' in text
    assert "llm_gateway_forwards_open 1" in text                            # one forward to the fake worker
