"""v0.4.2 portal foundation, layer 1: accounting instrumentation
(the internal user-platform plan).

  REQUEST ID  every response carries a gateway-made x-request-id (never the client's);
              the inference row stores it
  QUALITY     usage_quality = reported | unreported, persisted; rows written before
              the column stay NULL (unknown) through the migration
  TIMINGS     event timestamps (ms after the body was read): boot_ready, dispatched,
              first_byte, first_output (streams only, from the first chunk carrying
              content), last_output, closed; one origin for every interval
  SHAPE       stream flag, finish reason (OpenAI / Anthropic), error class
  MIRROR      the Postgres writer receives the same fields
"""
import json
import sqlite3
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from llm_gateway.usage import UsageDB, UsageScanner, _V042_COLUMNS, error_class_for
from test_rbac import client, hdr, test_env  # noqa: F401 (fixtures)
from test_v0362_priority import _chat, worker  # noqa: F401


def _db(tmp_path):
    return UsageDB(tmp_path / "usage.db")


def _cols(db):
    return [r[1] for r in sqlite3.connect(db.path).execute("PRAGMA table_info(usage)")]


def _last(db) -> dict:
    con = sqlite3.connect(db.path)
    con.row_factory = sqlite3.Row
    return dict(con.execute("select * from usage order by id desc limit 1").fetchone())


# ------------------------------------------------------------------ scanner
def _sse(content, finish=None, usage=None):
    ev = {"choices": [{"delta": ({"content": content} if content is not None else {}),
                       "finish_reason": finish}]}
    if usage:
        ev["usage"] = usage
    return f"data: {json.dumps(ev)}\n\n".encode()


def test_scanner_records_events_quality_shape_and_finish(tmp_path):
    db = _db(tmp_path)
    sc = UsageScanner(db, user="u", group="g", token_prefix="lgw_t", model="m", request_id="req_1", stream=True)
    sc.mark("boot_ready")
    sc.mark("dispatched")
    sc.mark("dispatched")                                       # the first mark wins
    sc.feed(b": keepalive\n\n")                                 # a heartbeat: first byte, no output
    assert "first_byte" in sc.timings and "first_output" not in sc.timings
    sc.feed(_sse("hello"))
    sc.feed(_sse(" world"))
    sc.feed(_sse(None, finish="length", usage={"prompt_tokens": 3, "completion_tokens": 2}))
    sc.feed(b"data: [DONE]\n\n")
    sc.finish(200)
    row = _last(db)
    assert row["request_id"] == "req_1" and row["usage_quality"] == "reported" and row["stream"] == 1
    assert row["finish_reason"] == "length" and row["error_class"] == "ok"
    assert row["prompt_tokens"] == 3 and row["completion_tokens"] == 2
    for ev in ("boot_ready", "dispatched", "first_byte", "first_output", "last_output", "closed"):
        assert row[f"t_{ev}_ms"] is not None, ev
    assert row["t_first_byte_ms"] <= row["t_first_output_ms"] <= row["t_last_output_ms"] <= row["t_closed_ms"]
    assert row["t_closed_ms"] == row["latency_ms"]


def test_scanner_unreported_stream_and_client_closed(tmp_path):
    db = _db(tmp_path)
    sc = UsageScanner(db, user="u", group="g", token_prefix="lgw_t", model="m", request_id="req_2", stream=True)
    sc.feed(_sse("partial"))
    sc.finish(499)
    row = _last(db)
    assert row["usage_quality"] == "unreported" and row["error_class"] == "client_closed"
    assert row["finish_reason"] is None and row["prompt_tokens"] == 0


def test_scanner_one_body_measures_no_first_output(tmp_path):
    db = _db(tmp_path)
    sc = UsageScanner(db, user="u", group="g", token_prefix="lgw_t", model="m", request_id="req_3", stream=False)
    sc.feed(json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": "x"}}],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1}}).encode())
    sc.finish(200)
    row = _last(db)
    assert row["stream"] == 0 and row["t_first_output_ms"] is None and row["t_first_byte_ms"] is not None
    assert row["finish_reason"] == "stop" and row["usage_quality"] == "reported"


def test_scanner_anthropic_stop_reason_and_reasoning_counts_as_output(tmp_path):
    db = _db(tmp_path)
    sc = UsageScanner(db, user="u", group="g", token_prefix="lgw_t", model="m", request_id="req_4", stream=True)
    sc.feed(b'data: {"type":"message_start","message":{"usage":{"input_tokens":5}}}\n\n')
    assert "first_output" not in sc.timings
    sc.feed(b'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"hi"}}\n\n')
    assert "first_output" in sc.timings
    sc.feed(b'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}\n\n')
    sc.finish(200)
    row = _last(db)
    assert row["finish_reason"] == "end_turn" and row["prompt_tokens"] == 5 and row["completion_tokens"] == 2
    sc2 = UsageScanner(db, user="u", group="g", token_prefix="lgw_t", model="m", stream=True)
    sc2.feed(b'data: {"choices":[{"delta":{"reasoning_content":"thinking"}}]}\n\n')
    assert "first_output" in sc2.timings
    sc3 = UsageScanner(db, user="u", group="g", token_prefix="lgw_t", model="m", stream=True)
    sc3.feed(b'data: {"choices":[{"delta":{"content":""}}]}\n\n')          # empty content is not output
    assert "first_output" not in sc3.timings


def test_output_detection_assembles_sse_events(tmp_path):
    """Review of a5881e8, finding 5: detection on complete events, not network chunks."""
    db = _db(tmp_path)
    def fresh():
        return UsageScanner(db, user="u", group="g", token_prefix="p", model="m", stream=True)
    sc = fresh()
    sc.feed(b'data: {"choices":[{"delta":{"cont')
    assert "first_output" not in sc.timings
    sc.feed(b'ent":"hello"}}]}\n\n')
    assert "first_output" in sc.timings                           # the field split across chunks
    sc = fresh()
    sc.feed('data: {"choices":[{"delta":{"content":"héllo"}}]}\n\n'.encode()[:36])   # split inside UTF-8
    sc.feed('data: {"choices":[{"delta":{"content":"héllo"}}]}\n\n'.encode()[36:])
    assert "first_output" in sc.timings
    sc = fresh()
    sc.feed(b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\ndata: {"usage":{"prompt_tokens":3}}\n\n')
    assert "first_output" not in sc.timings                       # metadata-only events
    sc.feed(b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"f","arguments":""}}]}}]}\n\n')
    assert "first_output" in sc.timings                           # a tool call is generated output
    sc = fresh()
    sc.feed(b'data: {"choices":[{"delta":{"content":"a"}}]}\n')  # no blank line yet: not a complete event
    assert "first_output" not in sc.timings
    sc.feed(b'\n')
    assert "first_output" in sc.timings
    # CRLF line endings, the delimiter split across chunks (review of 63161ba, finding 4)
    sc = fresh()
    sc.feed(b'data: {"choices":[{"delta":{"content":"hello"}}]}\r\n\r\n')
    assert "first_output" in sc.timings
    sc = fresh()
    sc.feed(b'data: {"choices":[{"delta":{"content":"hello"}}]}\r\n')
    assert "first_output" not in sc.timings
    sc.feed(b'\r')
    assert "first_output" not in sc.timings
    sc.feed(b'\ndata: [DONE]\r\n\r\n')
    assert "first_output" in sc.timings


def test_backfill_carries_and_repairs_the_new_fields(tmp_path):
    """Review of a5881e8, finding 6."""
    import io
    import llm_gateway.db.backfill as bf
    db = _db(tmp_path)
    db.record(user="u", group="g", token_prefix="p", model="m", prompt_tokens=1, completion_tokens=1, cached_tokens=0,
              latency_ms=100, status=200, request_id="req_durable", usage_quality="reported", stream=True,
              finish_reason="stop", error_class="ok", timings={"first_output": 50})
    (tmp_path / "tokens.json").write_text('{"tokens":[]}')
    statements = []

    class FakePg:
        rowcount = 1
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def cursor(self): return self
        def commit(self): pass
        def execute(self, *_): return self
        def fetchone(self): return (0,)
        def executemany(self, sql, rows): statements.append((sql, list(rows)))
    with patch.object(bf, "migrate", return_value=8), patch("psycopg.connect", return_value=FakePg()):
        bf.backfill("never-connect", db.path, tmp_path / "tokens.json", out=io.StringIO())
    sql, rows = next((s, r) for s, r in statements if s.startswith("insert into usage "))
    assert "request_id" in sql and "t_first_output_ms" in sql and "do update set" in sql
    assert "request_id = coalesce(usage.request_id, excluded.request_id)" in sql
    assert "where (usage.request_id is null and excluded.request_id is not null)" in sql   # unchanged rows count 0
    assert "prompt_tokens = coalesce" not in sql                   # counts are never repaired
    cols = sql.split("(")[1].split(")")[0].replace(" ", "").split(",")
    r = dict(zip(cols, rows[0]))
    assert (r["request_id"], r["usage_quality"], r["stream"], r["finish_reason"], r["t_first_output_ms"]) == \
        ("req_durable", "reported", True, "stop", 50)
    # an older ledger (no new columns) still backfills
    old = tmp_path / "old.db"
    con = sqlite3.connect(old)
    con.execute("CREATE TABLE usage (id INTEGER PRIMARY KEY, ts INTEGER NOT NULL, user TEXT NOT NULL, grp TEXT NOT NULL, "
                "token_prefix TEXT NOT NULL DEFAULT '', model TEXT NOT NULL, prompt_tokens INTEGER DEFAULT 0, "
                "completion_tokens INTEGER DEFAULT 0, cached_tokens INTEGER DEFAULT 0, latency_ms INTEGER DEFAULT 0, "
                "status INTEGER DEFAULT 0, jobid TEXT DEFAULT '', requested_model TEXT)")
    con.execute("INSERT INTO usage (ts, user, grp, model, status) VALUES (1, 'a', 'g', 'm', 200)")
    con.commit(); con.close()
    statements.clear()
    with patch.object(bf, "migrate", return_value=8), patch("psycopg.connect", return_value=FakePg()):
        bf.backfill("never-connect", old, tmp_path / "tokens.json", out=io.StringIO())
    sql, rows = next((s, r) for s, r in statements if s.startswith("insert into usage "))
    assert "request_id" not in sql and "do nothing" in sql and len(rows) == 1


def test_backfill_repairs_rows_the_cursor_never_offers(tmp_path):
    """Review of 63161ba, finding 3: a contiguous mirror (nothing to append) still gets a
    bounded repair pass; a second run repairs nothing."""
    import io
    import llm_gateway.db.backfill as bf
    db = _db(tmp_path)
    db.record(user="u", group="g", token_prefix="p", model="m", prompt_tokens=1, completion_tokens=1, cached_tokens=0,
              latency_ms=10, status=200, request_id="req_present_locally", usage_quality="reported", stream=True,
              finish_reason="stop", error_class="ok", timings={"closed": 10})
    (tmp_path / "tokens.json").write_text('{"tokens":[]}')
    statements = []

    class Pg:
        rowcount = 1
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def cursor(self): return self
        def commit(self): pass
        def execute(self, sql, *_):
            self.value = 1 if "from usage where" in sql else 0    # the mirror already holds src_id 1
            return self
        def fetchone(self): return (self.value,)
        def executemany(self, sql, rows): statements.append((sql, list(rows)))
    with patch.object(bf, "migrate", return_value=8), patch("psycopg.connect", return_value=Pg()):
        res = bf.backfill("mocked", db.path, tmp_path / "tokens.json", out=io.StringIO())
    assert res["usage_scanned"] == 0 and not any(s.startswith("insert into usage ") for s, _ in statements)
    sql, rows = next((s, r) for s, r in statements if s.startswith("update usage set "))
    assert "request_id = coalesce(usage.request_id, %s::text)" in sql
    assert "(request_id is null and %s::text is not null)" in sql and "%s::boolean" in sql and "%s::integer" in sql
    assert "prompt_tokens" not in sql and len(rows) == 1 and rows[0][0] == "req_present_locally"
    assert rows[0][len(rows[0]) // 2] == 1 and res["usage_repaired"] == 1            # keyed by (HOST, src_id)
    # idempotent: the mirror now has the values, the WHERE matches nothing
    statements.clear()
    Pg.rowcount = 0
    with patch.object(bf, "migrate", return_value=8), patch("psycopg.connect", return_value=Pg()):
        res = bf.backfill("mocked", db.path, tmp_path / "tokens.json", out=io.StringIO())
    assert res["usage_repaired"] == 0 and any(s.startswith("update usage set ") for s, _ in statements)


@pytest.mark.parametrize("status,cls", [(200, "ok"), (204, "ok"), (400, "client_error"), (404, "client_error"),
                                        (429, "client_error"), (499, "client_closed"), (502, "upstream"),
                                        (504, "upstream"), (503, "unavailable"), (500, "server_error")])
def test_error_classes(status, cls):
    assert error_class_for(status) == cls


# ------------------------------------------------------------------ ledger
def test_fresh_ledger_has_the_columns_and_old_rows_stay_unknown(tmp_path):
    cols = _cols(_db(tmp_path))
    assert all(name in cols for name, _ in _V042_COLUMNS)
    # a ledger from before v0.4.2 (no new columns, a row in it)
    old = tmp_path / "old.db"
    con = sqlite3.connect(old)
    con.execute("CREATE TABLE usage (id INTEGER PRIMARY KEY AUTOINCREMENT, ts INTEGER NOT NULL, user TEXT NOT NULL, "
                "grp TEXT NOT NULL, token_prefix TEXT NOT NULL DEFAULT '', model TEXT NOT NULL, "
                "prompt_tokens INTEGER NOT NULL DEFAULT 0, completion_tokens INTEGER NOT NULL DEFAULT 0, "
                "cached_tokens INTEGER NOT NULL DEFAULT 0, latency_ms INTEGER NOT NULL DEFAULT 0, "
                "status INTEGER NOT NULL DEFAULT 0, jobid TEXT NOT NULL DEFAULT '', requested_model TEXT)")
    con.execute("INSERT INTO usage (ts, user, grp, model, prompt_tokens, completion_tokens, status) "
                "VALUES (1, 'a', 'g', 'm', 10, 5, 200)")
    con.commit(); con.close()
    db = UsageDB(old)
    cols = _cols(db)
    assert all(name in cols for name, _ in _V042_COLUMNS)
    row = _last(db)
    assert row["usage_quality"] is None and row["request_id"] is None and row["t_closed_ms"] is None
    assert row["prompt_tokens"] == 10                                   # untouched
    db.record(user="a", group="g", token_prefix="", model="m", prompt_tokens=1, completion_tokens=1,
              cached_tokens=0, latency_ms=5, status=200, request_id="req_x", usage_quality="reported",
              stream=False, finish_reason="stop", error_class="ok", timings={"closed": 5, "first_byte": 2})
    row = _last(db)
    assert (row["request_id"], row["usage_quality"], row["stream"], row["t_first_byte_ms"],
            row["t_closed_ms"], row["t_dispatched_ms"]) == ("req_x", "reported", 0, 2, 5, None)


def test_the_mirror_receives_the_same_fields(tmp_path):
    db = _db(tmp_path)
    db.pg = MagicMock()
    db.record(user="a", group="g", token_prefix="p", model="m", prompt_tokens=1, completion_tokens=2,
              cached_tokens=0, latency_ms=9, status=200, request_id="req_m", usage_quality="reported",
              stream=True, finish_reason="stop", error_class="ok", timings={"first_output": 3, "closed": 9})
    kw = db.pg.record_usage.call_args.kwargs
    assert kw["request_id"] == "req_m" and kw["usage_quality"] == "reported" and kw["stream"] is True
    assert kw["finish_reason"] == "stop" and kw["error_class"] == "ok"
    assert kw["timings"] == {"first_output": 3, "closed": 9} and kw["src_id"] == _last(db)["id"]
    # old callers (media paths) still work with no new fields
    db.record(user="a", group="g", token_prefix="p", model="m", prompt_tokens=0, completion_tokens=0,
              cached_tokens=0, latency_ms=1, status=200)
    assert _last(db)["usage_quality"] is None and db.pg.record_usage.call_args.kwargs["timings"] == {}


def test_pg_writer_insert_names_every_column():
    from llm_gateway.db import PgWriter
    w = PgWriter(dsn="postgresql://unused@127.0.0.1:1/none", gateway_id="t")
    w._put = MagicMock()
    w.record_usage(ts=1, user="a", group="g", token_prefix="p", model="m", prompt_tokens=1, completion_tokens=2,
                   cached_tokens=0, latency_ms=9, status=200, jobid="", requested_model=None, src_id=7,
                   request_id="req_m", usage_quality="reported", stream=True, finish_reason="stop",
                   error_class="ok", timings={"boot_ready": 0, "closed": 9})
    sql, params = w._put.call_args.args[:2]
    assert sql.count("%s") == len(params) == 25
    assert "request_id" in sql and "t_first_output_ms" in sql
    assert params[14:19] == ("req_m", "reported", True, "stop", "ok") and params[19] == 0 and params[24] == 9


# ------------------------------------------------------------------ through the app
def test_every_response_carries_a_gateway_made_request_id(client):
    r = client.get("/health", headers={"x-request-id": "attacker-chosen"})
    rid = r.headers["x-request-id"]
    assert rid.startswith("req_") and len(rid) == 20 and rid != "attacker-chosen"
    r2 = client.get("/v1/models")                                         # even a 401
    assert r2.status_code == 401 and r2.headers["x-request-id"].startswith("req_")
    assert r2.headers["x-request-id"] != rid


def _settle_rows(db, n=1, wait=3.0):
    t0 = time.time()
    while time.time() - t0 < wait:
        if sqlite3.connect(db.path).execute("select count(*) from usage").fetchone()[0] >= n:
            return
        time.sleep(0.02)


@pytest.mark.parametrize("stream", [True, False])
def test_an_inference_row_carries_id_quality_and_timings(client, test_env, worker, stream):
    db = client.app.state.usage_db
    r = _chat(client, test_env["tokens"]["member_other"], stream=stream)
    assert r.status_code == 200
    rid = r.headers["x-request-id"]
    _settle_rows(db)
    row = _last(db)
    assert row["request_id"] == rid and row["usage_quality"] == "reported" and row["stream"] == int(stream)
    assert row["finish_reason"] == "stop" and row["error_class"] == "ok"
    assert row["t_boot_ready_ms"] is not None and row["t_dispatched_ms"] is not None
    assert row["t_first_byte_ms"] is not None and row["t_last_output_ms"] is not None
    assert (row["t_first_output_ms"] is not None) is stream
    assert row["t_boot_ready_ms"] <= row["t_dispatched_ms"] <= row["t_first_byte_ms"] <= row["t_closed_ms"]
