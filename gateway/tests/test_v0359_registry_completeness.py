"""v0.3.59 follow-up review (96bf68c): a registry read that succeeded as a command
but did not read every record is not verified admission evidence.

For BOTH readers -- refresh() (the submit path) and the private read-only reader
(the preflight) -- a malformed chunk, a [] / null record, a field that does not
convert, or an unreadable file whose hour-old entry is carried forward makes the
ceiling UNKNOWN for the models it may affect (all models when the record cannot be
attributed), never a verified allow/refusal and never an exception / HTTP 500.
Carried entries stay in the routing cache; a corrupt record for an UNRELATED model
does not blur this model's verified count; a clean empty read is still verified.
"""
import asyncio
import dataclasses
import json
import time

import pytest

from test_v0359_admission_preflight import BF, FREE, _check, _group, _jobs, _reg, _spec, client, env  # noqa: F401
from test_v0359_review import _real_refresh, _wi

SERVED = "qwen3-235b-a22b-fp8"


def _run(c):
    return asyncio.run(c)


def _rec(jid, served=SERVED, **kw):
    return json.dumps({**dataclasses.asdict(_wi(jid, served=served)), **kw})


def _scrape(*records):
    return (0, "".join(r + "\n---END---\n" for r in records) + "===REPLACE===\n", "")


CASES = [
    ("malformed JSON", ['{"jobid": "1.PBS_SERVER", "served_model_name":'], "unknown"),
    ("a [] record", ["[]"], "unknown"),
    ("a null record", ["null"], "unknown"),
    ("this model's port is corrupt", [_rec(2, port="corrupt")], "unknown"),
    ("an unrelated model's port is corrupt", [_rec(3, served="other-model", port="corrupt")], "allowed"),
    ("a clean empty read", [], "allowed"),
]


@pytest.mark.parametrize("label,records,want", CASES)
def test_the_submit_path_reader(tmp_path, label, records, want):
    reg = _reg()
    _real_refresh(reg, _scrape(*records))
    v = _run(reg.admission_verdict(_spec(tmp_path), _group()))          # never raises
    assert _check(v, "max_workers")["result"] == want, (label, v["checks"], v["sources"].get("registry"))
    assert v["sources"]["registry"]["complete"] is (want == "allowed" and "unrelated" not in label)
    if want == "unknown":
        _run(reg._admission_check(_spec(tmp_path), _group()))          # enforce: submits and counts
        assert reg.admission_stats["unknown"] == {f"lab-a:{SERVED}:max_workers": 1}, label


def test_a_carried_hour_old_worker_is_last_known_not_verified(tmp_path):
    reg = _reg()
    reg._cache = {f"1__{SERVED}": _wi(1)}
    reg._cache_at = time.monotonic() - 3600
    _real_refresh(reg, _scrape(json.dumps({"_read_error": "/reg/1.json"})))
    v = _run(reg.admission_verdict(_spec(tmp_path), _group()))
    mw = _check(v, "max_workers")
    assert mw["result"] == "unknown" and "unreadable" in mw["detail"] and "last known 1 live" in mw["detail"]
    _run(reg._admission_check(_spec(tmp_path), _group()))              # enforce: no refusal on it
    assert reg.admission_stats["refusals"] == {} and reg.admission_stats["unknown"]
    assert f"1__{SERVED}" in reg._cache, "the carried entry stays routable"


def test_one_corrupt_file_no_longer_aborts_the_refresh(tmp_path):
    reg = _reg()
    _real_refresh(reg, _scrape("[]", _rec(5, served="other-model")))
    cache = _run(reg.refresh(force=True))
    assert "5__other-model" in cache and reg.registry_stats["bad_chunks"] == 1


def test_a_verified_capacity_refusal_still_wins(tmp_path):
    reg = _reg(jobs=_jobs(("PBS_PROJECT_COURSE_B", "R", 4)))
    _real_refresh(reg, _scrape("null"))

    async def remote(argv, **kw):
        cmd = argv[-1]
        if cmd.startswith("find "): return _scrape("null")
        return 0, (BF if "qstat -Bf" in cmd else _jobs(("PBS_PROJECT_COURSE_B", "R", 4)) if "qstat -f -F json" in cmd
                   else FREE), ""
    reg.ssh.exec_remote = remote
    v = _run(reg.admission_verdict(_spec(tmp_path), _group()))
    assert v["decision"] == "refused" and _check(v, "max_workers")["result"] == "unknown"


# ------------------------------------------------------------------ the read-only reader (endpoint)
PREFLIGHT_CASES = [
    ("malformed JSON", ['{"jobid": "1.PBS_SERVER", "served_model_name":'], "unknown"),
    ("a [] record", ["[]"], "unknown"),
    ("a null record", ["null"], "unknown"),
    ("this model's port is corrupt", [_rec(2, served="qwen3-4b", port="corrupt")], "unknown"),
    ("an unrelated model's port is corrupt", [_rec(3, served="glm-5.3", port="corrupt")], "allowed"),
    ("a clean empty read", [], "allowed"),
]


@pytest.mark.parametrize("label,records,want", PREFLIGHT_CASES)
def test_the_preflight_reader(client, label, records, want):
    reg = client.app.state.registry
    reg._cache, reg._cache_at = {}, 0                                    # force the private scrape
    before = (dict(reg._cache), reg._cache_at, json.dumps(reg.registry_stats, sort_keys=True))

    async def remote(argv, **kw):
        cmd = argv[-1]
        if cmd.startswith("find "): return _scrape(*records)
        return 0, (BF if "qstat -Bf" in cmd else _jobs() if "qstat -f -F json" in cmd else FREE), ""
    reg.ssh.exec_remote = remote
    r = client.get("/v1/admin/capacity", params={"model": "qwen3-4b"},
                   headers={"Authorization": "Bearer " + client.toks["sp_owner"]})
    assert r.status_code == 200, (label, r.status_code, r.text)
    b = r.json()
    assert _check(b, "max_workers")["result"] == want, (label, b["checks"], b["sources"]["registry"])
    assert (dict(reg._cache), reg._cache_at, json.dumps(reg.registry_stats, sort_keys=True)) == before, label


def test_the_preflight_reader_with_a_carried_entry(client):
    reg = client.app.state.registry
    reg._cache = {"1__qwen3-4b": _wi(1, served="qwen3-4b", group="lab-a")}
    reg._cache_at = 0

    async def remote(argv, **kw):
        cmd = argv[-1]
        if cmd.startswith("find "): return _scrape(json.dumps({"_read_error": "/reg/1.json"}))
        return 0, (BF if "qstat -Bf" in cmd else _jobs() if "qstat -f -F json" in cmd else FREE), ""
    reg.ssh.exec_remote = remote
    b = client.get("/v1/admin/capacity", params={"model": "qwen3-4b"},
                   headers={"Authorization": "Bearer " + client.toks["sp_owner"]}).json()
    mw = _check(b, "max_workers")
    assert mw["result"] == "unknown" and "unreadable" in mw["detail"], b["checks"]
    assert b["decision"] == "unknown" and b["sources"]["registry"]["complete"] is False
