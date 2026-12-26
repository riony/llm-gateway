"""Two synthetic gateways, fake SSH/PBS, temporary app state; no production access."""
import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from llm_gateway import failover as F
from llm_gateway import job_control as C
from llm_gateway.workers import WorkerRegistry


def cfg(**kw):
    return SimpleNamespace(**(dict(passive=False, postgres_dsn="postgresql://test@127.0.0.1:1/test",
        submit_lease_mode="enforce", failover_peer_health_url="https://peer.invalid/health",
        failover_check_interval_seconds=2, failover_promote_after_seconds=0,
        failover_demote_after_seconds=120, load_groups=lambda: None) | kw))


def registry(config=None):
    r = WorkerRegistry(config or cfg(), SimpleNamespace(exec_remote=AsyncMock(return_value=(0, "__RC__=0", ""))))
    r._identity_for_job = AsyncMock(return_value=None)
    return r


def run(coro):
    return asyncio.run(coro)


@pytest.mark.parametrize("role", [False, True])
def test_database_loss_blocks_both_gateways_without_touching_pbs(role):
    r = registry(cfg(passive=role))
    async def go():
        with patch.object(C, "probe_writable", AsyncMock(side_effect=OSError("synthetic outage"))):
            for action in (r._qdel("123"), r._qdel("123", force=True),
                           r._cancel_queued_boot("123", "m", 500), r.stop_worker("123"),
                           r._submit(None), r.claim_submit_marker("m")):
                with pytest.raises(C.ControlUnavailable):
                    await action
        r.ssh.exec_remote.assert_not_awaited()
    run(go())


def test_database_positive_cache_is_never_a_permit_and_recovery_is_fresh():
    r = registry()
    probe = AsyncMock(side_effect=[None, OSError("password=secret"), None])
    async def go():
        with patch.object(C, "probe_writable", probe):
            assert (await r.job_control.check_database())[0]
            with pytest.raises(C.ControlUnavailable, match="OSError") as e:
                await r._qdel("123")
            assert "secret" not in str(e.value)
            r.ssh.exec_remote.assert_not_awaited()
            await r._qdel("123")
            assert r.ssh.exec_remote.await_count == 1
    run(go())


def test_demotion_during_database_check_cannot_dispatch():
    r = registry()
    async def check(dsn):
        r.cfg.passive = True
    async def go():
        with patch.object(C, "probe_writable", check):
            with pytest.raises(C.ControlUnavailable, match="passive"):
                await r._qdel("123")
        r.ssh.exec_remote.assert_not_awaited()
    run(go())


@pytest.mark.parametrize("mode", ["shadow", "enforce"])
def test_failed_lease_acquire_cannot_fallback_to_marker(mode):
    from llm_gateway.db import leases as L
    r = registry(cfg(submit_lease_mode=mode, cold_start_max_seconds=30, gateway_id="synthetic.1"))
    r._marker_claim = AsyncMock()
    async def go():
        with patch.object(C, "probe_writable", AsyncMock()), \
             patch.object(L, "acquire", AsyncMock(side_effect=L.LeaseError("lost DB after probe"))):
            with pytest.raises(C.ControlUnavailable):
                await r.claim_submit_marker("m")
        r._marker_claim.assert_not_awaited()
    run(go())


def test_cancel_rechecks_after_identity_lookup_and_never_force_retries():
    async def go():
        r = registry()
        probe = AsyncMock()
        async def lookup(jid):
            probe.side_effect = OSError()
        r._identity_for_job = lookup
        with patch.object(C, "probe_writable", probe):
            with pytest.raises(C.ControlUnavailable):
                await r._qdel("123")
        r.ssh.exec_remote.assert_not_awaited()
        r = registry()
        probe = AsyncMock()
        async def still_running(jid, seconds, **kw):
            probe.side_effect = OSError()
            return "R"
        r._pbs_job_state = AsyncMock(return_value="R")
        r._wait_for_stop = still_running
        with patch.object(C, "probe_writable", probe):
            _, gone = await r._qdel_confirmed("123")
            assert gone is None
        assert r.ssh.exec_remote.await_count == 1  # normal qdel only, no force
    run(go())


def test_identity_cancellation_does_not_swallow_authority_loss():
    r = registry()
    master = SimpleNamespace(exec_remote=AsyncMock())
    r._master_for_record = AsyncMock(return_value=master)
    rec = SimpleNamespace(jobid_short="123", account="synthetic")
    async def go():
        with patch.object(C, "probe_writable", AsyncMock(side_effect=OSError())):
            with pytest.raises(C.ControlUnavailable):
                await r._identity_qdel(rec)
        master.exec_remote.assert_not_awaited()
    run(go())


def test_missing_dsn_and_draining_fail_closed():
    async def go():
        for c in (cfg(postgres_dsn=""), cfg(submit_lease_mode="off", postgres_dsn="")):
            guard = C.JobControl(c)
            with pytest.raises(C.ControlUnavailable, match="not configured"):
                await guard.require()
        r = registry()
        r.draining = True
        with patch.object(C, "probe_writable", AsyncMock()) as probe:
            with pytest.raises(C.ControlUnavailable, match="draining"):
                await r._qdel("123")
            probe.assert_not_awaited()
        guard = C.JobControl(cfg())
        guard.cfg.postgres_dsn = ""
        guard.cfg.failover_peer_health_url = ""
        guard.cfg.submit_lease_mode = "off"
        with pytest.raises(C.ControlUnavailable):
            await guard.require()  # requirement cannot disappear at runtime
    run(go())


def test_probe_timeout_is_bounded_and_secrets_never_in_health(caplog):
    async def hung(dsn):
        await asyncio.Event().wait()
    async def go():
        guard = C.JobControl(cfg())
        with patch.object(C, "CHECK_TIMEOUT_SECONDS", .025), patch.object(C, "probe_writable", hung):
            start = time.monotonic()
            with pytest.raises(C.ControlUnavailable, match="timed out"):
                await guard.require()
            assert time.monotonic() - start < .5
        with patch.object(C, "probe_writable", AsyncMock(side_effect=OSError("password=DO_NOT_LOG"))):
            await guard.check_database()
        assert "DO_NOT_LOG" not in str(guard.status()) + caplog.text
    run(go())


def test_peer_and_database_partition_holds_promotion_then_demotes_on_new_loss():
    async def go():
        c = cfg(passive=True)
        r = registry(c)
        app = SimpleNamespace(state=SimpleNamespace(job_control=r.job_control,
            ssh_status={"ok": True, "at": time.monotonic()}, ssh_probe_seconds=15, ssh=r.ssh))
        stop = asyncio.Event()
        # tick 1: both absent; 2: DB recovers, promote; 3: DB lost, demote.
        probe = AsyncMock(side_effect=[OSError(), None, OSError()])
        roles = []
        async def tick(*args):
            roles.append((c.passive, app.state.failover_status["promoted"]))
            if len(roles) == 3:
                stop.set()
        with patch.object(F, "_peer_healthy", AsyncMock(return_value=False)), \
             patch.object(F, "_tick_wait", tick), patch.object(F, "write_role_file"), \
             patch.object(C, "probe_writable", probe):
            await F.failover_loop(app, c, stop)
        assert roles == [(True, False), (False, True), (True, False)]
        assert all(call.args[0] == ["true"] for call in r.ssh.exec_remote.await_args_list)
    run(go())


def test_postgres_outage_does_not_change_warm_routing():
    from test_replace_worker import _wi
    r = registry(cfg(registry_cache_seconds=999))
    w = _wi(123)
    r.find_ready = AsyncMock(return_value=w)
    r._open_forward = AsyncMock(return_value="existing forward")
    async def go():
        with patch.object(C, "probe_writable", AsyncMock(side_effect=OSError())) as probe:
            assert await r.ensure_ready(SimpleNamespace(served_name=w.served_model_name)) == "existing forward"
            probe.assert_not_awaited()
    run(go())


# Capture the real method before conftest substitutes SSH methods globally.
from llm_gateway.ssh import SSHMaster
_REAL_EXEC = SSHMaster.exec_remote
from test_rbac import client, hdr, test_env  # noqa: F401


def test_reconnect_wait_cannot_use_an_earlier_positive_probe():
    r = registry()
    master = SSHMaster(user="synthetic", host="localhost", control_path="/tmp/never-production")
    async def reconnect():
        r.cfg.passive = True
    master.ensure_alive = reconnect
    async def go():
        with patch("llm_gateway.ssh.asyncio.create_subprocess_exec", AsyncMock()) as spawn:
            with pytest.raises(C.ControlUnavailable, match="passive"):
                await _REAL_EXEC(master, ["qdel", "123"], before_dispatch=r.job_control.require)
            spawn.assert_not_awaited()
    run(go())


def test_http_stop_returns_503_and_health_is_cached(client, test_env):
    r = client.app.state.registry
    test_env['cfg'].postgres_dsn = 'postgresql://test@127.0.0.1:1/test'
    with patch.object(C, 'probe_writable', AsyncMock(side_effect=OSError())) as probe:
        response = client.delete('/v1/workers/123', headers=hdr(test_env['tokens']['superadmin']))
        assert response.status_code == 503
        assert 'control_authority_unavailable' in response.json()['detail']
        assert response.headers['retry-after'] == '5'
        before = probe.await_count
        health = client.get('/health').json()['job_control']
        assert health['blocked'] and health['database_ok'] is False
        assert probe.await_count == before  # health itself never probes


@pytest.mark.parametrize("identity", [False, True])
def test_submit_loses_database_after_admission_before_dispatch(tmp_path, identity):
    from test_v040_identity import _env, _reg, _pilot_spec, _fake_identity_master
    config, _ = _env(tmp_path, identity=identity)
    r = _reg(config, db_path=tmp_path / 'usage.db')
    probe = AsyncMock()
    async def admission(*args):
        probe.side_effect = OSError()
        return {'decision': 'allowed', 'facts': {}}
    r._admission_check = admission
    r._pick_pinned_host = AsyncMock(return_value=None)
    fm = _fake_identity_master(r, []) if identity else None
    group = config.groups['pilot-v040' if identity else 'gateway-admin']
    async def go():
        with patch.object(C, 'probe_writable', probe):
            with pytest.raises(C.ControlUnavailable):
                await r._submit_inner(_pilot_spec(config), group)
        assert not any('worker_submit.sh' in ' '.join(c) for c in r.ssh.calls)
        if fm:
            assert fm.calls == []
    run(go())


def test_course_cancel_has_no_outage_exemption_and_launcher_is_unchanged():
    from pathlib import Path
    import subprocess
    root = Path(__file__).resolve().parents[2]
    for rel in ['pbs/worker_multi.pbs', 'pbs/worker.pbs']:
        baseline = subprocess.check_output(['git', 'show', f'23482a1:{rel}'], cwd=root)
        assert (root / rel).read_bytes() == baseline
    r = registry()
    r._cache['123'] = SimpleNamespace(group='course-101')
    async def go():
        with patch.object(C, 'probe_writable', AsyncMock(side_effect=OSError())):
            with pytest.raises(C.ControlUnavailable):
                await r.stop_worker('123')
        r.ssh.exec_remote.assert_not_awaited()
    run(go())


def test_failed_verification_cleanup_cannot_cancel_without_database(tmp_path):
    from test_replacement_verification import configured
    from test_replace_worker import _replace_and_finish
    r, old, new = configured(tmp_path)
    r.cfg.postgres_dsn = 'postgresql://test@127.0.0.1:1/test'
    r.stop_worker = WorkerRegistry.stop_worker.__get__(r)
    probe = AsyncMock()
    async def failed(*args):
        probe.side_effect = OSError()
        raise RuntimeError('synthetic verification failure during partition')
    r._run_worker_verification = failed
    async def go():
        with patch.object(C, 'probe_writable', probe):
            _, st = await _replace_and_finish(r)
        assert st['phase'] == 'failed' and st['cleanup_pending']
        assert st['cleanup_error'] == 'ControlUnavailable'
        assert not r._open_forward.called
        assert not any('qdel' in ' '.join(c.args[0]) for c in r.ssh.exec_remote.await_args_list)
    run(go())


def test_retirement_partition_keeps_both_jobs_and_can_be_retried():
    from test_replace_worker import _reg, _replace_and_finish
    r = _reg()
    r.cfg.postgres_dsn = 'postgresql://test@127.0.0.1:1/test'
    r.stop_worker = WorkerRegistry.stop_worker.__get__(r)
    r._identity_for_job = AsyncMock(return_value=None)
    probe = AsyncMock()
    async def drain(*args, **kw):
        probe.side_effect = OSError()
        return 0, 0, []
    r._drain_job = drain
    async def go():
        with patch.object(C, 'probe_writable', probe):
            _, st = await _replace_and_finish(r)
        assert st['phase'] == 'failed' and st['retire_pending']
        assert st['failed_at'] == 'retiring'
        assert not any('qdel' in ' '.join(c.args[0]) for c in r.ssh.exec_remote.await_args_list)
    run(go())


# ------------------------------------------------------------------ review of c00a633
def test_admin_boot_is_refused_before_202_and_starts_nothing(client, test_env):
    """Review finding 3: the boot endpoint answered 202 'booting' and only the background
    submit was refused; now the refusal is the response and no boot task starts."""
    reg = client.app.state.registry
    reg._cache = {}
    test_env['cfg'].postgres_dsn = 'postgresql://test@127.0.0.1:1/test'
    with patch.object(C, 'probe_writable', AsyncMock(side_effect=OSError())), \
         patch.object(reg, 'ensure_ready', AsyncMock(return_value=None)) as er:
        r = client.post('/v1/workers/boot', headers=hdr(test_env['tokens']['superadmin']),
                        json={'model': 'glm-5.2', 'group': 'gateway-admin'})
        assert r.status_code == 503 and 'control_authority_unavailable' in r.json()['detail']
        er.assert_not_called()


def test_every_remote_job_mutation_goes_through_the_guarded_sink():
    """Every raw remote-command reference must belong to the reviewed inventory."""
    from pathlib import Path
    from remote_command_inventory import assert_reviewed_inventory

    tests = Path(__file__).resolve().parent
    assert_reviewed_inventory(tests.parent / "llm_gateway", tests / "remote_command_inventory.json")


def _canary_env(tmp_path, *, code="200", token=True):
    """Fake ssh (probe says 'garbled', one other worker; records any remote command) and
    fake curl (records argv and stdin, answers `code`)."""
    import os
    import stat
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    rec = tmp_path / "rec"
    rec.mkdir()
    (bin_ / "ssh").write_text(f"""#!/bin/bash
echo "$*" >> {rec}/ssh.args
case "$*" in
  *--count-others*) echo 1 ;;
  *qdel*) exit 0 ;;
  *) echo '{{"model": "m"}}'; exit 2 ;;
esac
""")
    (bin_ / "curl").write_text(f"""#!/bin/bash
printf '%s\\n' "$@" > {rec}/curl.args
cat > {rec}/curl.stdin
out=""; prev=""
for a in "$@"; do [ "$prev" = "-o" ] && out="$a"; prev="$a"; done
[ -n "$out" ] && echo '{{}}' > "$out"
printf '%s' "{code}"
""")
    for b in ("ssh", "curl"):
        (bin_ / b).chmod((bin_ / b).stat().st_mode | stat.S_IEXEC)
    home = tmp_path / "home"
    (home / ".config/llm-gateway").mkdir(parents=True)
    if token:
        (home / ".config/llm-gateway/canary_token").write_text("lgw_SECRETCANARYTOKEN")
        (home / ".config/llm-gateway/canary_token").chmod(0o600)
    env = {**os.environ, "HOME": str(home), "PATH": f"{bin_}:{os.environ['PATH']}"}
    return env, rec, home


def _canary_run(env, *extra):
    import pathlib
    import subprocess
    script = pathlib.Path(__file__).resolve().parents[2] / "scripts/ops/llmgw-canary-watch"
    for _ in range(2):                                       # two consecutive garbled probes
        subprocess.run(["bash", str(script), "123", *extra], env=env, check=True, timeout=60)


@pytest.mark.parametrize("code,rolled", [("200", True), ("503", False), ("500", False)])
def test_canary_watch_stops_only_through_the_gateway(tmp_path, code, rolled):
    """Review finding 1: the canary watch ran `qdel` over its own SSH with no role or
    database check. It now asks the gateway (DELETE /v1/workers/<jid>, guarded); the token
    goes to curl on stdin, never on a command line."""
    env, rec, home = _canary_env(tmp_path, code=code)
    _canary_run(env)
    assert "qdel" not in (rec / "ssh.args").read_text()
    args = (rec / "curl.args").read_text().split("\n")
    assert "DELETE" in args and any(a.endswith("/v1/workers/123") for a in args)
    assert not any("SECRETCANARYTOKEN" in a for a in args)
    assert "Authorization: Bearer lgw_SECRETCANARYTOKEN" in (rec / "curl.stdin").read_text()
    assert (home / ".local/state/llmgw-canary/123.ROLLED_BACK").exists() is rolled
    log = (home / ".local/log/llmgw-canary.log").read_text()
    assert ("ROLLBACK" in log) is rolled and (("REFUSED by the gateway" in log) is (code == "503"))


def test_canary_watch_without_a_token_or_in_dry_run_stops_nothing(tmp_path):
    env, rec, home = _canary_env(tmp_path, token=False)
    _canary_run(env)
    assert not (rec / "curl.args").exists() and "qdel" not in (rec / "ssh.args").read_text()
    assert "REFUSED: no safe gateway token" in (home / ".local/log/llmgw-canary.log").read_text()
    (tmp_path / "dry").mkdir()
    env, rec, home = _canary_env(tmp_path / "dry")
    _canary_run(env, "--dry-run")
    assert not (rec / "curl.args").exists() and "DRY-RUN" in (home / ".local/log/llmgw-canary.log").read_text()


@pytest.mark.parametrize("mode", [0o644, 0o640, 0o660, 0o400, 0o4600])
def test_canary_refuses_inexact_token_permissions(tmp_path, mode):
    env, rec, home = _canary_env(tmp_path)
    token = home / ".config/llm-gateway/canary_token"
    token.chmod(mode)
    _canary_run(env)
    assert not (rec / "curl.args").exists()
    assert not (home / ".local/state/llmgw-canary/123.ROLLED_BACK").exists()
    assert token.stat().st_mode & 0o7777 == mode  # Never silently fix permissions.
    log = (home / ".local/log/llmgw-canary.log").read_text()
    assert "REFUSED: no safe gateway token" in log and "SECRETCANARYTOKEN" not in log


@pytest.mark.parametrize("kind", ["symlink", "fifo", "directory", "empty", "malformed"])
def test_canary_refuses_unsafe_token_files(tmp_path, kind):
    import os
    env, rec, home = _canary_env(tmp_path)
    token = home / ".config/llm-gateway/canary_token"
    if kind == "symlink":
        target = token.with_name("target")
        token.rename(target)
        token.symlink_to(target)
    elif kind == "fifo":
        token.unlink()
        os.mkfifo(token, 0o600)
    elif kind == "directory":
        token.unlink()
        token.mkdir(mode=0o600)
    else:
        token.write_text("" if kind == "empty" else 'lgw_SECRET\"\nurl = "https://invalid"')
    started = time.monotonic()
    _canary_run(env)
    assert time.monotonic() - started < 5  # A FIFO must not hang the cron job.
    assert not (rec / "curl.args").exists()
    log = (home / ".local/log/llmgw-canary.log").read_text()
    assert "REFUSED: no safe gateway token" in log and "lgw_SECRET" not in log


def test_canary_checks_descriptor_owner_before_reading(tmp_path, capsys):
    """Execute the exact embedded reader with a different effective UID; no chown/root."""
    import os
    import sys
    from pathlib import Path

    token = tmp_path / "canary_token"
    token.write_text("lgw_SECRETCANARYTOKEN")
    token.chmod(0o600)
    script = Path(__file__).resolve().parents[2] / "scripts/ops/llmgw-canary-watch"
    reader = script.read_text().split("<<'PY_TOKEN'\n", 1)[1].split("\nPY_TOKEN", 1)[0]
    with patch.object(sys, "argv", ["reader", str(token)]), \
         patch.object(os, "geteuid", return_value=token.stat().st_uid + 1):
        with pytest.raises(SystemExit) as exc:
            exec(compile(reader, str(script), "exec"), {})
    assert exc.value.code == 1
    assert capsys.readouterr().out == ""


def test_canary_reads_the_checked_descriptor_after_path_replacement(tmp_path, capsys):
    import os
    import sys
    from pathlib import Path

    token = tmp_path / "canary_token"
    token.write_text("lgw_CHECKEDTOKEN")
    token.chmod(0o600)
    replacement = tmp_path / "replacement"
    replacement.write_text("lgw_UNCHECKEDTOKEN")
    replacement.chmod(0o644)
    script = Path(__file__).resolve().parents[2] / "scripts/ops/llmgw-canary-watch"
    reader = script.read_text().split("<<'PY_TOKEN'\n", 1)[1].split("\nPY_TOKEN", 1)[0]
    real_open = os.open

    def swap_after_open(path, flags):
        fd = real_open(path, flags)
        replacement.replace(token)
        return fd

    with patch.object(sys, "argv", ["reader", str(token)]), \
         patch.object(os, "open", side_effect=swap_after_open) as opened:
        exec(compile(reader, str(script), "exec"), {})
    opened.assert_called_once()
    assert capsys.readouterr().out == "lgw_CHECKEDTOKEN"
