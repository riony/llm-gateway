"""Local-only review reproduction: explicit temporary sockets, no real SSH."""
import errno
from types import MethodType
from unittest.mock import AsyncMock, patch
import pytest
from llm_gateway.ssh import SSHMaster
from test_review_0344 import _wi
from test_rbac import client, test_env, hdr

REAL_EXEC = SSHMaster.exec_remote
REAL_START = SSHMaster.start
REAL_CHECK = SSHMaster.check

@pytest.mark.parametrize('stage', ['check', 'start', 'exec'])
@pytest.mark.parametrize('error', [FileNotFoundError(errno.ENOENT, 'synthetic missing ssh'),
                                   OSError(errno.EMFILE, 'synthetic fd exhaustion')])
def test_spawn_failure_is_unconfirmed_without_cleanup(client, test_env, tmp_path, stage, error):
    reg = client.app.state.registry
    master = SSHMaster(user='synthetic', host='invalid.test', control_path=str(tmp_path/'fake.sock'))
    master.exec_remote = MethodType(REAL_EXEC, master)
    master.check = AsyncMock(return_value=False)
    master.ensure_alive = (MethodType(REAL_CHECK if stage == 'check' else REAL_START, master)
                           if stage != 'exec' else AsyncMock())
    reg.ssh = master
    reg.refresh = AsyncMock(return_value={'7': _wi(7)})
    reg._qdel = AsyncMock()
    sentinel = object()
    reg._forwards['kept'] = sentinel
    with patch('asyncio.create_subprocess_exec', AsyncMock(side_effect=error)) as spawn, \
            patch.object(client._transport, 'raise_server_exceptions', False):
        response = client.delete('/v1/workers/7', headers=hdr(test_env['tokens']['superadmin']))
    assert reg._forwards['kept'] is sentinel
    reg._qdel.assert_not_awaited()
    spawn.assert_awaited_once()
    assert response.status_code == 502, response.status_code
    assert response.json()['stopped'] is False


@pytest.mark.parametrize('setup', ['directory', 'diagnostic_file'])
def test_reconnect_local_setup_failure_is_typed(tmp_path, setup):
    import asyncio
    from llm_gateway.ssh import SSHConnectionError
    master = SSHMaster(user='synthetic', host='invalid.test', control_path=str(tmp_path/'fake.sock'))
    master.check = AsyncMock(return_value=False)
    target = ('llm_gateway.ssh.Path.mkdir' if setup == 'directory'
              else 'llm_gateway.ssh.tempfile.TemporaryFile')
    error = OSError(errno.EMFILE, 'synthetic setup failure')
    with patch(target, side_effect=error), patch('asyncio.create_subprocess_exec', AsyncMock()) as spawn:
        with pytest.raises(SSHConnectionError) as caught:
            asyncio.run(REAL_START(master))
    assert caught.value.__cause__ is error
    assert master.last_start_error
    spawn.assert_not_awaited()


def test_authority_callback_oserror_is_not_classified_as_ssh(tmp_path):
    import asyncio
    master = SSHMaster(user='synthetic', host='invalid.test', control_path=str(tmp_path/'fake.sock'))
    master.ensure_alive = AsyncMock()
    error = OSError(errno.EACCES, 'synthetic authority failure')
    with patch('asyncio.create_subprocess_exec', AsyncMock()) as spawn:
        with pytest.raises(OSError) as caught:
            asyncio.run(REAL_EXEC(master, ['synthetic'], before_dispatch=AsyncMock(side_effect=error)))
    assert caught.value is error
    spawn.assert_not_awaited()


def test_spawn_error_preserves_cause_without_printing_arguments(tmp_path):
    import asyncio
    from llm_gateway.ssh import SSHConnectionError
    master = SSHMaster(user='synthetic', host='invalid.test', control_path=str(tmp_path/'fake.sock'))
    master.ensure_alive = AsyncMock()
    error = FileNotFoundError(errno.ENOENT, 'synthetic-secret-marker')
    with patch('asyncio.create_subprocess_exec', AsyncMock(side_effect=error)):
        with pytest.raises(SSHConnectionError) as caught:
            asyncio.run(REAL_EXEC(master, ['synthetic-secret-marker']))
    assert caught.value.__cause__ is error
    assert 'synthetic-secret-marker' not in str(caught.value)
