"""Mutations of synthetic source files; never import or run gateway commands."""
import json

import pytest

from remote_command_inventory import assert_reviewed_inventory, collect_inventory


@pytest.fixture
def inventory(tmp_path):
    package = tmp_path / "package"
    package.mkdir()
    source = package / "workers.py"
    source.write_text('''COMMAND = "qstat 123"
def build_command():
    return COMMAND
async def read(ssh):
    argv = ["bash", "-lc", build_command()]
    return await ssh.exec_remote(argv)
''')
    manifest = tmp_path / "reviewed.json"
    entries = collect_inventory(package)
    for entry in entries.values():
        entry["review"] = "Synthetic qstat read"
    manifest.write_text(json.dumps(entries))
    return package, source, manifest


@pytest.mark.parametrize("mutation", [
    'async def cancel(ssh):\n    await ssh.exec_remote(["qdel", "123"])\n',
    'async def cancel(ssh):\n    argv = ["qdel", "123"]\n    await ssh.exec_remote(argv)\n',
    'async def cancel(ssh):\n    cmd = "qdel 123"\n    await ssh.exec_remote(["bash", "-lc", cmd])\n',
    'async def cancel(ssh):\n    execute = ssh.exec_remote\n    await execute(["qdel", "123"])\n',
    'async def cancel(ssh):\n    execute = getattr(ssh, "exec_remote")\n    await execute(["qdel", "123"])\n',
])
@pytest.mark.parametrize("nested", [False, True])
def test_new_remote_commands_require_review(inventory, mutation, nested):
    package, source, manifest = inventory
    if nested:
        sub = package / "new_backend"
        sub.mkdir()
        source = sub / "cancel.py"
        source.write_text("")
    source.write_text(source.read_text() + mutation)
    with pytest.raises(AssertionError, match="Unreviewed remote-command"):
        assert_reviewed_inventory(package, manifest)


@pytest.mark.parametrize("before,after", [
    ('COMMAND = "qstat 123"', 'COMMAND = "qdel 123"'),
    ('return COMMAND', 'return "qdel 123"'),
    ('argv = ["bash", "-lc", build_command()]', 'argv = ["qdel", "123"]'),
])
def test_changed_builder_or_variable_requires_review(inventory, before, after):
    package, source, manifest = inventory
    source.write_text(source.read_text().replace(before, after))
    with pytest.raises(AssertionError, match="Unreviewed remote-command"):
        assert_reviewed_inventory(package, manifest)


def test_comments_and_line_numbers_do_not_require_inventory_update(inventory):
    package, source, manifest = inventory
    source.write_text("# A comment and an extra blank line\n\n" + source.read_text())
    assert_reviewed_inventory(package, manifest)


def test_removing_a_reviewed_reference_requires_review(inventory):
    package, source, manifest = inventory
    source.unlink()
    with pytest.raises(AssertionError, match="Unreviewed remote-command"):
        assert_reviewed_inventory(package, manifest)
