"""Integration tests for the v3 RBAC changes.

Tests the full FastAPI app with mocked SSH (no cluster connection needed).
Verifies:
  - New RBAC endpoints work (group management, user listing, /v1/me/usage)
  - Delegation matrix is enforced (owner → admin → member)
  - Existing features still work (health, models, failover wiring, overview)
  - Security: cross-group access blocked, role escalation blocked, forgery blocked
"""
import tempfile, shutil, os, json, time
from pathlib import Path
from unittest.mock import AsyncMock, patch, MagicMock
import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def test_env():
    """Create a temp environment with model TOMLs, group TOMLs, and tokens."""
    tmpdir = Path(tempfile.mkdtemp())
    models_dir = tmpdir / "models"
    groups_dir = tmpdir / "groups"
    models_dir.mkdir()
    groups_dir.mkdir()
    tokens_file = tmpdir / "tokens.json"

    (models_dir / "glm-5.2.toml").write_text("""
[model]
name = "glm-5.2"
[backend]
name = "sglang"
[pbs]
project = "hpc_test"
queue = "SCHEDULER_QUEUE"
nodes = 1
gpus_per_node = 8
ncpus = 96
mem = "1000gb"
walltime = "12:00:00"
[gateway]
served_model_name = "glm-5.2"
idle_timeout_minutes = 60
""")

    (models_dir / "glm-5.2-mini.toml").write_text("""
[model]
name = "glm-5.2-mini"
[backend]
name = "sglang"
[pbs]
project = "hpc_test"
queue = "SCHEDULER_QUEUE"
nodes = 1
gpus_per_node = 1
ncpus = 32
mem = "250gb"
walltime = "12:00:00"
[gateway]
served_model_name = "glm-5.2-mini"
idle_timeout_minutes = 60
""")

    (groups_dir / "gateway-admin.toml").write_text("""
[group]
name = "gateway-admin"
pbs_project = "hpc_test"
queue = "SCHEDULER_QUEUE"
[cluster]
ssh_user = ""
ssh_key = ""
[serving]
models = ["glm-5.2"]
idle_timeout_minutes = 60
""")

    (groups_dir / "cs101.toml").write_text("""
[group]
name = "cs101"
pbs_project = "as_eee_cs101"
queue = "SCHEDULER_QUEUE"
max_monthly_tokens = 1000000
[cluster]
ssh_user = "cs101_svc"
ssh_key = ""
[serving]
models = ["glm-5.2"]
idle_timeout_minutes = 30
""")

    config_toml = tmpdir / "config.toml"
    config_toml.write_text(f"""
[gateway]
bind_host = "127.0.0.1"
bind_port = 8080
[cluster]
user = "test"
host = "localhost"
[models]
dir = "{models_dir}"
[groups]
dir = "{groups_dir}"
[auth]
tokens_file = "{tokens_file}"
""")

    old_env = os.environ.get("LLM_GATEWAY_CONFIG")
    os.environ["LLM_GATEWAY_CONFIG"] = str(config_toml)

    from llm_gateway.config import load as load_config
    cfg = load_config(str(config_toml))
    cfg.ssh_master_path = str(tmpdir / "ssh-test.sock")
    cfg.failover_role_file = tmpdir / "role"
    cfg.portal_sessions_db = str(tmpdir / "portal-sessions.db")
    cfg.usage_db_path = str(tmpdir / "usage.db")

    # Issue tokens
    store = cfg.token_store
    sa_token, _ = store.issue("operator", group="gateway-admin", role="owner")
    po_token, _ = store.issue("prof_tan", group="cs101", role="owner")
    pa_token, _ = store.issue("ta_wang", group="cs101", role="admin")
    m_token, _ = store.issue("student1", group="cs101", role="member")
    m2_token, _ = store.issue("student2", group="gateway-admin", role="member")
    ml_token, _ = store.issue("student_locked", group="gateway-admin", role="member",
                              allowed_models=["glm-5.2"])

    yield {
        "cfg": cfg,
        "tokens": {
            "superadmin": sa_token,
            "project_owner": po_token,
            "project_admin": pa_token,
            "member": m_token,
            "member_other": m2_token,
            "member_locked": ml_token,
        },
        "tmpdir": tmpdir,
    }

    if old_env:
        os.environ["LLM_GATEWAY_CONFIG"] = old_env
    elif "LLM_GATEWAY_CONFIG" in os.environ:
        del os.environ["LLM_GATEWAY_CONFIG"]
    shutil.rmtree(tmpdir, ignore_errors=True)


def hdr(token):
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def client(test_env):
    """Create a TestClient with mocked SSH and background tasks."""
    from llm_gateway.main import build_app
    cfg = test_env["cfg"]
    # Patch UsageDB to use a temp path so tests work on read-only filesystems
    import llm_gateway.usage as usage_mod
    _orig_init = usage_mod.UsageDB.__init__
    def _mock_init(self, path):
        import tempfile as _tf
        _orig_init(self, Path(_tf.mktemp(suffix=".db", dir=str(test_env["tmpdir"]))))
    usage_mod.UsageDB.__init__ = _mock_init

    # NEVER share a control socket with a real gateway (2026-09-07): OpenSSH's mux
    # client connects to whatever master listens at ControlPath regardless of the
    # user@host given, so with the default path the test app's exec_remote ran
    # `find`/`qstat`/`rm -f` on the PRODUCTION head through the standby gateway's
    # master (proved: SSHMaster(user="test", host="localhost") answered
    # `HEAD_NODE`). One guard (empty-qstat != reap) stood between the test
    # reaper and the live registry. Unique socket path + class-level mocks below.
    # Also redirect failover_role_file and portal_sessions_db into tmpdir before
    # build_app() so externally collected tests (run without conftest) never touch
    # ~/.config/llm-gateway/role or ~/.config/llm-gateway/portal-sessions.db.
    cfg.ssh_master_path = str(test_env["tmpdir"] / "ssh-test.sock")
    if cfg.failover_role_file == Path.home() / ".config" / "llm-gateway" / "role":
        cfg.failover_role_file = test_env["tmpdir"] / "role"
    if not getattr(cfg, "portal_sessions_db", ""):
        cfg.portal_sessions_db = str(test_env["tmpdir"] / "portal-sessions.db")
    if not getattr(cfg, "usage_db_path", ""):
        cfg.usage_db_path = str(test_env["tmpdir"] / "usage.db")
    app = build_app(cfg)

    # Mock SSH start/check to avoid needing a real cluster
    async def mock_start(self):
        pass
    async def mock_check(self):
        return True
    async def mock_stop(self):
        pass
    async def mock_exec(self, argv, **kw):
        # "cluster unreachable" — every caller already treats rc!=0 as unknown,
        # never as empty. Tests that need a specific answer patch the instance.
        return 255, "", "tests: no cluster"
    async def mock_noop(self, *a, **kw):
        return None

    with patch("llm_gateway.ssh.SSHMaster.start", mock_start), \
         patch("llm_gateway.ssh.SSHMaster.check", mock_check), \
         patch("llm_gateway.ssh.SSHMaster.stop", mock_stop), \
         patch("llm_gateway.ssh.SSHMaster.ensure_alive", mock_noop), \
         patch("llm_gateway.ssh.SSHMaster.exec_remote", mock_exec), \
         patch("llm_gateway.ssh.SSHMaster.open_forward", mock_noop), \
         patch("llm_gateway.ssh.SSHMaster.cancel_forward", mock_noop):
        with TestClient(app) as c:
            yield c
    usage_mod.UsageDB.__init__ = _orig_init


class TestExistingFeatures:
    """Verify existing features still work after RBAC changes."""

    def test_health(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        assert "status" in r.json()
        assert "role" in r.json()

    def test_models_endpoint(self, client, test_env):
        r = client.get("/v1/models", headers=hdr(test_env["tokens"]["superadmin"]))
        assert r.status_code == 200
        assert any(m["id"] == "glm-5.2" for m in r.json()["data"])

    def test_failover_task_wired(self, client):
        """The failover loop task should be created at startup."""
        # Access the app state through the client
        assert client.app.state.failover_task is not None

    def test_replacement_task_wired(self, client):
        """The replacement loop task should be created at startup."""
        assert client.app.state.replacement_task is not None

    def test_ssh_master_wired(self, client):
        """SSH master should be initialized."""
        assert client.app.state.ssh is not None

    def test_admin_console_page(self, client):
        """The /admin HTML page should still be served."""
        r = client.get("/admin")
        assert r.status_code == 200
        assert "text/html" in r.headers.get("content-type", "")

    def test_overview_existing(self, client, test_env):
        """The existing /v1/admin/overview endpoint should work."""
        r = client.get("/v1/admin/overview",
                       headers=hdr(test_env["tokens"]["superadmin"]))
        assert r.status_code == 200
        data = r.json()
        assert "viewer" in data
        assert "groups" in data
        assert "tokens" in data
        assert "usage" in data


class TestRBACAdminConsole:
    """Test the admin console RBAC with the new admin role."""

    def test_superadmin_overview(self, client, test_env):
        r = client.get("/v1/admin/overview",
                       headers=hdr(test_env["tokens"]["superadmin"]))
        assert r.status_code == 200
        assert r.json()["viewer"]["superadmin"] is True
        assert len(r.json()["groups"]) >= 2

    def test_project_owner_overview_scoped(self, client, test_env):
        r = client.get("/v1/admin/overview",
                       headers=hdr(test_env["tokens"]["project_owner"]))
        assert r.status_code == 200
        data = r.json()
        assert data["viewer"]["superadmin"] is False
        assert all(g["name"] == "cs101" for g in data["groups"])

    def test_project_admin_overview(self, client, test_env):
        """Project admin (TA) can access admin console."""
        r = client.get("/v1/admin/overview",
                       headers=hdr(test_env["tokens"]["project_admin"]))
        assert r.status_code == 200

    def test_member_overview_403(self, client, test_env):
        r = client.get("/v1/admin/overview",
                       headers=hdr(test_env["tokens"]["member"]))
        assert r.status_code == 403


class TestGroupManagement:
    """Test super-admin group CRUD endpoints."""

    def test_sa_list_groups(self, client, test_env):
        r = client.get("/v1/admin/groups",
                       headers=hdr(test_env["tokens"]["superadmin"]))
        assert r.status_code == 200
        assert len(r.json()["groups"]) >= 2

    def test_owner_list_groups_403(self, client, test_env):
        r = client.get("/v1/admin/groups",
                       headers=hdr(test_env["tokens"]["project_owner"]))
        assert r.status_code == 403

    def test_sa_create_group(self, client, test_env):
        r = client.post("/v1/admin/groups",
                        headers=hdr(test_env["tokens"]["superadmin"]),
                        json={"name": "cs202", "pbs_project": "as_eee_cs202",
                              "queue": "SCHEDULER_QUEUE", "ssh_user": "cs202_svc",
                              "models": ["glm-5.2"]})
        assert r.status_code == 200
        assert r.json()["name"] == "cs202"
        assert "cs202" in test_env["cfg"].groups

    def test_sa_delete_group(self, client, test_env):
        # Create first
        client.post("/v1/admin/groups",
                    headers=hdr(test_env["tokens"]["superadmin"]),
                    json={"name": "temp", "pbs_project": "x", "queue": "SCHEDULER_QUEUE"})
        # Then delete
        r = client.delete("/v1/admin/groups/temp",
                          headers=hdr(test_env["tokens"]["superadmin"]))
        assert r.status_code == 200
        assert "temp" not in test_env["cfg"].groups

    def test_cannot_delete_default_group(self, client, test_env):
        r = client.delete("/v1/admin/groups/gateway-admin",
                          headers=hdr(test_env["tokens"]["superadmin"]))
        assert r.status_code == 400

    def test_create_duplicate_group_409(self, client, test_env):
        r = client.post("/v1/admin/groups",
                        headers=hdr(test_env["tokens"]["superadmin"]),
                        json={"name": "cs101", "pbs_project": "x"})
        assert r.status_code == 409


class TestUserManagement:
    """Test owner/admin self-service user listing and revocation."""

    def test_sa_list_users(self, client, test_env):
        r = client.get("/v1/admin/users",
                       headers=hdr(test_env["tokens"]["superadmin"]))
        assert r.status_code == 200
        assert r.json()["group"] == "all"
        assert r.json()["total"] >= 5

    def test_owner_list_users_scoped(self, client, test_env):
        r = client.get("/v1/admin/users",
                       headers=hdr(test_env["tokens"]["project_owner"]))
        assert r.status_code == 200
        data = r.json()
        assert data["group"] == "cs101"
        assert data["total"] == 3  # prof_tan, ta_wang, student1

    def test_admin_list_users(self, client, test_env):
        r = client.get("/v1/admin/users",
                       headers=hdr(test_env["tokens"]["project_admin"]))
        assert r.status_code == 200
        assert r.json()["total"] == 3

    def test_owner_revoke_own_group(self, client, test_env):
        # Issue a token to revoke
        r = client.post("/v1/admin/tokens",
                        headers=hdr(test_env["tokens"]["project_owner"]),
                        json={"user": "temp_user", "role": "member"})
        prefix = r.json()["prefix"]
        # Revoke it
        r = client.delete(f"/v1/admin/users/{prefix}",
                          headers=hdr(test_env["tokens"]["project_owner"]))
        assert r.status_code == 200

    def test_owner_revoke_cross_group_403(self, client, test_env):
        r = client.delete(f'/v1/admin/users/{test_env["tokens"]["member_other"][:12]}',
                          headers=hdr(test_env["tokens"]["project_owner"]))
        assert r.status_code == 403

    def test_sa_revoke_any(self, client, test_env):
        r = client.delete(f'/v1/admin/users/{test_env["tokens"]["member_other"][:12]}',
                          headers=hdr(test_env["tokens"]["superadmin"]))
        assert r.status_code == 200


class TestDelegationMatrix:
    """Test the 3-tier delegation matrix (owner → admin → member)."""

    def test_sa_issues_owner(self, client, test_env):
        r = client.post("/v1/admin/tokens",
                        headers=hdr(test_env["tokens"]["superadmin"]),
                        json={"user": "new_owner", "group": "cs101", "role": "owner"})
        assert r.status_code == 200

    def test_owner_issues_admin(self, client, test_env):
        r = client.post("/v1/admin/tokens",
                        headers=hdr(test_env["tokens"]["project_owner"]),
                        json={"user": "new_ta", "role": "admin"})
        assert r.status_code == 200
        assert r.json()["group"] == "cs101"  # forced to own group

    def test_owner_issues_owner_delegation(self, client, test_env):
        r = client.post("/v1/admin/tokens",
                        headers=hdr(test_env["tokens"]["project_owner"]),
                        json={"user": "co_owner", "role": "owner"})
        assert r.status_code == 200

    def test_admin_cannot_issue_owner(self, client, test_env):
        r = client.post("/v1/admin/tokens",
                        headers=hdr(test_env["tokens"]["project_admin"]),
                        json={"user": "fail", "role": "owner"})
        assert r.status_code == 403

    def test_admin_issues_member(self, client, test_env):
        r = client.post("/v1/admin/tokens",
                        headers=hdr(test_env["tokens"]["project_admin"]),
                        json={"user": "new_student", "role": "member"})
        assert r.status_code == 200

    def test_member_cannot_issue(self, client, test_env):
        r = client.post("/v1/admin/tokens",
                        headers=hdr(test_env["tokens"]["member"]),
                        json={"user": "fail", "role": "member"})
        assert r.status_code == 403

    def test_cross_group_issuance_blocked(self, client, test_env):
        r = client.post("/v1/admin/tokens",
                        headers=hdr(test_env["tokens"]["project_owner"]),
                        json={"user": "cross", "group": "gateway-admin", "role": "member"})
        assert r.status_code == 403


class TestEndUserSelfService:
    """Test /v1/me/usage endpoint."""

    def test_member_self_usage(self, client, test_env):
        r = client.get("/v1/me/usage", headers=hdr(test_env["tokens"]["member"]))
        assert r.status_code == 200
        data = r.json()
        assert data["user"] == "student1"
        assert data["group"] == "cs101"
        assert "current_month" in data
        assert "recent_requests" in data

    def test_sa_self_usage(self, client, test_env):
        r = client.get("/v1/me/usage", headers=hdr(test_env["tokens"]["superadmin"]))
        assert r.status_code == 200

    def test_no_auth_401(self, client):
        r = client.get("/v1/me/usage")
        assert r.status_code == 401


class TestWorkerScoping:
    """Test worker endpoint scoping."""

    def test_no_auth_401(self, client):
        r = client.get("/v1/workers")
        assert r.status_code == 401

    def test_member_can_view(self, client, test_env):
        r = client.get("/v1/workers", headers=hdr(test_env["tokens"]["member"]))
        assert r.status_code == 200

    def test_invalid_token_401(self, client):
        r = client.get("/v1/workers", headers={"Authorization": "Bearer bad"})
        assert r.status_code == 401


class TestSecurity:
    """Security-focused tests."""

    def test_token_forgery(self, client):
        r = client.get("/v1/admin/overview",
                       headers={"Authorization": "Bearer lgw_fake"})
        assert r.status_code == 401

    def test_role_escalation_blocked(self, client, test_env):
        r = client.post("/v1/admin/tokens",
                        headers=hdr(test_env["tokens"]["member"]),
                        json={"user": "hack", "role": "owner"})
        assert r.status_code == 403

    def test_group_injection_blocked(self, client, test_env):
        r = client.post("/v1/admin/tokens",
                        headers=hdr(test_env["tokens"]["project_owner"]),
                        json={"user": "hack", "group": "gateway-admin", "role": "member"})
        assert r.status_code == 403


class TestStopWorkerSecurity:
    """Test that non-superadmins cannot qdel unknown/arbitrary job IDs."""

    def test_owner_stop_unknown_job_404(self, client, test_env):
        """A scoped owner must NOT be able to qdel a job ID that isn't in the
        registry — it could belong to another group or be fabricated."""
        r = client.delete("/v1/workers/99999999",
                          headers=hdr(test_env["tokens"]["project_owner"]))
        assert r.status_code == 404

    def test_member_stop_worker_403(self, client, test_env):
        """Members cannot stop workers at all."""
        r = client.delete("/v1/workers/99999999",
                          headers=hdr(test_env["tokens"]["member"]))
        assert r.status_code == 403

    def test_superadmin_stop_unknown_job_allowed(self, client, test_env):
        """Super admin can attempt to stop any job ID. In the test env (no SSH),
        the registry will return an error — but it should NOT be 403 (ownership
        block) or 404 (ownership check). The superadmin bypass is correct."""
        r = client.delete("/v1/workers/99999999",
                          headers=hdr(test_env["tokens"]["superadmin"]))
        # Superadmin bypasses ownership check entirely. In the test env the
        # registry may return 200 (stop_worker swallows SSH errors) or 400.
        # The key assertion: it must NOT be 403 or 404 (ownership gates).
        assert r.status_code not in (403, 404), f"superadmin should bypass ownership check, got {r.status_code}"


class TestModelACL:
    """Per-token model allow-list (allowed_models) enforcement."""

    def _chat(self, client, headers, model):
        return client.post("/v1/chat/completions", headers=headers,
                           json={"model": model,
                                 "messages": [{"role": "user", "content": "hi"}]})

    def test_locked_non_allowed_model_403(self, client, test_env):
        r = self._chat(client, hdr(test_env["tokens"]["member_locked"]),
                       "glm-5.2-mini")
        assert r.status_code == 403
        # Assert on the error detail, not just the absence of success — an
        # unrelated worker-lookup 403 must not false-green this test.
        assert "glm-5.2-mini" in r.json()["detail"]

    def test_locked_allowed_model_not_acl_blocked(self, client, test_env):
        # The allowed model must pass the ACL gate. There is no live worker in
        # this harness, so it fails *downstream* (worker lookup), never with the
        # ACL 403. Assert on the absence of the ACL 403 specifically.
        r = self._chat(client, hdr(test_env["tokens"]["member_locked"]),
                       "glm-5.2")
        assert r.status_code != 403

    def test_empty_allowlist_is_unrestricted(self, client, test_env):
        # A default token (no allow-list) is not ACL-blocked on any name.
        r = self._chat(client, hdr(test_env["tokens"]["member"]),
                       "glm-5.2-mini")
        assert r.status_code != 403

    def test_listing_filtered_to_allowed(self, client, test_env):
        r = client.get("/v1/models",
                       headers=hdr(test_env["tokens"]["member_locked"]))
        assert r.status_code == 200
        ids = [m["id"] for m in r.json()["data"]]
        assert ids == ["glm-5.2"]  # second model filtered out

    def test_listing_unrestricted_shows_all(self, client, test_env):
        r = client.get("/v1/models", headers=hdr(test_env["tokens"]["member"]))
        assert r.status_code == 200
        ids = [m["id"] for m in r.json()["data"]]
        assert "glm-5.2" in ids and "glm-5.2-mini" in ids

    def test_allowed_models_survive_store_rewrite(self, test_env):
        # Issuing a second token forces _write_locked over the whole store via
        # asdict() — if allowed_models weren't serialized, this would silently
        # drop the first token's allow-list.
        from llm_gateway.tokens import TokenStore
        store = test_env["cfg"].token_store
        store.issue("second_user", group="cs101", role="member")
        fresh = TokenStore(store.path)
        rec = fresh.get_by_prefix(test_env["tokens"]["member_locked"][:12])
        assert rec is not None
        assert rec.allowed_models == ["glm-5.2"]

    def test_set_allowed_models_mutates_in_place(self, test_env):
        # The in-place mutate path: lock, verify persisted, clear, verify.
        from llm_gateway.tokens import TokenStore
        store = test_env["cfg"].token_store
        prefix = test_env["tokens"]["member"][:12]  # default (unrestricted) token
        assert store.set_allowed_models(prefix, ["glm-5.2"]) == ["glm-5.2"]
        rec = TokenStore(store.path).get_by_prefix(prefix)
        assert rec is not None and rec.allowed_models == ["glm-5.2"]
        assert store.set_allowed_models(prefix, []) == []
        rec2 = TokenStore(store.path).get_by_prefix(prefix)
        assert rec2 is not None and rec2.allowed_models == []
