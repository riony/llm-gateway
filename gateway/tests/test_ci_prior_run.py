"""Offline regressions for the Actions planner; no GitHub calls."""
import importlib.util
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("previous_ci_pass", ROOT / ".github/scripts/previous_ci_pass.py")
P = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(P)
SHA = "a" * 40


def jobs():
    return [dict(name=n, head_sha=SHA, status="completed", conclusion="success")
            for n in P.EXPECTED_JOBS]


def run(**kwargs):
    return dict(dict(id=42, run_attempt=2, name="ci", head_sha=SHA,
                     status="completed", conclusion="success"), **kwargs)


def test_exact_jobs_pass_in_any_order():
    assert P.fully_passed(list(reversed(jobs())), SHA)


@pytest.mark.parametrize("change", ["missing", "extra", "renamed", "duplicate", "wrong_sha",
                                    "skipped", "failure", "cancelled", "running", "no_sha"])
def test_incomplete_or_unrelated_success_is_not_validation(change):
    rows = jobs()
    if change == "missing":
        rows.pop()
    elif change == "extra":
        rows.append(dict(rows[0], name="unrelated"))
    elif change == "renamed":
        rows[0]["name"] = "unrelated"
    elif change == "duplicate":
        rows[0] = rows[1].copy()
    elif change == "wrong_sha":
        rows[0]["head_sha"] = "b" * 40
    elif change == "no_sha":
        del rows[0]["head_sha"]
    elif change == "running":
        rows[0]["status"] = "in_progress"
    else:
        rows[0]["conclusion"] = change
    assert not P.fully_passed(rows, SHA)


@pytest.mark.parametrize("override", [dict(head_sha="b" * 40), dict(id=99), dict(name="other"),
                                     dict(status="in_progress"), dict(conclusion="failure")])
def test_run_must_itself_match(override):
    calls = []
    def api(endpoint):
        calls.append(endpoint)
        return [{"workflow_runs": [run(**override)]}]
    assert P.previous_pass("owner/repo", SHA, "99", api) == ""
    assert len(calls) == 1


def test_all_pages_and_current_attempt_are_checked():
    calls = []
    def api(endpoint):
        calls.append(endpoint)
        if "/attempts/" in endpoint:
            return [{"jobs": jobs()[:2]}, {"jobs": jobs()[2:]}]
        return [{"workflow_runs": []}, {"workflow_runs": [run()]}]
    assert P.previous_pass("owner/repo", SHA, "99", api) == "42"
    assert "/workflows/ci.yml/runs?head_sha=" + SHA in calls[0]
    assert "/runs/42/attempts/2/jobs?" in calls[1]


def test_no_prior_full_run_is_not_a_pass():
    assert P.previous_pass("o/r", SHA, "99", lambda _: [{"workflow_runs": []}]) == ""


def test_api_failure_propagates():
    def api(_):
        raise subprocess.CalledProcessError(1, "gh")
    with pytest.raises(subprocess.CalledProcessError):
        P.previous_pass("o/r", SHA, "99", api)


def test_workflow_invokes_checker_with_failure_propagation():
    workflow = (ROOT / ".github/workflows/ci.yml").read_text()
    assert 'passed_run=$(python3 .github/scripts/previous_ci_pass.py)' in workflow
    assert 'set -euo pipefail' in workflow
    assert '"$n" -ge 5' not in workflow


def test_an_extra_job_on_later_page_is_rejected():
    def api(endpoint):
        if "/attempts/" in endpoint:
            return [{"jobs": jobs()}, {"jobs": [dict(jobs()[0], name="unexpected")]}]
        return [{"workflow_runs": [run()]}]
    assert P.previous_pass("o/r", SHA, "99", api) == ""


def test_jobs_api_failure_propagates():
    def api(endpoint):
        if "/attempts/" in endpoint:
            raise subprocess.CalledProcessError(1, "gh")
        return [{"workflow_runs": [run()]}]
    with pytest.raises(subprocess.CalledProcessError):
        P.previous_pass("o/r", SHA, "99", api)


def test_cli_reads_only_paginated_api_and_prints_validated_id(tmp_path):
    import os
    import sys
    fake_gh = tmp_path / "gh"
    fake_gh.write_text(
        f"#!{sys.executable}\nimport json,sys\n"
        "assert sys.argv[1:4] == ['api', '--paginate', '--slurp']\n"
        f"runs = {repr([{'workflow_runs': [run()]}])}\n"
        f"jobs = {repr([{'jobs': jobs()}])}\n"
        "print(json.dumps(jobs if '/attempts/2/jobs?' in sys.argv[4] else runs))\n"
    )
    fake_gh.chmod(0o700)
    env = dict(os.environ, PATH=str(tmp_path), GITHUB_REPOSITORY="o/r", GITHUB_SHA=SHA,
               GITHUB_RUN_ID="99")
    result = subprocess.run([sys.executable, str(ROOT / ".github/scripts/previous_ci_pass.py")],
                            env=env, capture_output=True, text=True, timeout=5)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "42"


@pytest.mark.parametrize("event,expected_rc", [("push", 7), ("workflow_dispatch", 0)])
def test_workflow_api_error_fails_closed_and_manual_run_always_runs_all(tmp_path, event, expected_rc):
    import os
    import sys
    import textwrap
    workflow = (ROOT / ".github/workflows/ci.yml").read_text()
    block = workflow.split("        id: plan\n", 1)[1].split("        run: |\n", 1)[1]
    plan = textwrap.dedent(block.split("      - uses:", 1)[0])
    fake_gh = tmp_path / "gh"
    fake_gh.write_text("#!/bin/sh\nexit 7\n")
    fake_gh.chmod(0o700)
    output = tmp_path / "output"
    env = dict(os.environ, PATH=f"{tmp_path}:{Path(sys.executable).parent}:/usr/bin:/bin",
               EVENT=event, BEFORE="", PR_BASE="", GITHUB_REPOSITORY="o/r", GITHUB_SHA=SHA,
               GITHUB_RUN_ID="99", GITHUB_OUTPUT=str(output), GITHUB_STEP_SUMMARY=str(tmp_path / "summary"))
    result = subprocess.run(["bash", "-c", plan], cwd=ROOT, env=env,
                            capture_output=True, text=True, timeout=5)
    if expected_rc:
        assert result.returncode != 0
        assert not output.exists(), "API failure was turned into a successful plan"
    else:
        assert result.returncode == 0, result.stderr
        assert output.read_text().strip() == "runtime=true"
