"""Print a prior fully validated run ID, or nothing. API failures fail closed."""
import json
import os
import subprocess

EXPECTED_JOBS = sorted(("lint-and-validate", "test (3.11)",
                        "test (3.12)", "test-postgres"))


def api_pages(endpoint):
    result = subprocess.run(
        ["gh", "api", "--paginate", "--slurp", endpoint],
        check=True, capture_output=True, text=True,
    )
    return json.loads(result.stdout)


def fully_passed(jobs, sha):
    return (
        sorted(job.get("name", "") for job in jobs) == EXPECTED_JOBS
        and all(job.get("head_sha") == sha
                and job.get("status") == "completed"
                and job.get("conclusion") == "success" for job in jobs)
    )


def previous_pass(repo, sha, current_run, api=api_pages):
    for page in api(f"repos/{repo}/actions/workflows/ci.yml/runs?head_sha={sha}&status=success&per_page=100"):
        for run in page["workflow_runs"]:
            # Check returned data, not merely the API's query filter.
            if (run.get("head_sha") != sha or str(run["id"]) == str(current_run)
                    or run.get("name") != "ci" or run.get("status") != "completed"
                    or run.get("conclusion") != "success"):
                continue
            # Pin jobs to the attempt whose result we just read, including pagination.
            pages = api(f"repos/{repo}/actions/runs/{run['id']}/attempts/{run['run_attempt']}/jobs?per_page=100")
            jobs = [job for p in pages for job in p["jobs"]]
            if fully_passed(jobs, sha):
                return str(run["id"])
    return ""


if __name__ == "__main__":
    print(previous_pass(os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_SHA"],
                        os.environ["GITHUB_RUN_ID"]))
