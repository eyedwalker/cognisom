"""Merging to main now deploys cognisom.com. These are the guards on that.

Until 2026-12-15 this workflow built the image, pushed it to ECR and
stopped, on the stated principle that "rolling it out stays a deliberate
act rather than a side effect of merging". That principle was written
when the only automated path was an ECS deploy targeting a cluster that
does not exist, and its cost was measured on 2026-12-14: the image for
main's tip was built, pushed, and never rolled out, so the site served a
commit older than main until somebody noticed by hand.

So the rollout is automatic now. What that buys in freshness it pays for
in blast radius: a merge reaches production without a human in between.
Every assertion here is a condition that used to be supplied by the
human who typed the SSM command, and is now supplied by nothing else.

The failure these guard against is not a crash. It is a condition
quietly loosened -- an `if` shortened, a `|| true` added to keep a flaky
step green, `cancel-in-progress` flipped to tidy up queued runs -- in a
file nobody reads on the merge that needs it to be right.

Static checks on the workflow text. Nothing here runs AWS, Docker or
a deploy. The things that cannot be checked statically are named in
``test_the_rollout_cannot_be_checked_here`` at the bottom.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
WORKFLOW = REPO / ".github" / "workflows" / "deploy.yml"

#: The production web host. The rollout targets this and nothing else.
INSTANCE_ID = "i-045606a6ff1b09070"

#: The shim on the box, which fetches this repository and execs
#: deploy/deploy-apps-server.sh out of the checkout. See
#: tests/test_the_deploy_wrapper_cannot_drift.py.
WRAPPER_PATH = "/opt/cognisom/bin/deploy-apps-server.sh"


def _job(text: str, name: str) -> str:
    """Return the text of one job block.

    Jobs sit at two-space indent under ``jobs:``; the block ends at the
    next line with two-space indent that is not blank or a comment.
    Parsed by indentation rather than with PyYAML on purpose: PyYAML is
    not in requirements.txt (it is here only as a transformers
    dependency), and a guard on the deploy must not be the one test that
    fails when a transitive dependency moves.
    """
    lines = text.splitlines()
    start = next(
        (i for i, ln in enumerate(lines) if ln == f"  {name}:"), None
    )
    assert start is not None, f"no job named {name!r} in {WORKFLOW}"
    out = []
    for ln in lines[start + 1:]:
        if ln.strip() and not ln.lstrip().startswith("#"):
            if len(ln) - len(ln.lstrip()) <= 2:
                break
        out.append(ln)
    return "\n".join(out)


def _code(text: str) -> str:
    """Drop whole-line comments.

    Every assertion below must match a line that RUNS, and this file's
    first draft failed four of its own checks by matching the comments
    that explain each hazard: the prose "`--pull 70dd5c7` dies with
    manifest unknown" satisfied a search for `--pull`, and "No `|| true`
    on the verdict" satisfied a search for `|| true`. A substring check
    cannot tell a call from the comment recording its absence, and the
    comment is usually the better-worded of the two.

    Whole-line only. A trailing `# ...` is not stripped, because `#` also
    appears inside shell strings and this is not a shell parser.
    """
    return "\n".join(
        ln for ln in text.splitlines() if not ln.lstrip().startswith("#")
    )


@pytest.fixture(scope="module")
def workflow() -> str:
    assert WORKFLOW.is_file(), f"{WORKFLOW} is gone"
    return WORKFLOW.read_text()


@pytest.fixture(scope="module")
def deploy(workflow) -> str:
    """The deploy job with its commentary removed. See ``_code``."""
    return _code(_job(workflow, "deploy"))


@pytest.fixture(scope="module")
def deploy_prose(workflow) -> str:
    """The deploy job as written, comments included."""
    return _job(workflow, "deploy")


# ── a red suite must not be able to reach production ─────────────────

def test_the_rollout_waits_on_the_build_which_waits_on_the_tests(workflow, deploy):
    """`deploy` -> `build-and-push` -> `test`, so a failing test blocks it.

    Asserted as a chain rather than as "deploy needs test" because that
    is how it is actually written, and a chain is what can be broken in
    the middle without either end looking wrong.
    """
    assert re.search(r"^\s*needs:\s*build-and-push\s*$", deploy, re.M), (
        "the deploy job must be `needs: build-and-push`; without it a "
        "rollout can start beside the build instead of after it"
    )
    build = _code(_job(workflow, "build-and-push"))
    assert re.search(r"^\s*needs:\s*test\s*$", build, re.M), (
        "build-and-push must stay `needs: test`, or the chain that keeps "
        "a red suite away from production is broken one link up"
    )


# ── the three things the `if` has to exclude ─────────────────────────

def _if_clause(job: str) -> str:
    m = re.search(r"^\s*if:\s*[|>]-?\s*\n((?:\s+.+\n)+?)(?=\s*\w[\w-]*:)", job, re.M)
    assert m, "the deploy job has no multi-line `if:` guard at all"
    return " ".join(m.group(1).split())


def test_a_pull_request_never_deploys(deploy):
    """A PR runs the test job only. It also holds production credentials."""
    clause = _if_clause(deploy)
    assert "github.event_name != 'pull_request'" in clause, (
        f"the deploy `if` must exclude pull requests; it reads: {clause}"
    )


def test_no_branch_but_main_deploys(deploy):
    """A push to any other branch must not reach cognisom.com."""
    clause = _if_clause(deploy)
    assert "github.ref == 'refs/heads/main'" in clause, (
        f"the deploy `if` must pin refs/heads/main; it reads: {clause}"
    )


def test_a_gpu_build_never_reaches_the_web_host(workflow, deploy):
    """`enable_gpu` tags Dockerfile.gpu with the commit sha as well.

    This is the non-obvious one, and the reason it is pinned. The build
    step tags every image it makes with `${{ github.sha }}`, whichever
    Dockerfile it used -- so for a GPU dispatch the commit-sha tag names
    the GPU image. A rollout that pulls by commit sha would put that
    image on the production web host. The exclusion lives in the `if`;
    the premise it rests on lives in the build step, so both are checked
    here. Deleting either makes this test fail.
    """
    clause = _if_clause(deploy)
    assert "github.event.inputs.enable_gpu != 'true'" in clause, (
        f"the deploy `if` must exclude GPU builds; it reads: {clause}"
    )
    build = _code(_job(workflow, "build-and-push"))
    assert "Dockerfile.gpu" in build, (
        "the GPU exclusion above exists because enable_gpu selects "
        "Dockerfile.gpu. If that is gone, re-derive the exclusion rather "
        "than deleting this assertion."
    )
    assert re.search(r'-t "\$IMAGE:\$\{\{ github\.sha \}\}"', build), (
        "the premise of the GPU exclusion is that the build tags EVERY "
        "image with the commit sha, GPU included. That tag is no longer "
        "in the build step, so re-check whether the exclusion still "
        "describes the hazard."
    )


# ── a rollout in flight must not be interrupted ──────────────────────

def test_two_merges_cannot_roll_out_at_once(deploy):
    """Concurrent rollouts would race on `docker rename` on one box."""
    assert re.search(r"^\s*concurrency:\s*$", deploy, re.M), (
        "the deploy job needs a `concurrency:` group, or two merges in "
        "quick succession run deploy-apps-server.sh at the same time on "
        "the same host and race on the container rename"
    )
    assert re.search(r"^\s*group:\s*deploy-production\s*$", deploy, re.M)


def test_a_rollout_is_never_cancelled_midway(deploy):
    """Cancelling between `docker stop` and the health check leaves it down.

    `cancel-in-progress: true` is the tidy-looking default and it is
    wrong here: the window it would cancel inside is the one where the
    old container is already stopped and the new one is not yet healthy.
    """
    assert re.search(r"^\s*cancel-in-progress:\s*false\s*$", deploy, re.M), (
        "cancel-in-progress must be false for the deploy job: a "
        "cancellation mid-swap takes the site down with no job left "
        "watching it, and the rollback container is only named, not used"
    )


# ── what gets pulled ─────────────────────────────────────────────────

def test_the_rollout_pulls_the_full_commit_sha(deploy):
    """ECR holds no short tag, and `latest` is not this commit.

    Two separate failures are pinned here. `--pull <short sha>` dies with
    `manifest unknown` (it did, on the first rollout of 2026-12-15).
    `--pull latest` is worse: it succeeds, and deploys whatever won the
    last race for that tag -- on 2026-12-10 `latest` landed on the
    PREDECESSOR of main's tip.
    """
    # `${{ github.sha }}` contains spaces, so a bare `(\S+)` captures
    # `${{` and reports the correct workflow as broken.
    m = re.search(r"--pull\s+(\$\{\{[^}]*\}\}|\S+)", deploy)
    assert m, "the rollout step does not pass --pull at all"
    arg = m.group(1)
    assert arg == "${{ github.sha }}", (
        f"the rollout must pull `${{{{ github.sha }}}}` (the full 40-char "
        f"sha), not {arg!r}"
    )
    assert "--pull latest" not in deploy
    assert WRAPPER_PATH in deploy, (
        f"the rollout must go through the shim at {WRAPPER_PATH}, so the "
        "deploy logic comes from this repository rather than from a copy "
        "on the box"
    )
    assert INSTANCE_ID in deploy, f"the rollout must target {INSTANCE_ID}"


# ── the verdict must be able to fail ─────────────────────────────────

def test_the_ssm_verdict_is_not_suppressed(deploy):
    """The ECS deploy this replaces failed for four months behind `|| true`.

    Fetching the log afterwards is allowed to fail -- that is a
    convenience. The line that decides whether the job passed is not.
    """
    status_check = re.search(
        r'if \[ "\$STATUS" != "Success" \]; then(.+?)fi', deploy, re.S
    )
    assert status_check, (
        "the rollout step must compare the SSM status against Success and "
        "exit non-zero; without it a Failed rollout reports a green deploy"
    )
    assert "exit 1" in status_check.group(1)

    for line in deploy.splitlines():
        if "|| true" in line:
            assert "get-command-invocation" in line or "StandardOutput" in line \
                or "StandardError" in line, (
                    f"`|| true` on a line that is not a log fetch: {line.strip()}"
                )


def test_the_poll_loop_can_actually_wait(deploy):
    """`until ...; case ... esac; do ... done` ends on its first pass.

    A `case` with no matching pattern returns 0, which satisfies the
    `until`, so the loop exits immediately and the status is read once.
    This cost a real debugging session on 2026-12-14. Pinned as "the
    loop is a for/while with an explicit break", which is the shape that
    does not have the bug.
    """
    assert "until " not in deploy, (
        "the rollout poll loop must not be an `until` guarded by a `case`"
    )
    assert re.search(r"case \"\$STATUS\" in", deploy)
    assert re.search(r"Success\|Failed\|Cancelled\|TimedOut\) break", deploy), (
        "the poll must break on every terminal status, not only Success, "
        "or a Failed rollout spins until the step times out"
    )


# ── the site, not the container, is what was deployed ────────────────

def test_the_rollout_is_verified_from_outside(deploy):
    """A green rollout is not a correct site.

    The container's own health check polls port 5000 from INSIDE the
    container, which is why four months of /api/* 502s stayed green.
    The check that matters reads what the public gets: step 6 of
    deploy-apps-server.sh regenerates /audit.html from the image now
    serving and stamps the commit into it, so finding this commit there
    proves the rollout reached the public and not merely that a
    container started.
    """
    # Asserted as "something FETCHES audit.html", not as "audit.html is
    # mentioned". Repointing the curl at https://cognisom.com/ survived
    # the mention form of this check: the word still appeared in the
    # step's own progress message, so the guard passed while the thing
    # it guards was gone.
    assert re.search(r"curl[^\n]*cognisom\.com/audit\.html", deploy), (
        "the deploy job must FETCH https://cognisom.com/audit.html and "
        "look for this commit in it; a container health check cannot see "
        "nginx, and the landing page is the same HTML shell for every URL"
    )
    assert "api/health" in deploy, (
        "/api/health 502'd for four months while the container was "
        "healthy; it is checked from the outside for that reason"
    )
    assert re.search(r"SERVED\s*!=\s*\"?yes", deploy) or 'SERVED" != "yes' in deploy, (
        "the audit.html check must fail the job when the commit is "
        "absent, not just print that it is"
    )


def test_the_verification_does_not_grep_through_a_pipe(deploy):
    """`curl | grep -q` fails the step on a SUCCESSFUL match.

    grep exits at the first match, curl takes SIGPIPE and exits 23, and
    `set -o pipefail` then fails the pipeline -- so the check reports
    failure precisely when it found what it was looking for. The
    verification captures the body first and tests it with `case`.
    """
    verify = deploy[deploy.index("Verify cognisom.com"):] \
        if "Verify cognisom.com" in deploy else ""
    assert verify, "there is no verification step in the deploy job"
    assert not re.search(r"curl[^\n|]*\|\s*grep\s+-q", verify), (
        "do not pipe curl into `grep -q` under pipefail; capture the "
        "body and match it with `case`"
    )


# ── and what these checks cannot see ─────────────────────────────────

def test_the_rollout_cannot_be_checked_here():
    """Named so the gap is in the report rather than only in my head.

    Static text checks cannot tell whether:

      * the CI credentials still carry ssm:SendCommand (they did on
        2026-12-15: the github-actions-cognisom user has ssm:* on *);
      * the SSM agent on apps-server is online;
      * deploy-apps-server.sh still keeps the pull ahead of the swap,
        which is the property that makes a bad image fail safe --
        tests/test_deploy_prunes_only_superseded_cognisom.py and
        tests/test_the_deploy_gives_the_cache_a_home.py cover parts of
        that script, not this one;
      * GitHub evaluates the `if` clause the way this file reads it.

    The first rollout through this job is the only thing that checks
    those, so watch it rather than trusting a green file.
    """
    assert WORKFLOW.is_file()


def test_the_checks_above_read_code_and_not_commentary():
    """Guards the surface every other assertion in this file matches on.

    This file's first draft failed four of its own checks against a
    correct workflow, because the hazards it looks for are also spelled
    out in the comments warning against them. ``_code`` is what makes
    those checks mean something; without it they pass on a workflow that
    merely *mentions* `--pull ${{ github.sha }}` in prose.
    """
    sample = (
        "      # No `|| true` on the verdict, and never `--pull 70dd5c7`.\n"
        '      run: aws ssm send-command --pull ${{ github.sha }}\n'
    )
    stripped = _code(sample)
    assert "|| true" not in stripped
    assert "70dd5c7`" not in stripped
    assert "--pull ${{ github.sha }}" in stripped, (
        "stripping comments must not also remove the running lines"
    )
