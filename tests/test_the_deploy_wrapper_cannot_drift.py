"""The shim on the box must stay a shim.

``deploy/deploy-wrapper.sh`` is installed at
``/opt/cognisom/bin/deploy-apps-server.sh``. Its whole job is to fetch
this repository and exec ``deploy/deploy-apps-server.sh`` out of the
checkout, so that changing the deploy is a pull request rather than a
privileged write to a file nothing compares against anything.

That only holds while the wrapper stays empty of decisions. The failure
this guards is not a crash -- it is someone adding "just one" deploy
decision to the wrapper because the box is right there. One is enough:
the moment a choice about the rollout lives only on the server, the box
is a second source of truth again and the drift this file exists to end
is back, with no test failing and nothing to notice.

The drift was real. On 2026-12-08 the copy on apps-server hashed
identical to this repository at bd13503, the 2026-11-09 version: every
deploy change merged in the month between had been reviewed and never
run. tests/test_the_deploy_gives_the_cache_a_home.py pins what that
cost; this file pins the arrangement that stops it recurring.

These are static checks on two shell scripts. Nothing here runs SSM,
Docker or git.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
WRAPPER = REPO / "deploy" / "deploy-wrapper.sh"
INSTALLER = REPO / "deploy" / "install-wrapper-on-server.sh"
REAL = REPO / "deploy" / "deploy-apps-server.sh"

#: Where the shim is installed. Both scripts must agree on it, and the
#: wrapper must exec the real script from a checkout rather than run
#: whatever happens to sit at this path.
TARGET = "/opt/cognisom/bin/deploy-apps-server.sh"
CHECKOUT = "/opt/cognisom/src"


@pytest.fixture(scope="module")
def wrapper() -> str:
    assert WRAPPER.is_file(), f"{WRAPPER} is gone"
    return WRAPPER.read_text()


@pytest.fixture(scope="module")
def installer() -> str:
    assert INSTALLER.is_file(), f"{INSTALLER} is gone"
    return INSTALLER.read_text()


# ── the wrapper runs the repository's script, not its own ────────────

def test_the_wrapper_execs_the_real_script_from_the_checkout(wrapper):
    assert re.search(r'exec bash "\$CHECKOUT/\$REAL"', wrapper), (
        "the wrapper no longer execs the repository's deploy script out "
        "of the checkout, so the box is deciding the rollout again")
    assert 'REAL="deploy/deploy-apps-server.sh"' in wrapper, (
        "the wrapper points at some other script than the one this "
        "repository ships as the deploy")


def test_the_wrapper_passes_its_arguments_through(wrapper):
    """--pull <sha> has to reach the real script or every deploy is a
    deploy of whatever :latest happens to be."""
    assert re.search(r'exec bash "\$CHECKOUT/\$REAL" "\$@"', wrapper), (
        'the wrapper does not forward "$@", so --pull <sha> is dropped '
        "and the rollout silently targets something else")


def test_the_wrapper_pins_the_remote_every_run(wrapper):
    """A checkout repointed by hand would otherwise keep deploying from
    wherever it was pointed, invisibly."""
    assert "remote set-url origin" in wrapper, (
        "the wrapper trusts whatever origin the checkout has, so a "
        "repointed remote would deploy from another repository and "
        "nothing upstream would show it")
    assert wrapper.count(
        'REPO_URL="https://github.com/eyedwalker/cognisom.git"') == 1


def test_the_wrapper_refuses_to_re_enter_itself(wrapper):
    """A loop here runs as root, forever."""
    assert "COGNISOM_DEPLOY_WRAPPED" in wrapper, (
        "nothing stops the wrapper exec-ing itself; installed over the "
        "real script inside the checkout it would loop as root")


def test_the_wrapper_survives_github_being_down(wrapper):
    """Stale is recoverable. Unable to deploy during an incident is not."""
    assert "could not fetch" in wrapper, (
        "a failed fetch now aborts the deploy, so an outage at GitHub "
        "takes away the ability to roll production forward or back")


# ── the wrapper holds no deploy decisions ────────────────────────────

#: Words that only appear in a script that is DECIDING the rollout.
#: Each is in the real deploy script; none belongs in a shim.
DEPLOY_WORDS = (
    "docker run", "docker stop", "docker rm", "docker pull",
    "ecr get-login-password", "COGNITO_", "healthcheck", "health check",
    "--publish", "-p 8501", "rollback", "chown -R",
)


def test_the_wrapper_contains_no_deploy_logic(wrapper):
    body = "\n".join(
        line for line in wrapper.splitlines()
        if not line.lstrip().startswith("#"))
    found = [w for w in DEPLOY_WORDS if w.lower() in body.lower()]
    assert not found, (
        f"the wrapper has grown deploy logic: {found}. Every decision "
        "about the rollout belongs in deploy/deploy-apps-server.sh, "
        "where a pull request reviews it -- a decision that lives only "
        "in the shim lives only on the server")


def test_the_wrapper_stays_small(wrapper):
    """A size ceiling is a blunt instrument and it is the one that
    actually catches logic arriving a line at a time."""
    code = [line for line in wrapper.splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    assert len(code) < 60, (
        f"the wrapper is {len(code)} lines of code. It fetches a "
        "repository and execs one script; past about sixty lines it is "
        "doing something else, and that something is not reviewed by "
        "any deploy pull request")


def test_the_real_deploy_script_is_not_itself_the_wrapper():
    """Guards the recursion the wrapper's own check is the backstop for."""
    assert "exec bash \"$CHECKOUT/$REAL\"" not in REAL.read_text(), (
        "deploy/deploy-apps-server.sh looks like the wrapper; installed "
        "that way the deploy would recurse as root")


# ── the installer puts it where the wrapper expects ──────────────────

def test_the_installer_targets_the_path_the_box_actually_runs(installer):
    assert f'TARGET="{TARGET}"' in installer, (
        f"the installer no longer writes to {TARGET}, which is the path "
        "the SSM rollout command invokes; it would install the shim "
        "somewhere nothing runs")


def test_the_installer_and_the_wrapper_agree_on_the_checkout(
        wrapper, installer):
    assert CHECKOUT in wrapper and CHECKOUT in installer, (
        f"the wrapper and the installer disagree about {CHECKOUT}; the "
        "installer would clone to one place and the wrapper read from "
        "another, re-cloning on every deploy")


def test_the_installer_keeps_what_it_replaces(installer):
    """The real deploy script lived at that path for months."""
    assert ".bak" in installer, (
        "the installer overwrites the existing file without keeping a "
        "copy, so a bad wrapper cannot be undone from the box")


def test_the_installer_restores_with_cp_not_mv(installer):
    """mv would move the file and change its inode, owner and mode; the
    container's deploy path cares about all three."""
    assert "sudo cp /tmp/cognisom_wrapper.sh" in installer, (
        "the installer no longer writes the target with cp, so the "
        "destination's inode, owner and mode are not preserved")


def test_the_installer_can_check_without_writing(installer):
    """Answering 'is the box running what we ship?' must not require
    changing the box to find out."""
    assert "--check" in installer, (
        "the installer has no read-only mode, so verifying the box "
        "means writing to it")
    assert "CHECK_ONLY" in installer


def test_both_scripts_fail_loudly(wrapper, installer):
    for name, text in (("wrapper", wrapper), ("installer", installer)):
        assert re.search(r"^set -euo pipefail$", text, re.M), (
            f"the {name} does not set -euo pipefail, so a failed step "
            "part-way through is silent and the next step runs anyway")


# ── the wrapper actually works ───────────────────────────────────────
#
# Everything above reads the script as TEXT. A shell script that runs
# as root on production deserves better than a grep, and this
# repository's own history is the argument: three defects reached
# production through a suite of 5196 passing tests because every one of
# them checked source rather than behaviour.
#
# So these run the real wrapper, against a real git repository on disk,
# with a stand-in for the deploy script that records what it was given.
# No network, no SSM, no Docker -- the remote is a local path.

import os
import subprocess

GIT = ("git", "-c", "user.email=t@example.invalid", "-c", "user.name=t",
       "-c", "init.defaultBranch=main", "-c", "commit.gpgsign=false")

#: What the stand-in deploy script prints, so a test can tell that the
#: wrapper reached it and with which arguments.
STANDIN = """#!/usr/bin/env bash
echo "REAL-SCRIPT-RAN args=[$*]"
echo "MARKER=__MARKER__"
"""


def _origin(tmp_path, marker="v1"):
    """A git repository with deploy/deploy-apps-server.sh in it."""
    origin = tmp_path / "origin"
    (origin / "deploy").mkdir(parents=True)
    script = origin / "deploy" / "deploy-apps-server.sh"
    script.write_text(STANDIN.replace("__MARKER__", marker))
    script.chmod(0o755)
    subprocess.run([*GIT, "init", "-q", str(origin)], check=True)
    subprocess.run([*GIT, "-C", str(origin), "add", "-A"], check=True)
    subprocess.run([*GIT, "-C", str(origin), "commit", "-qm", marker],
                   check=True)
    return origin


def _wrapper_pointed_at(tmp_path, origin):
    """The real wrapper, with only its remote URL redirected.

    Rewritten rather than parameterised: the shipped script pins its
    remote on purpose, and a test that needed that pin loosened would
    be testing a script nobody deploys.
    """
    text = WRAPPER.read_text().replace(
        'REPO_URL="https://github.com/eyedwalker/cognisom.git"',
        f'REPO_URL="{origin}"')
    local = tmp_path / "wrapper.sh"
    local.write_text(text)
    local.chmod(0o755)
    return local


def _run(wrapper, checkout, *args, env=None, ref=None):
    environment = dict(os.environ)
    environment["COGNISOM_DEPLOY_CHECKOUT"] = str(checkout)
    environment.pop("COGNISOM_DEPLOY_WRAPPED", None)
    if ref:
        environment["COGNISOM_DEPLOY_REF"] = ref
    environment.update(env or {})
    return subprocess.run(["bash", str(wrapper), *args], env=environment,
                          capture_output=True, text=True, timeout=120)


def test_it_clones_on_first_run_and_reaches_the_real_script(tmp_path):
    origin = _origin(tmp_path)
    wrapper = _wrapper_pointed_at(tmp_path, origin)
    out = _run(wrapper, tmp_path / "checkout", "--pull", "abc123")

    assert out.returncode == 0, out.stderr
    assert "REAL-SCRIPT-RAN" in out.stdout, (
        f"the wrapper never reached the deploy script.\n{out.stdout}\n"
        f"{out.stderr}")
    assert (tmp_path / "checkout" / ".git").is_dir(), (
        "installing the wrapper was supposed to be the whole install, "
        "but it did not clone the checkout it needs")


def test_the_deploy_arguments_survive_the_hop(tmp_path):
    """--pull <sha> reaching the real script is the difference between
    deploying a reviewed commit and deploying whatever :latest is."""
    origin = _origin(tmp_path)
    wrapper = _wrapper_pointed_at(tmp_path, origin)
    out = _run(wrapper, tmp_path / "checkout", "--pull", "deadbeef", "--x")

    assert "args=[--pull deadbeef --x]" in out.stdout, (
        f"arguments were not forwarded intact: {out.stdout!r}")


def test_a_new_commit_is_picked_up_without_touching_the_box(tmp_path):
    """The whole point: changing the deploy is a push, not an install."""
    origin = _origin(tmp_path, marker="v1")
    wrapper = _wrapper_pointed_at(tmp_path, origin)
    checkout = tmp_path / "checkout"

    first = _run(wrapper, checkout)
    assert "MARKER=v1" in first.stdout, first.stdout

    script = origin / "deploy" / "deploy-apps-server.sh"
    script.write_text(STANDIN.replace("__MARKER__", "v2"))
    subprocess.run([*GIT, "-C", str(origin), "commit", "-qam", "v2"],
                   check=True)

    second = _run(wrapper, checkout)
    assert "MARKER=v2" in second.stdout, (
        "a second run kept using the old checkout, so a merged deploy "
        f"change still would not reach the box:\n{second.stdout}")


def test_an_explicit_ref_pins_an_older_script(tmp_path):
    origin = _origin(tmp_path, marker="v1")
    wrapper = _wrapper_pointed_at(tmp_path, origin)
    old = subprocess.run([*GIT, "-C", str(origin), "rev-parse", "HEAD"],
                         capture_output=True, text=True,
                         check=True).stdout.strip()

    script = origin / "deploy" / "deploy-apps-server.sh"
    script.write_text(STANDIN.replace("__MARKER__", "v2"))
    subprocess.run([*GIT, "-C", str(origin), "commit", "-qam", "v2"],
                   check=True)

    out = _run(wrapper, tmp_path / "checkout", ref=old)
    assert "MARKER=v1" in out.stdout, (
        f"COGNISOM_DEPLOY_REF did not pin the older script:\n{out.stdout}")


def test_an_unreachable_remote_still_deploys_what_is_on_disk(tmp_path):
    """A GitHub outage must not take away the ability to roll production
    forward or back."""
    origin = _origin(tmp_path, marker="cached")
    wrapper = _wrapper_pointed_at(tmp_path, origin)
    checkout = tmp_path / "checkout"

    assert _run(wrapper, checkout).returncode == 0

    # The remote disappears after the checkout exists.
    import shutil
    shutil.rmtree(origin)

    out = _run(wrapper, checkout, "--pull", "abc")
    assert out.returncode == 0, (
        f"an unreachable remote stopped the deploy:\n{out.stdout}\n"
        f"{out.stderr}")
    assert "WARNING" in out.stdout, (
        "the wrapper deployed a possibly-stale checkout without saying "
        "so, which is the quiet failure this whole arrangement is "
        "meant to end")
    assert "REAL-SCRIPT-RAN" in out.stdout


def test_it_refuses_to_recurse(tmp_path):
    origin = _origin(tmp_path)
    wrapper = _wrapper_pointed_at(tmp_path, origin)
    out = _run(wrapper, tmp_path / "checkout",
               env={"COGNISOM_DEPLOY_WRAPPED": "1"})

    assert out.returncode != 0, (
        "the wrapper re-entered itself; installed over the real script "
        "inside the checkout that is an infinite loop running as root")
    assert "refusing to re-enter" in out.stderr


def test_a_ref_without_the_deploy_script_fails_loudly(tmp_path):
    """Better a refused deploy than one that half-runs."""
    origin = tmp_path / "origin"
    origin.mkdir()
    (origin / "README").write_text("no deploy directory here\n")
    subprocess.run([*GIT, "init", "-q", str(origin)], check=True)
    subprocess.run([*GIT, "-C", str(origin), "add", "-A"], check=True)
    subprocess.run([*GIT, "-C", str(origin), "commit", "-qm", "empty"],
                   check=True)

    wrapper = _wrapper_pointed_at(tmp_path, origin)
    out = _run(wrapper, tmp_path / "checkout")
    assert out.returncode != 0
    assert "does not exist at" in out.stderr, out.stderr
