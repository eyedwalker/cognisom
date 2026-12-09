#!/usr/bin/env bash
#
# The thin shim installed at /opt/cognisom/bin/deploy-apps-server.sh.
#
# WHY THIS EXISTS. The real deploy script lives in this repository at
# deploy/deploy-apps-server.sh, and for a long time a COPY of it sat on
# apps-server with nothing keeping the two in step. Nothing in CI
# installed it; nothing compared them. On 2026-12-08 the copy on the box
# turned out to be byte-identical to the repository at bd13503 -- the
# 2026-11-09 version -- so every change to the deploy since then had
# been merged, reviewed, and never run. The HLA template cache fix was
# merged, green, and inert for exactly that reason.
#
# So the box stops holding a copy. It holds this, which fetches the
# repository and runs the real script out of the checkout. After the
# one install that puts this file in place, a change to the deploy is a
# pull request and nothing else.
#
# WHICH VERSION OF THE SCRIPT RUNS. main, by default -- NOT the commit
# being deployed. That is deliberate and it is the interesting choice
# here. Pinning the script to the deployed commit sounds tidier (image
# and deploy logic rolling back together) and is the wrong default: a
# rollback to a commit from before a deploy FIX would quietly run the
# broken deploy again, which is the precise failure this file exists to
# end. Deploy logic is infrastructure; you want the newest reviewed
# version of it, whatever you are rolling the application back to.
# COGNISOM_DEPLOY_REF overrides it when you really do want an older one.
#
# WHAT THIS FILE MUST NOT BECOME. Deploy logic. Everything here is
# about getting to the real script; the moment a decision about the
# deploy itself lands in this file, the box is holding a second source
# of truth again and the drift is back. tests/test_the_deploy_wrapper_
# cannot_drift.py fails if it grows one.
set -euo pipefail

REPO_URL="https://github.com/eyedwalker/cognisom.git"
CHECKOUT="${COGNISOM_DEPLOY_CHECKOUT:-/opt/cognisom/src}"
REF="${COGNISOM_DEPLOY_REF:-main}"
REAL="deploy/deploy-apps-server.sh"

# A loop here runs as root, forever. It cannot happen with the paths
# above -- this file and $REAL are different files -- but it becomes
# possible the moment someone installs this wrapper over the real
# script inside the checkout, and the cost of being wrong is too high
# to leave to inspection.
if [ -n "${COGNISOM_DEPLOY_WRAPPED:-}" ]; then
  echo "deploy-wrapper: refusing to re-enter; $REAL in $CHECKOUT is" >&2
  echo "  this wrapper rather than the real deploy script." >&2
  exit 1
fi
export COGNISOM_DEPLOY_WRAPPED=1

say() { printf '[deploy-wrapper] %s\n' "$*"; }

# Clone on first run, so installing this file is the whole install.
if [ ! -d "$CHECKOUT/.git" ]; then
  say "no checkout at $CHECKOUT -- cloning"
  mkdir -p "$(dirname "$CHECKOUT")"
  git clone --quiet "$REPO_URL" "$CHECKOUT"
fi

# Set the remote every run. A checkout whose origin was repointed by
# hand would otherwise keep deploying from wherever it was pointed, and
# nothing upstream would show it.
git -C "$CHECKOUT" remote set-url origin "$REPO_URL"

# A GitHub outage must not be the reason production cannot be deployed.
# If the fetch fails and a checkout is already here, say so loudly and
# go on with what is on disk -- stale is recoverable, and refusing to
# deploy during an incident is not.
if git -C "$CHECKOUT" fetch --quiet --tags --force origin; then
  if ! git -C "$CHECKOUT" checkout --quiet --force "origin/$REF" 2>/dev/null; then
    # Not a branch: a tag or a raw sha.
    git -C "$CHECKOUT" checkout --quiet --force "$REF"
  fi
else
  say "WARNING: could not fetch $REPO_URL"
  say "WARNING: deploying with the checkout already on disk, which may be stale"
fi

RESOLVED="$(git -C "$CHECKOUT" rev-parse --short HEAD)"
say "deploy script from $REF ($RESOLVED) in $CHECKOUT"

if [ ! -f "$CHECKOUT/$REAL" ]; then
  echo "deploy-wrapper: $CHECKOUT/$REAL does not exist at $REF" >&2
  exit 1
fi

exec bash "$CHECKOUT/$REAL" "$@"
