#!/usr/bin/env bash
#
# Put deploy-wrapper.sh on apps-server, once.
#
# After this runs, /opt/cognisom/bin/deploy-apps-server.sh is a shim
# that fetches this repository and runs deploy/deploy-apps-server.sh out
# of the checkout. Changing the deploy then means opening a pull
# request, and nothing else -- no privileged write, no second copy, no
# way for the box to be a month behind main without anyone noticing.
#
# This is the LAST time the deploy script has to be pushed to the box by
# hand, which is why it is a committed, reviewable script rather than
# something typed into a terminal. It is idempotent: run it again after
# changing the wrapper.
#
#   bash deploy/install-wrapper-on-server.sh            # install
#   bash deploy/install-wrapper-on-server.sh --check    # compare only
#
# --check writes nothing. Use it to answer "is the box running the
# wrapper this repository ships?" without changing anything.
set -euo pipefail

REGION="${AWS_REGION:-us-west-2}"
INSTANCE="${COGNISOM_APPS_INSTANCE:-i-045606a6ff1b09070}"
TARGET="/opt/cognisom/bin/deploy-apps-server.sh"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WRAPPER="$HERE/deploy-wrapper.sh"
[ -f "$WRAPPER" ] || { echo "missing $WRAPPER" >&2; exit 1; }

CHECK_ONLY=0
[ "${1:-}" = "--check" ] && CHECK_ONLY=1

LOCAL_SHA="$(shasum -a 256 "$WRAPPER" 2>/dev/null || sha256sum "$WRAPPER")"
LOCAL_SHA="${LOCAL_SHA%% *}"
echo "wrapper in this repo : $LOCAL_SHA"

PAYLOAD="$(mktemp -t cognisom_install_wrapper)"
trap 'rm -f "$PAYLOAD"' EXIT

python3 - "$WRAPPER" "$INSTANCE" "$TARGET" "$CHECK_ONLY" "$PAYLOAD" <<'PY'
import base64, json, pathlib, sys

wrapper, instance, target, check_only, out = sys.argv[1:6]
b64 = base64.b64encode(pathlib.Path(wrapper).read_bytes()).decode()
chunks = [b64[i:i + 4000] for i in range(0, len(b64), 4000)]

if check_only == "1":
    cmds = [
        f'if [ -f {target} ]; then',
        f'  echo "wrapper on the box    : $(sha256sum {target} | cut -d" " -f1)"',
        f'  echo "is it the shim?       : $(grep -c deploy-wrapper {target} || true)"',
        'else echo "nothing installed at the target path"; fi',
        'echo "checkout              : $(git -C /opt/cognisom/src rev-parse --short HEAD 2>&1)"',
    ]
else:
    cmds = [
        "set -eu",
        "TMP=/tmp/cognisom_wrapper.b64",
        f'DST={target}',
        # Keep what is being replaced. The real deploy script lived at
        # this path for months; a dated copy makes going back a cp.
        'if [ -f "$DST" ]; then',
        '  sudo cp -p "$DST" "$DST.$(date -u +%Y%m%dT%H%M%SZ).bak"',
        'fi',
        ': > "$TMP"',
    ]
    cmds += [f"printf '%s' '{c}' >> \"$TMP\"" for c in chunks]
    cmds += [
        'base64 -d "$TMP" > /tmp/cognisom_wrapper.sh',
        'echo "decoded   : $(sha256sum /tmp/cognisom_wrapper.sh | cut -d" " -f1)"',
        # cp, not mv: keep the destination's inode, owner and mode.
        'sudo cp /tmp/cognisom_wrapper.sh "$DST"',
        'sudo chmod 755 "$DST"',
        'echo "installed : $(sha256sum "$DST" | cut -d" " -f1)"',
        'rm -f "$TMP" /tmp/cognisom_wrapper.sh',
        # Bootstrap the checkout now rather than on the next deploy, so
        # a clone failure surfaces here instead of mid-rollout.
        'if [ ! -d /opt/cognisom/src/.git ]; then',
        '  echo "cloning the checkout..."',
        '  sudo git clone --quiet https://github.com/eyedwalker/cognisom.git \\',
        '      /opt/cognisom/src',
        'fi',
        'echo "checkout  : $(git -C /opt/cognisom/src rev-parse --short HEAD)"',
    ]

pathlib.Path(out).write_text(json.dumps({
    "InstanceIds": [instance],
    "DocumentName": "AWS-RunShellScript",
    "Parameters": {"commands": cmds},
}))
PY

CID="$(aws ssm send-command --region "$REGION" \
        --cli-input-json "file://$PAYLOAD" \
        --query 'Command.CommandId' --output text)"
echo "ssm command          : $CID"

for _ in $(seq 1 60); do
  STATUS="$(aws ssm get-command-invocation --region "$REGION" \
              --command-id "$CID" --instance-id "$INSTANCE" \
              --query 'Status' --output text 2>/dev/null || echo Pending)"
  case "$STATUS" in InProgress|Pending) sleep 3 ;; *) break ;; esac
done
echo "status               : $STATUS"
aws ssm get-command-invocation --region "$REGION" --command-id "$CID" \
  --instance-id "$INSTANCE" --query 'StandardOutputContent' --output text
ERR="$(aws ssm get-command-invocation --region "$REGION" --command-id "$CID" \
        --instance-id "$INSTANCE" --query 'StandardErrorContent' --output text)"
[ -n "$ERR" ] && { echo "--- stderr ---"; echo "$ERR"; }
[ "$STATUS" = "Success" ] || exit 1
