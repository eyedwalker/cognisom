#!/usr/bin/env bash
# Fetch the TESLA supplement tables. Nothing here is committed.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p downloads
PII=1-s2.0-S0092867420311569
for n in 4 5; do
  curl -sSfL -A "cognisom-validation" \
    -o "downloads/mmc${n}.xlsx" \
    "https://ars.els-cdn.com/content/image/${PII}-mmc${n}.xlsx"
  printf '%s  %s\n' "$(wc -c < "downloads/mmc${n}.xlsx")" "downloads/mmc${n}.xlsx"
done
echo "mmc4 should be 88188 bytes (Table S4, 608 rows), mmc5 14977 (Table S5)."
