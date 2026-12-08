#!/usr/bin/env bash
# Re-derive every number in cognisom/validation/tesla_ranking_benchmark.py.
set -euo pipefail
cd "$(dirname "$0")"
PY="${MHCFLURRY_PYTHON:-$HOME/.venvs/mhcflurry/bin/python}"
test -x "$PY" || { echo "no MHCflurry interpreter at $PY" >&2; exit 1; }
test -f downloads/mmc4.xlsx || { echo "run ./fetch.sh first" >&2; exit 1; }

echo "=== Table S4 -> label table ==="
"$PY" -I parse_labels.py downloads/mmc4.xlsx
"$PY" -I dump.py downloads/mmc4.xlsx labels.tsv

echo; echo "=== the shipped ranking, scored ==="
SSL_CERT_FILE="$("$PY" -c 'import certifi;print(certifi.where())')" \
  "$PY" score.py labels.tsv scores.json

echo; echo "=== top-k and the like-for-like assay comparison ==="
SSL_CERT_FILE="$("$PY" -c 'import certifi;print(certifi.where())')" \
  "$PY" topk.py labels.tsv

echo; echo "=== placement among the 25 teams ==="
"$PY" -I leaderboard.py downloads/mmc5.xlsx 0.267

# Re-derives cognisom/validation/occupancy_calibrated_against_tesla.py.
# Not -I: it imports cognisom, like score.py.
echo; echo "=== peptide-occupancy calibration (Phase 3) ==="
SSL_CERT_FILE="$("$PY" -c 'import certifi;print(certifi.where())')" \
  "$PY" occupancy_calibration.py labels.tsv
