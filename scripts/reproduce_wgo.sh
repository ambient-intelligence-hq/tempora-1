#!/usr/bin/env bash
# Run and score every WGO-Bench row into runs/wgo, then print the table.
#   bash scripts/reproduce_wgo.sh                 # all rows
#   bash scripts/reproduce_wgo.sh gemini-4-carbon  # rows whose config name starts with this
# Local rows need a GPU (one H200) and the released weights; API rows need API_KEY / TWELVELABS_API_KEY in .env.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .env ] && set -a && . ./.env && set +a
[ -f data/wgo/episodes.jsonl ] || wgo prepare
for cfg in configs/wgo/${1:-}*.yaml; do
  echo "== $cfg"
  wgo run "$cfg" --score
done
wgo report --results runs/wgo
