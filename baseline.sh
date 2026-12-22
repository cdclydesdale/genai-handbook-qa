#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p reports
out=$(mktemp -d reports/mlf10-XXXXXX)
echo "Evidence directory: $out"
git rev-parse --verify HEAD > "$out/commit.txt" 2>/dev/null || echo "unversioned" > "$out/commit.txt"
uv lock --check
uv run --locked python smoke.py | tee "$out/smoke.txt"
for n in 1 2; do
  uv run --locked pytest -v --junitxml="$out/run$n.xml" 2>&1 | tee "$out/run$n.log"
done
uv run --locked python smoke.py "$(tail -1 "$out/smoke.txt")"
uv run --locked python verify_baseline.py "$out"
