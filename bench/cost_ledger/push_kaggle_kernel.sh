#!/usr/bin/env bash
# Push private kernel KAGGLE_USER/jp-cost-ledger without writing username into the repo.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
USER="$(kaggle config view 2>/dev/null | awk -F': ' '/username/ {print $2; exit}')"
if [[ -z "${USER}" ]]; then
  echo "kaggle username not found" >&2
  exit 1
fi
TMP="$(mktemp -d /tmp/jp-cost-ledger-XXXXXX)"
cleanup() { rm -rf "$TMP"; }
trap cleanup EXIT

mkdir -p "$TMP/kernel"
cp "$ROOT/bench/cost_ledger/cost_ledger.py" "$TMP/kernel/cost_ledger.py"
cp "$ROOT/bench/cost_ledger/prices.json" "$TMP/kernel/prices.json"
cat > "$TMP/kernel/kernel-metadata.json" <<EOF
{
  "id": "${USER}/jp-cost-ledger",
  "title": "jp-cost-ledger",
  "code_file": "cost_ledger.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": true,
  "enable_gpu": false,
  "enable_internet": true,
  "dataset_sources": [],
  "competition_sources": [],
  "kernel_sources": []
}
EOF

echo "Pushing private kernel ${USER}/jp-cost-ledger ..."
kaggle kernels push -p "$TMP/kernel"
echo "Pushed. Status:"
kaggle kernels status "${USER}/jp-cost-ledger" || true
