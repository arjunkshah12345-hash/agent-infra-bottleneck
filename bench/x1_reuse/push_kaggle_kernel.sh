#!/usr/bin/env bash
# Push private kernel KAGGLE_USER/jp-x1-reuse without writing username into the repo.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
USER="$(kaggle config view 2>/dev/null | awk -F': ' '/username/ {print $2; exit}')"
if [[ -z "${USER}" ]]; then
  echo "kaggle username not found" >&2
  exit 1
fi
TMP="$(mktemp -d /tmp/jp-x1-reuse-XXXXXX)"
cleanup() { rm -rf "$TMP"; }
trap cleanup EXIT

mkdir -p "$TMP/kernel"
cp "$ROOT/bench/x1_reuse/x1_reuse.py" "$TMP/kernel/x1_reuse.py"
cat > "$TMP/kernel/kernel-metadata.json" <<EOF
{
  "id": "${USER}/jp-x1-reuse",
  "title": "jp-x1-reuse",
  "code_file": "x1_reuse.py",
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

echo "Pushing private kernel ${USER}/jp-x1-reuse ..."
kaggle kernels push -p "$TMP/kernel"
echo "Pushed. Status:"
kaggle kernels status "${USER}/jp-x1-reuse" || true
