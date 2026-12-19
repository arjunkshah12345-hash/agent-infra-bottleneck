#!/usr/bin/env bash
# Push private kernel KAGGLE_USER/jp-reward-rts2 without writing username into the repo.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
USER="$(kaggle config view 2>/dev/null | awk -F': ' '/username/ {print $2; exit}')"
if [[ -z "${USER}" ]]; then
  echo "kaggle username not found" >&2
  exit 1
fi
TMP="$(mktemp -d /tmp/jp-reward-rts2-XXXXXX)"
cleanup() { rm -rf "$TMP"; }
trap cleanup EXIT

mkdir -p "$TMP/kernel"
cp "$ROOT/bench/r31_rts/kaggle_kernel_passing.py" "$TMP/kernel/kaggle_kernel.py"
cat > "$TMP/kernel/kernel-metadata.json" <<EOF
{
  "id": "${USER}/jp-reward-rts2",
  "title": "jp-reward-rts2",
  "code_file": "kaggle_kernel.py",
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

echo "Pushing private kernel ${USER}/jp-reward-rts2 ..."
kaggle kernels push -p "$TMP/kernel"
echo "Pushed. Status:"
kaggle kernels status "${USER}/jp-reward-rts2" || true
