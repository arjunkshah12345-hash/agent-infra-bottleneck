#!/usr/bin/env bash
# Push private kernel KAGGLE_USER/jp-lightpath-diff-r4 (no username in repo).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
USER="$(kaggle config view 2>/dev/null | awk -F': ' '/username/ {print $2; exit}')"
if [[ -z "${USER}" ]]; then
  echo "kaggle username not found" >&2
  exit 1
fi
TMP="$(mktemp -d /tmp/jp-diff-r4-XXXXXX)"
cleanup() { rm -rf "$TMP"; }
trap cleanup EXIT

mkdir -p "$TMP/kernel"
/usr/local/bin/python3 "$ROOT/bench/lightpath_diff/build_diff_kernel_r4.py" "$TMP/kernel/main.py"

DATASET_DIR="$TMP/ds"
mkdir -p "$DATASET_DIR/proto"
cp -R "$ROOT/proto/lightpath" "$DATASET_DIR/proto/lightpath"
cat > "$DATASET_DIR/dataset-metadata.json" <<EOF
{
  "title": "jp-lightpath-src",
  "id": "${USER}/jp-lightpath-src",
  "licenses": [{"name": "copyright-reserved"}]
}
EOF
kaggle datasets version -p "$DATASET_DIR" -m "lightpath r4 diff" --dir-mode zip || true

cat > "$TMP/kernel/kernel-metadata.json" <<EOF
{
  "id": "${USER}/jp-lightpath-diff-r4",
  "title": "jp-lightpath-diff-r4",
  "code_file": "main.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": true,
  "enable_gpu": false,
  "enable_internet": true,
  "dataset_sources": ["${USER}/jp-lightpath-src"],
  "competition_sources": [],
  "kernel_sources": []
}
EOF

kaggle kernels push -p "$TMP/kernel"
echo "pushed ${USER}/jp-lightpath-diff-r4"
