#!/usr/bin/env bash
# Push private kernel KAGGLE_USER/jp-lightpath-coverage (r5 classifier) without
# writing the username into the repo.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
USER="$(kaggle config view 2>/dev/null | awk -F': ' '/username/ {print $2; exit}')"
if [[ -z "${USER}" ]]; then
  echo "kaggle username not found" >&2
  exit 1
fi
TMP="$(mktemp -d /tmp/jp-coverage-r5-XXXXXX)"
cleanup() { rm -rf "$TMP"; }
trap cleanup EXIT

mkdir -p "$TMP/kernel"
/Library/Frameworks/Python.framework/Versions/3.12/bin/python3 "$ROOT/bench/lightpath_coverage/build_coverage_kernel.py" "$TMP/kernel/main.py"

DATASET_DIR="$TMP/ds"
mkdir -p "$DATASET_DIR/proto"
cp -R "$ROOT/proto/lightpath" "$DATASET_DIR/proto/lightpath"
cp -R "$ROOT/proto/lightpath" "$DATASET_DIR/lightpath"
cat > "$DATASET_DIR/dataset-metadata.json" <<EOF
{
  "title": "jp-lightpath-src",
  "id": "${USER}/jp-lightpath-src",
  "licenses": [{"name": "copyright-reserved"}]
}
EOF
kaggle datasets version -p "$DATASET_DIR" -m "lightpath r5 admit==runtime + fail-closed unproven editors" --dir-mode zip || true

cat > "$TMP/kernel/kernel-metadata.json" <<EOF
{
  "id": "${USER}/jp-lightpath-coverage",
  "title": "jp-lightpath-coverage",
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

/Library/Frameworks/Python.framework/Versions/3.12/bin/python3 - <<PY
import pathlib
src = pathlib.Path("$TMP/kernel/main.py").read_text()
compile(src, "main.py", "exec")
print("compile ok", len(src))
PY

echo "Pushing private kernel ${USER}/jp-lightpath-coverage (r5) ..."
cd "$TMP/kernel"
kaggle kernels push -p "$TMP/kernel"
kaggle kernels status "${USER}/jp-lightpath-coverage" || true
