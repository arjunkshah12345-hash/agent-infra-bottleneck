#!/usr/bin/env bash
# Push private kernel KAGGLE_USER/jp-lightpath-diff without writing username into the repo.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
USER="$(kaggle config view 2>/dev/null | awk -F': ' '/username/ {print $2; exit}')"
if [[ -z "${USER}" ]]; then
  echo "kaggle username not found" >&2
  exit 1
fi
TMP="$(mktemp -d /tmp/jp-lightpath-XXXXXX)"
cleanup() { rm -rf "$TMP"; }
trap cleanup EXIT

mkdir -p "$TMP/kernel" "$TMP/dataset/proto"
cp "$ROOT/bench/lightpath_diff/kaggle_kernel.py" "$TMP/kernel/main.py"
# bundle lightpath sources into working dir of kernel via dataset
cp -R "$ROOT/proto/lightpath" "$TMP/dataset/proto/lightpath"
# also embed a copy next to kernel for path fallback
mkdir -p "$TMP/kernel/lightpath_pkg"
cp -R "$ROOT/proto/lightpath" "$TMP/kernel/lightpath_pkg/lightpath"

# Prepend bootstrap that copies lightpath_pkg
{
  echo '# %% [code]'
  echo 'import shutil, sys'
  echo 'from pathlib import Path'
  echo 'pkg = Path("/kaggle/working/lightpath_pkg")'
  echo 'src = Path("/kaggle/working/lightpath_pkg")  # uploaded with kernel'
  echo 'if not (Path("/kaggle/working") / "lightpath_pkg").exists():'
  echo '    pass'
  echo 'sys.path.insert(0, "/kaggle/working/lightpath_pkg")'
  echo 'sys.path.insert(0, "/kaggle/input/jp-lightpath-src/proto")'
  echo ''
  cat "$TMP/kernel/main.py"
} > "$TMP/kernel/kernel.py"
mv "$TMP/kernel/kernel.py" "$TMP/kernel/main.py"

cat > "$TMP/kernel/kernel-metadata.json" <<EOF
{
  "id": "${USER}/jp-lightpath-diff",
  "title": "jp-lightpath-diff",
  "code_file": "main.py",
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

# Include lightpath_pkg in kernel directory for upload
cp -R "$TMP/kernel/lightpath_pkg" "$TMP/kernel/" 2>/dev/null || true

echo "Pushing private kernel ${USER}/jp-lightpath-diff ..."
cd "$TMP/kernel"
# kaggle kernels push expects metadata + code_file; extra dirs may be ignored —
# so pack lightpath into main as base64? Better: create a dataset first.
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
# create or version dataset
if kaggle datasets status "${USER}/jp-lightpath-src" &>/dev/null; then
  kaggle datasets version -p "$DATASET_DIR" -m "lightpath proto update" --dir-mode zip || \
    kaggle datasets create -p "$DATASET_DIR" --dir-mode zip
else
  kaggle datasets create -p "$DATASET_DIR" --dir-mode zip || \
    kaggle datasets version -p "$DATASET_DIR" -m "lightpath proto" --dir-mode zip
fi

# patch kernel metadata to depend on dataset
python3 - <<PY
import json
from pathlib import Path
p = Path("$TMP/kernel/kernel-metadata.json")
meta = json.loads(p.read_text())
meta["dataset_sources"] = ["${USER}/jp-lightpath-src"]
p.write_text(json.dumps(meta, indent=2))
PY

kaggle kernels push -p "$TMP/kernel"
echo "Pushed. Status:"
kaggle kernels status "${USER}/jp-lightpath-diff" || true
