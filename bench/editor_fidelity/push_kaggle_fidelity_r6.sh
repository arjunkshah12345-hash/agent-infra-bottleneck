#!/usr/bin/env bash
# Push private kernel KAGGLE_USER/jp-editor-fidelity-r6 (is_private: true).
# Username from `kaggle config view` only at push time — never committed.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
USER="$(kaggle config view 2>/dev/null | awk -F': ' '/username/ {print $2; exit}')"
if [[ -z "${USER}" ]]; then
  echo "kaggle username not found" >&2
  exit 1
fi
TMP="$(mktemp -d /tmp/jp-fidelity-r6-XXXXXX)"
cleanup() { rm -rf "$TMP"; }
trap cleanup EXIT

mkdir -p "$TMP/kernel" "$TMP/ds/proto" "$TMP/ds/bench/editor_fidelity"
cp -R "$ROOT/proto/lightpath" "$TMP/ds/proto/lightpath"
cp -R "$ROOT/proto/lightpath" "$TMP/ds/lightpath"
cp "$ROOT/bench/editor_fidelity/fidelity_lib.py" "$TMP/ds/bench/editor_fidelity/"
cp "$ROOT/bench/editor_fidelity/fidelity_lib.py" "$TMP/ds/fidelity_lib.py"
cp "$ROOT/bench/editor_fidelity/wrappers.md" "$TMP/ds/bench/editor_fidelity/"
cp "$ROOT/results/editor_fidelity_r5/swebench_bc.json" "$TMP/ds/swebench_bc.json" 2>/dev/null || \
  cp "$ROOT/results/editor_fidelity_r6/swebench_bc.json" "$TMP/ds/swebench_bc.json" 2>/dev/null || true
cp "$ROOT/bench/editor_fidelity/kaggle_kernel_fidelity_r6.py" "$TMP/kernel/main.py"
cp "$ROOT/bench/editor_fidelity/fidelity_lib.py" "$TMP/kernel/fidelity_lib.py"
# Kaggle scripts only upload code_file — embed fidelity_lib via base64 preamble
python3 - "$TMP/kernel" <<'PY'
import base64, sys
from pathlib import Path
root = Path(sys.argv[1])
main = (root / "main.py").read_text()
lib = (root / "fidelity_lib.py").read_bytes()
b64 = base64.b64encode(lib).decode()
preamble = f'''
import base64, sys
from pathlib import Path
Path("/kaggle/working/fidelity_lib.py").write_bytes(base64.b64decode("{b64}"))
sys.path.insert(0, "/kaggle/working")
'''
(root / "main.py").write_text(preamble + "\n" + main)
print("main.py bytes", (root / "main.py").stat().st_size)
PY

cat > "$TMP/ds/dataset-metadata.json" <<EOF
{
  "title": "jp-lightpath-src",
  "id": "${USER}/jp-lightpath-src",
  "licenses": [{"name": "copyright-reserved"}]
}
EOF
kaggle datasets version -p "$TMP/ds" -m "lightpath r6 editor fidelity harness" --dir-mode zip || true

cat > "$TMP/kernel/kernel-metadata.json" <<EOF
{
  "id": "${USER}/jp-editor-fidelity-r6",
  "title": "jp-editor-fidelity-r6",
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

echo "Pushing private kernel ${USER}/jp-editor-fidelity-r6 ..."
cd "$TMP/kernel"
kaggle kernels push -p "$TMP/kernel"
kaggle kernels status "${USER}/jp-editor-fidelity-r6" || true
