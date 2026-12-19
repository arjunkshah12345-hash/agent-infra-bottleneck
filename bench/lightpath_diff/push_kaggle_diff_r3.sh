#!/usr/bin/env bash
# Push private kernel KAGGLE_USER/jp-lightpath-diff-r3 (no username in repo).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
USER="$(kaggle config view 2>/dev/null | awk -F': ' '/username/ {print $2; exit}')"
if [[ -z "${USER}" ]]; then
  echo "kaggle username not found" >&2
  exit 1
fi
TMP="$(mktemp -d /tmp/jp-diff-r3-XXXXXX)"
cleanup() { rm -rf "$TMP"; }
trap cleanup EXIT

mkdir -p "$TMP/kernel"
# Reuse coverage builder style: embed lightpath + kernel body
python3 - <<PY
import base64, io, sys, zipfile
from pathlib import Path
ROOT = Path("$ROOT")
PROTO = ROOT / "proto"
body = (ROOT / "bench/lightpath_diff/kaggle_kernel_diff_r3.py").read_text()
if body.startswith("#!"):
    body = body.split("\n", 1)[1]
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for path in sorted((PROTO / "lightpath").rglob("*")):
        if path.name == "__pycache__" or path.suffix == ".pyc" or path.is_dir():
            continue
        zf.write(path, arcname=path.relative_to(PROTO).as_posix())
zbytes = buf.getvalue()
b64 = base64.b64encode(zbytes).decode("ascii")
parts = [b64[i:i+76] for i in range(0, len(b64), 76)]
chunked = "(\\n" + "\\n".join(repr(p) for p in parts) + "\\n)"
# fix: write properly
chunked = "(\n" + "\n".join(repr(p) for p in parts) + "\n)"
preamble = f'''# %% [code]
import base64, io, sys, zipfile
from pathlib import Path
_B64 = {chunked}
_pkg = Path("/kaggle/working/lightpath_pkg")
_pkg.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode(_B64))) as zf:
    zf.extractall(_pkg)
sys.path.insert(0, str(_pkg))
print("embedded lightpath ok", flush=True)

# %% [code]
'''
out = Path("$TMP/kernel/main.py")
out.write_text(preamble + body)
compile(out.read_text(), "main.py", "exec")
print("wrote", out, out.stat().st_size)
PY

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
kaggle datasets version -p "$DATASET_DIR" -m "lightpath r3 diff" --dir-mode zip || true

cat > "$TMP/kernel/kernel-metadata.json" <<EOF
{
  "id": "${USER}/jp-lightpath-diff-r3",
  "title": "jp-lightpath-diff-r3",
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

echo "Pushing private kernel ${USER}/jp-lightpath-diff-r3 ..."
kaggle kernels push -p "$TMP/kernel"
kaggle kernels status "${USER}/jp-lightpath-diff-r3" || true
