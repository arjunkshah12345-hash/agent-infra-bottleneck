#!/usr/bin/env bash
# Push private kernel KAGGLE_USER/jp-lightpath-heldout without writing username into the repo.
# Embeds lightpath sources as base64 zip so the kernel is self-contained.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
USER="$(kaggle config view 2>/dev/null | awk -F': ' '/username/ {print $2; exit}')"
if [[ -z "${USER}" ]]; then
  echo "kaggle username not found" >&2
  exit 1
fi
TMP="$(mktemp -d /tmp/jp-lightpath-heldout-XXXXXX)"
cleanup() { rm -rf "$TMP"; }
trap cleanup EXIT

mkdir -p "$TMP/kernel"

python3 - <<PY
import base64, io, re, zipfile
from pathlib import Path
root = Path("$ROOT")
lp = root / "proto" / "lightpath"
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
    for p in lp.rglob("*"):
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
            z.write(p, arcname=str(Path("lightpath") / p.relative_to(lp)))
b64 = base64.b64encode(buf.getvalue()).decode("ascii")
kernel = (root / "bench/heldout/kaggle_kernel.py").read_text()
kernel = re.sub(
    r"def ensure_lightpath\(\):.*?raise SystemExit\([^\)]*\)",
    '''def ensure_lightpath():
    for c in (
        Path("/kaggle/working/lightpath_pkg"),
        Path("/kaggle/input/jp-lightpath-src/proto"),
        Path("/kaggle/input/jp-lightpath-src"),
    ):
        if (c / "lightpath").is_dir():
            sys.path.insert(0, str(c))
            return
        if (c / "cas.py").exists():
            sys.path.insert(0, str(c.parent))
            return
    try:
        import lightpath  # noqa: F401
        return
    except ImportError:
        raise SystemExit("lightpath package not found")''',
    kernel,
    count=1,
    flags=re.S,
)
preamble = f'''# %% [code]
import base64, io, sys, zipfile
from pathlib import Path
_B64 = """{b64}"""
_dst = Path("/kaggle/working/lightpath_pkg")
if not (_dst / "lightpath").exists():
    _dst.mkdir(parents=True, exist_ok=True)
    zipfile.ZipFile(io.BytesIO(base64.b64decode(_B64))).extractall(_dst)
sys.path.insert(0, str(_dst))
sys.path.insert(0, "/kaggle/input/jp-lightpath-src/proto")

'''
Path("$TMP/kernel/main.py").write_text(preamble + "\\n" + kernel)
print("embedded lightpath into main.py", Path("$TMP/kernel/main.py").stat().st_size)
PY

# Also keep/update shared dataset as fallback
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
kaggle datasets version -p "$DATASET_DIR" -m "heldout embed fallback" --dir-mode zip || \
  kaggle datasets create -p "$DATASET_DIR" --dir-mode zip || true

cat > "$TMP/kernel/kernel-metadata.json" <<EOF
{
  "id": "${USER}/jp-lightpath-heldout",
  "title": "jp-lightpath-heldout",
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

echo "Pushing private kernel ${USER}/jp-lightpath-heldout ..."
cd "$TMP/kernel"
kaggle kernels push -p "$TMP/kernel"
echo "Pushed. Status:"
kaggle kernels status "${USER}/jp-lightpath-heldout" || true
