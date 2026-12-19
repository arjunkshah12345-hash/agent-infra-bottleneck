#!/usr/bin/env python3
"""Build self-contained Kaggle main.py for jp-lightpath-diff-r4."""

from __future__ import annotations

import base64
import io
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROTO = ROOT / "proto"
KERNEL_BODY = Path(__file__).resolve().parent / "kaggle_kernel_diff_r4.py"


def zip_lightpath() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted((PROTO / "lightpath").rglob("*")):
            if path.name == "__pycache__" or path.suffix == ".pyc":
                continue
            if path.is_dir():
                continue
            zf.write(path, arcname=path.relative_to(PROTO).as_posix())
    return buf.getvalue()


def chunked_b64(data: bytes, width: int = 76) -> str:
    b64 = base64.b64encode(data).decode("ascii")
    parts = [b64[i : i + width] for i in range(0, len(b64), width)]
    return "(\n" + "\n".join(f"    {p!r}" for p in parts) + "\n)"


def main(out: Path) -> None:
    zbytes = zip_lightpath()
    body = KERNEL_BODY.read_text()
    if body.startswith("#!"):
        body = body.split("\n", 1)[1]
    preamble = f'''# %% [code]
import base64, io, sys, zipfile
from pathlib import Path
_B64 = {chunked_b64(zbytes)}
_pkg = Path("/kaggle/working/lightpath_pkg")
_pkg.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode(_B64))) as zf:
    zf.extractall(_pkg)
sys.path.insert(0, str(_pkg))
sys.path.insert(0, "/kaggle/input/jp-lightpath-src/proto")
sys.path.insert(0, "/kaggle/input/jp-lightpath-src")
print("embedded lightpath ok", list(_pkg.iterdir())[:5], flush=True)

# %% [code]
'''
    out.write_text(preamble + body)
    compile(out.read_text(), str(out), "exec")
    print(f"wrote {out} ({out.stat().st_size} bytes, zip={len(zbytes)})")


if __name__ == "__main__":
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/jp-diff-r4-main.py")
    dest.parent.mkdir(parents=True, exist_ok=True)
    main(dest)
