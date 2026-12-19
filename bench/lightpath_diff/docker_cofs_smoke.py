#!/usr/bin/env python3
"""Linux smoke: CoFS materialize order + GNU exact match (run inside Docker)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/proto")
from lightpath.cas import WorkspaceCAS
from lightpath.classify import classify
from lightpath.interp import interpret
from lightpath.surface import surface_from_host_identity


def main() -> int:
    root = Path("/tmp/src")
    if root.exists():
        import shutil

        shutil.rmtree(root)
    root.mkdir()
    (root / "z.txt").write_text("z\n")
    (root / "a.txt").write_text("hello a\n")
    (root / "m.txt").write_text("m\n")
    (root / "sub").mkdir()
    (root / "sub" / "c.txt").write_text("c\n")
    (root / "sub" / "b.txt").write_text("bbb\n")

    cas = WorkspaceCAS()
    cas.surface = surface_from_host_identity()
    cas.default_uid = cas.surface.default_uid
    cas.default_gid = cas.surface.default_gid
    cas.ingest_tree(root)
    dest = Path("/tmp/mat")
    st = cas.materialize_cofs(dest, calibrate=True)
    print("materialize", st)
    print("verify", cas.verify_surface(dest)[:5])
    print("listdir host", os.listdir(dest))
    print("listdir cas", cas.listdir(""))

    env = os.environ.copy()
    env.update(cas.surface.env())

    def check(cmd: str) -> bool:
        elig = classify(cmd)
        assert elig.eligible, (cmd, elig)
        light, _ = interpret(cas, cmd, eligibility=elig)
        proc = subprocess.run(
            ["/bin/bash", "-c", cmd],
            capture_output=True,
            cwd=str(dest),
            env=env,
        )
        ok = (light.stdout, light.stderr, light.exit_code) == (
            proc.stdout,
            proc.stderr,
            proc.returncode,
        )
        print("CMD", cmd, "OK" if ok else "FAIL", "exit", light.exit_code, proc.returncode)
        if not ok:
            print(" light out:", repr(light.stdout[:300]))
            print(" real out:", repr(proc.stdout[:300]))
            print(" light err:", repr(light.stderr[:120]))
            print(" real err:", repr(proc.stderr[:120]))
        return ok

    cmds = [
        "find . -type f",
        "find . -name '*.txt' -type f",
        "grep -r -n hello .",
        "ls -1",
        "ls -l",
        "ls -la",
    ]
    oks = [check(c) for c in cmds]

    cas.write_file("new.txt", b"n\n")
    cas.unlink("m.txt")
    cas.write_file("m.txt", b"m2\n")
    st2 = cas.materialize_cofs(dest, calibrate=True)
    print("inc materialize", st2, "order", cas.listdir(""))
    print("verify2", cas.verify_surface(dest)[:5])
    oks.append(check("find . -type f -maxdepth 1"))
    print("ALL", all(oks), "n", len(oks))
    return 0 if all(oks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
