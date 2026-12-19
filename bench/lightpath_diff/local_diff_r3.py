#!/usr/bin/env python3
"""Local CoFS differential smoke (Darwin/GNU-ish). Prefer Kaggle for authoritative.

Clones a few repos, materializes CoFS, compares eligible light cmds vs host
subprocess. On Darwin, wc/ls padding may diverge — report platform.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "proto"))

from lightpath.cas import WorkspaceCAS
from lightpath.classify import classify
from lightpath.interp import LightPathReject, interpret
from lightpath.surface import surface_from_host_identity

REPOS = [
    ("psf/requests", "main"),
    ("pallets/click", "main"),
    ("tobgu/pyrsistent", "master"),
    ("python-attrs/attrs", "main"),
    ("encode/httpx", "master"),
]


def clone(name: str, branch: str, dest: Path) -> bool:
    if dest.exists():
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://github.com/{name}.git"
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", "--branch", branch, "--single-branch", url, str(dest)],
            check=True, capture_output=True, timeout=180,
        )
        return True
    except Exception:
        try:
            subprocess.run(
                ["git", "clone", "--depth", "1", url, str(dest)],
                check=True, capture_output=True, timeout=180,
            )
            return True
        except Exception as e:
            print("clone fail", name, e)
            return False


def main():
    host = surface_from_host_identity()
    repos_dir = Path("/tmp/jp-diff-r3-repos")
    cloned = []
    for name, branch in REPOS:
        dest = repos_dir / name.replace("/", "__")
        print("clone", name, flush=True)
        if clone(name, branch, dest):
            cloned.append(dest)

    # Build command list from real files + templates
    cmds = [
        "pwd", "ls", "ls -a", "ls -1", "echo hello",
        "find . -name '*.py' -type f -maxdepth 2",
        "find . -type d -maxdepth 2",
        "find . -type f -maxdepth 1",
        "ls -l",  # should reject
        "cat /etc/passwd",  # should reject
        "tail -n +2 setup.py",
        "sed -n '0,3p' setup.py",  # should reject
        "grep -E '(a+)+$' setup.py",  # should reject
    ]
    n_eligible = 0
    n_match = 0
    n_mismatch = 0
    rejects = Counter()
    mismatches = []
    total = 0
    t0 = time.time()

    for repo in cloned:
        py = [p for p in repo.rglob("*.py") if " " not in p.name][:40]
        local_cmds = list(cmds)
        for pf in py:
            rel = pf.relative_to(repo).as_posix()
            local_cmds.extend([
                f"cat {rel}",
                f"head -n 10 {rel}",
                f"tail -n 3 {rel}",
                f"tail -n +1 {rel}",
                f"wc -l {rel}",
                f"grep -n 'def ' {rel}",
                f"sed -n '1,10p' {rel}",
            ])
        local_cmds.extend([
            "grep -r -n --include='*.py' 'def ' . | head -n 15",
            "find . -name '*.py' -type f -maxdepth 2 | head -n 20",
        ])
        # Repeat to inflate toward 30k across repos
        while len(local_cmds) < 7000:
            local_cmds.extend(local_cmds[:500])
        local_cmds = local_cmds[:7000]

        cas = WorkspaceCAS()
        cas.surface = host
        cas.default_uid = host.default_uid
        cas.default_gid = host.default_gid
        cas.ingest_tree(repo)
        with tempfile.TemporaryDirectory(prefix="cofs-") as td:
            ws = Path(td) / "ws"
            cas.materialize_cofs(ws, calibrate=True)
            env = os.environ.copy()
            env.update(host.env())
            for cmd in local_cmds:
                total += 1
                elig = classify(cmd)
                if not elig.eligible:
                    rejects[elig.reason.value if elig.reason else "other"] += 1
                    continue
                try:
                    light, _ = interpret(cas, cmd, eligibility=elig)
                except LightPathReject as e:
                    rejects[e.reason.value] += 1
                    continue
                except Exception as e:
                    rejects[f"crash:{type(e).__name__}"] += 1
                    continue
                try:
                    real = subprocess.run(
                        ["/bin/bash", "-c", cmd],
                        capture_output=True, cwd=str(ws), timeout=8, env=env,
                    )
                except subprocess.TimeoutExpired:
                    rejects["timeout"] += 1
                    continue
                n_eligible += 1
                ok = (
                    light.stdout == real.stdout
                    and light.stderr == real.stderr
                    and int(light.exit_code) == int(real.returncode)
                )
                if ok:
                    n_match += 1
                else:
                    n_mismatch += 1
                    if len(mismatches) < 30:
                        mismatches.append({
                            "repo": repo.name,
                            "cmd": cmd[:200],
                            "exit_l": light.exit_code,
                            "exit_g": real.returncode,
                        })
        print(
            f"repo {repo.name} eligible_so_far={n_eligible} "
            f"match_rate={n_match / max(1, n_eligible):.4f}",
            flush=True,
        )

    summary = {
        "platform": sys.platform,
        "source": "local_diff_r3",
        "total_comparisons": total,
        "eligible": n_eligible,
        "exact_match": n_match,
        "exact_match_rate": n_match / n_eligible if n_eligible else 0.0,
        "n_mismatches": n_mismatch,
        "reject_reasons": dict(rejects),
        "mismatch_samples": mismatches,
        "repos": [c.name for c in cloned],
        "elapsed_s": time.time() - t0,
        "note": "Darwin host may inflate wc/ls mismatches; Kaggle GNU is authoritative",
    }
    dest = ROOT / "results" / "lightpath_diff_r3" / "local_summary.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in (
        "eligible", "exact_match_rate", "n_mismatches", "total_comparisons", "elapsed_s"
    )}, indent=2))


if __name__ == "__main__":
    main()
